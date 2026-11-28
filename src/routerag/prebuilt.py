"""Build an index once, then open it anywhere (for example on Kaggle) without re-indexing.

An index folder made by ``scripts/index_corpus.py build`` looks like::

    index_pubmedqa/
        index_config.json        <- everything needed to reopen the index (this module)
        openie.jsonl             <- the pre-extracted triples (kept for provenance and rebuilds)
        index_stats.json
        <llm>_<embedding>/       <- RouteRAG's own files: parquet vectors, graph.pickle,
                                    openie_state.json, index_manifest.json, chunk_metadata.json

``open_prebuilt(folder, model, tokenizer)`` recreates the exact configuration the index
was built with, copies the folder somewhere writable if needed (``/kaggle/input`` is
read-only), and returns a RouteRAG instance that is ready to ``search``/``answer``.
"""

import hashlib
import json
import os
import shutil
from dataclasses import asdict, fields
from typing import Any, Dict, Iterable, List, Optional

from .utils.config_utils import BaseConfig
from .utils.misc_utils import Chunk, compute_mdhash_id

INDEX_CONFIG_FILENAME = "index_config.json"
INDEX_FORMAT_VERSION = 1

# Fields that must not be carried from the machine that built the index.
_RUNTIME_ONLY_FIELDS = {"save_dir", "openie_precomputed_path", "force_index_from_scratch", "force_openie_from_scratch"}


# ---------------------------------------------------------------- corpus helpers
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def document_text(record: Dict[str, Any]) -> str:
    """Text used for retrieval: title and abstract separated by a blank line (empty title skipped)."""
    return "\n\n".join(part for part in (record.get("title") or "", record.get("abstract") or "") if part.strip())


def chunk_id_for_text(text: str) -> str:
    return compute_mdhash_id(text, prefix="chunk-")


def corpus_to_chunks(records: Iterable[Dict[str, Any]]) -> List[Chunk]:
    """One chunk per distinct document text. Documents with identical text share a chunk
    and all of their PMIDs are kept in the chunk metadata."""
    grouped: Dict[str, Dict[str, Any]] = {}
    for record in records:
        text = document_text(record)
        if not text:
            continue
        entry = grouped.setdefault(text, {"pmids": [], "doc_ids": []})
        pmid = str(record.get("pmid") or record.get("doc_id") or "")
        if pmid and pmid not in entry["pmids"]:
            entry["pmids"].append(pmid)
        doc_id = record.get("doc_id")
        if doc_id and doc_id not in entry["doc_ids"]:
            entry["doc_ids"].append(doc_id)
    return [
        Chunk(content=text, source_id=entry["pmids"][0] if entry["pmids"] else None, metadata=entry)
        for text, entry in grouped.items()
    ]


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------- configuration
def make_index_config(
    save_dir: str,
    extractor_model: str,
    embedding_model_name: str = "Transformers/BAAI/bge-small-en-v1.5",
    openie_path: Optional[str] = None,
    **overrides: Any,
) -> BaseConfig:
    """Configuration used to build a precomputed-OpenIE index."""
    config = BaseConfig(
        save_dir=save_dir,
        llm_name=f"precomputed/{extractor_model}",
        openie_mode="precomputed",
        openie_precomputed_path=openie_path,
        embedding_provider="transformers",
        embedding_model_name=embedding_model_name,
        embedding_batch_size=64,
        vector_store_type="parquet",  # plain files: no absolute paths baked into collection names
        synonymy_edge_topk=100,        # neighbours above the 0.8 similarity threshold are far fewer
        retrieval_top_k=3,
        save_openie=False,             # openie_state.json already holds the same rows
        force_index_from_scratch=False,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    config.validate()
    return config


def _portable_config(config: BaseConfig) -> Dict[str, Any]:
    return {key: value for key, value in asdict(config).items() if key not in _RUNTIME_ONLY_FIELDS}


def write_index_config(index_dir: str, config: BaseConfig, index_identity: str, extra: Dict[str, Any]) -> str:
    payload = {
        "format_version": INDEX_FORMAT_VERSION,
        "index_identity": index_identity,
        "config": _portable_config(config),
        **extra,
    }
    path = os.path.join(index_dir, INDEX_CONFIG_FILENAME)
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(path + ".tmp", path)
    return path


def read_index_config(index_dir: str) -> Dict[str, Any]:
    with open(os.path.join(index_dir, INDEX_CONFIG_FILENAME), encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("format_version") != INDEX_FORMAT_VERSION:
        raise ValueError(f"Unsupported index format {payload.get('format_version')} in {index_dir}.")
    return payload


def config_from_index(index_dir: str, overrides: Optional[Dict[str, Any]] = None) -> BaseConfig:
    payload = read_index_config(index_dir)
    known = {field.name for field in fields(BaseConfig)}
    stored = {key: value for key, value in payload["config"].items() if key in known}
    config = BaseConfig(**stored)
    config.save_dir = index_dir
    config.openie_precomputed_path = None
    config.force_index_from_scratch = False
    config.force_openie_from_scratch = False
    for key, value in (overrides or {}).items():
        setattr(config, key, value)
    config.validate()
    return config


# ---------------------------------------------------------------- opening an index
def find_index_dir(path: str, max_depth: int = 3) -> str:
    """Return the folder holding index_config.json at or below ``path`` (Kaggle may nest uploads)."""
    path = os.path.abspath(path)
    matches = []
    base_depth = path.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(path):
        if INDEX_CONFIG_FILENAME in files:
            matches.append(root)
            dirs[:] = []
        elif root.count(os.sep) - base_depth >= max_depth:
            dirs[:] = []
    if not matches:
        raise FileNotFoundError(f"No {INDEX_CONFIG_FILENAME} found in {path} (searched {max_depth} levels).")
    if len(matches) > 1:
        raise ValueError(f"Several indexes found under {path}: {matches}. Pass one of them.")
    return matches[0]


def _is_writable(directory: str) -> bool:
    probe = os.path.join(directory, ".write_probe")
    try:
        with open(probe, "w") as handle:
            handle.write("ok")
        os.remove(probe)
        return True
    except OSError:
        return False


def ensure_writable_copy(index_dir: str, work_dir: Optional[str] = None) -> str:
    """RouteRAG takes file locks next to its files, so a read-only folder is copied first."""
    if _is_writable(index_dir):
        return index_dir
    if work_dir is None:
        parent = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
        work_dir = os.path.join(parent, os.path.basename(index_dir.rstrip(os.sep)))
    marker = os.path.join(work_dir, INDEX_CONFIG_FILENAME)
    if os.path.isfile(marker) and file_sha256(marker) == file_sha256(os.path.join(index_dir, INDEX_CONFIG_FILENAME)):
        return work_dir
    if os.path.exists(work_dir):
        raise FileExistsError(f"{work_dir} exists but holds a different index. Remove it or pass another work_dir.")
    print(f"[routerag] Copying read-only index {index_dir} -> {work_dir}", flush=True)
    shutil.copytree(index_dir, work_dir, ignore=shutil.ignore_patterns("*.lock"))
    return work_dir


def open_prebuilt(
    path: str,
    model=None,
    tokenizer=None,
    max_budget: int = 4,
    embedding_device: Optional[str] = None,
    embedding_model=None,
    work_dir: Optional[str] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
):
    """Open an index built by ``scripts/index_corpus.py build``.

    Args:
        path: The index folder, or a folder above it (for example the Kaggle dataset root).
        model, tokenizer, max_budget: Passed to RouteRAG for ``answer``/``rollout_func``.
        embedding_device: Device for the query embedding model, e.g. "cuda:1" or "cpu".
        embedding_model: Use this embedding model instead of creating one from the config.
            It must be the same class and model the index was built with.
        work_dir: Where to copy the index if ``path`` is read-only.
        config_overrides: Retrieval settings to change (e.g. {"linking_top_k": 5}). Settings
            that define the stored vectors or graph cannot be changed this way.
    """
    from .RouteRAG import RouteRAG

    index_dir = ensure_writable_copy(find_index_dir(path), work_dir)
    payload = read_index_config(index_dir)
    config = config_from_index(index_dir, config_overrides)

    if embedding_model is None and config.embedding_provider == "transformers":
        from .embedding_model.Transformers import TransformersEmbeddingModel

        embedding_model = TransformersEmbeddingModel(
            global_config=config, embedding_model_name=config.embedding_model_name, device=embedding_device
        )

    rag = RouteRAG(
        model, tokenizer, max_budget=max_budget,
        global_config=config,
        embedding_model=embedding_model,
        index_identity=payload["index_identity"],
    )
    rag.prepare_retrieval_objects()
    return rag


def pmids_for_docs(rag, docs: Iterable[str]) -> List[List[str]]:
    """PMIDs of retrieved passages (several when documents share identical text)."""
    result = []
    for doc in docs:
        metadata = rag.chunk_metadata.get(chunk_id_for_text(doc), {})
        pmids = metadata.get("pmids") or ([metadata["source_id"]] if metadata.get("source_id") else [])
        result.append(list(pmids))
    return result
