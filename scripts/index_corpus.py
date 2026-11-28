#!/usr/bin/env python
"""Build a RouteRAG index once, then reuse it (for example on Kaggle) without re-indexing.

Steps (run in this order; every step can be re-run safely):

  1. extract   Read corpus.jsonl and let a local LLM pull entities and triples out of every
               document. This is the slow step. Results are appended to a JSONL file after
               every batch, so an interrupted run continues where it stopped.
  2. inspect   Print statistics and a few examples of the extraction (empty ones included).
  3. build     Turn corpus + extracted triples into the index folder (vectors + graph).
  4. evaluate  Check retrieval: is the gold document of each question among the top-k results?
  5. package   Zip the index folder so it can be downloaded and uploaded as a Kaggle dataset.

Example (PubMedQA, Kaggle with 2 GPUs):

  python scripts/index_corpus.py extract --corpus RAG_2_CORPUS/pubmedqa/corpus.jsonl \\
      --out work/pubmedqa_openie.jsonl --gpus 0,1
  python scripts/index_corpus.py inspect --openie work/pubmedqa_openie.jsonl
  python scripts/index_corpus.py build --corpus RAG_2_CORPUS/pubmedqa/corpus.jsonl \\
      --openie work/pubmedqa_openie.jsonl --index-dir work/index_pubmedqa
  python scripts/index_corpus.py evaluate --index-dir work/index_pubmedqa \\
      --qa RAG_2_CORPUS/pubmedqa/qa_all.jsonl
  python scripts/index_corpus.py package --index-dir work/index_pubmedqa
"""

import argparse
import glob
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone

try:
    import routerag  # noqa: F401
except ImportError:  # running from a clone without `pip install -e .`
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from routerag.prebuilt import (  # noqa: E402
    chunk_id_for_text,
    corpus_to_chunks,
    file_sha256,
    make_index_config,
    open_prebuilt,
    pmids_for_docs,
    read_jsonl,
    write_index_config,
)

DEFAULT_EXTRACTOR = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_EMBEDDING = "Transformers/BAAI/bge-small-en-v1.5"


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def quiet_library_logs() -> None:
    logging.getLogger().setLevel(logging.WARNING)
    for name in list(logging.root.manager.loggerDict):
        if name.startswith(("routerag", "httpx", "sentence_transformers", "transformers")):
            logging.getLogger(name).setLevel(logging.WARNING)


def load_corpus_chunks(corpus_path: str, limit=None):
    chunks = corpus_to_chunks(read_jsonl(corpus_path))
    if limit:
        chunks = chunks[:limit]
    return chunks


# ======================================================================= extract
def part_files(out_path: str):
    return sorted(glob.glob(out_path + ".part*.jsonl"))


def read_rows(paths):
    rows = {}
    for path in paths:
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by an interrupted run; it will be redone
                rows[row["idx"]] = row
    return rows


def shard_of(chunk_id: str, num_shards: int) -> int:
    return int(chunk_id.split("-", 1)[1][:8], 16) % num_shards


def extractor_settings(args) -> dict:
    from routerag.information_extraction.openie_hf_batched import PROMPT_SCHEMA_VERSION

    return {"model": args.model, "prompt_schema": PROMPT_SCHEMA_VERSION,
            "max_triples": args.max_triples, "max_new_tokens": args.max_new_tokens}


def check_existing_rows(rows: dict, settings: dict) -> None:
    other = Counter(json.dumps(row.get("extractor"), sort_keys=True) for row in rows.values()
                    if row.get("extractor") != settings)
    if other:
        raise SystemExit(
            f"The output file already has {sum(other.values())} rows made with other settings: {list(other)[:2]}.\n"
            f"Current settings: {settings}.\nUse a new --out file, or the same settings as before."
        )


def run_extract_worker(args, chunks, settings) -> None:
    from routerag.information_extraction.openie_hf_batched import HFBatchedExtractor

    out_part = f"{args.out}.part{args.shard_id}.jsonl"
    done = read_rows([args.out] + part_files(args.out))
    todo = [c for c in chunks
            if shard_of(chunk_id_for_text(c.content), args.num_shards) == args.shard_id
            and chunk_id_for_text(c.content) not in done]
    tag = f"[worker {args.shard_id + 1}/{args.num_shards} {args.device}]"
    if not todo:
        log(f"{tag} nothing left to do")
        return

    log(f"{tag} loading {args.model}")
    extractor = HFBatchedExtractor(
        args.model, device=args.device, dtype=args.dtype, batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens, max_triples=args.max_triples, load_in_4bit=args.load_in_4bit,
    )
    log(f"{tag} {len(todo)} documents to process")

    group_size = max(args.batch_size * 4, args.batch_size)
    started, processed, status_counts = time.time(), 0, Counter()
    with open(out_part, "a", encoding="utf-8") as handle:
        for start in range(0, len(todo), group_size):
            group = todo[start:start + group_size]
            results = extractor.extract([c.content for c in group])
            for chunk, result in zip(group, results):
                row = {
                    "idx": chunk_id_for_text(chunk.content),
                    "pmids": chunk.metadata.get("pmids", []),
                    "passage": chunk.content,
                    "extracted_entities": result["entities"],
                    "extracted_triples": result["triples"],
                    "status": result["status"],
                    "parse": result["parse"],
                    "attempts": result["attempts"],
                    "extractor": settings,
                }
                if result["status"] != "ok" or args.keep_raw:
                    row["raw"] = result["raw"]
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                status_counts[result["status"]] += 1
            handle.flush()
            os.fsync(handle.fileno())
            processed += len(group)
            rate = processed / max(1e-6, time.time() - started)
            eta_min = (len(todo) - processed) / max(rate, 1e-6) / 60
            log(f"{tag} {processed}/{len(todo)} docs | {rate * 60:.1f} docs/min | ETA {eta_min:.0f} min | "
                f"ok {status_counts['ok']} truncated {status_counts['truncated']} empty {status_counts['empty']}")


def merge_parts(out_path: str, chunks) -> dict:
    rows = read_rows([out_path] + part_files(out_path))
    order = {chunk_id_for_text(c.content): i for i, c in enumerate(chunks)}
    merged = sorted(rows.values(), key=lambda r: order.get(r["idx"], len(order)))
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in merged:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, out_path)
    for path in part_files(out_path):
        os.remove(path)
    return rows


def visible_gpus():
    try:
        import torch

        return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    except ImportError:
        return []


def cmd_extract(args) -> None:
    chunks = load_corpus_chunks(args.corpus, args.limit)
    settings = extractor_settings(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    if args.shard_id is not None:  # child process started below
        run_extract_worker(args, chunks, settings)
        return

    existing = read_rows([args.out] + part_files(args.out))
    check_existing_rows(existing, settings)
    remaining = sum(1 for c in chunks if chunk_id_for_text(c.content) not in existing)
    log(f"{len(chunks)} documents in corpus, {len(chunks) - remaining} already extracted, {remaining} to do")

    if remaining:
        gpus = visible_gpus() if args.gpus == "auto" else ([] if args.gpus == "cpu" else [int(g) for g in args.gpus.split(",")])
        if len(gpus) <= 1:
            args.shard_id, args.num_shards = 0, 1
            args.device = f"cuda:{gpus[0]}" if gpus else "cpu"
            run_extract_worker(args, chunks, settings)
        else:
            # One process per GPU, each with its own copy of the model and its own share of documents.
            base = [sys.executable, os.path.abspath(__file__)] + [a for a in sys.argv[1:]]
            procs = []
            for shard_id, gpu in enumerate(gpus):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
                cmd = base + ["--shard-id", str(shard_id), "--num-shards", str(len(gpus)), "--device", "cuda:0"]
                procs.append(subprocess.Popen(cmd, env=env))
            codes = [p.wait() for p in procs]
            if any(codes):
                raise SystemExit(f"A worker failed (exit codes {codes}). Re-run the same command to continue.")

    rows = merge_parts(args.out, chunks)
    missing = sum(1 for c in chunks if chunk_id_for_text(c.content) not in rows)
    print_stats([rows[k] for k in rows])
    if missing:
        raise SystemExit(f"{missing} documents are still missing. Re-run the same command to continue.")
    log(f"Done. All {len(chunks)} documents extracted -> {args.out}")


# ======================================================================= inspect
def print_stats(rows) -> dict:
    if not rows:
        log("No rows.")
        return {}
    statuses = Counter(r.get("status", "?") for r in rows)
    triples = [len(r["extracted_triples"]) for r in rows]
    entities = [len(r["extracted_entities"]) for r in rows]
    stats = {
        "documents": len(rows),
        "status": dict(statuses),
        "empty_percent": round(100 * statuses.get("empty", 0) / len(rows), 2),
        "avg_triples": round(sum(triples) / len(rows), 2),
        "avg_entities": round(sum(entities) / len(rows), 2),
        "retried": sum(1 for r in rows if r.get("attempts", 1) > 1),
    }
    log("Extraction stats: " + json.dumps(stats, ensure_ascii=False))
    return stats


def cmd_inspect(args) -> None:
    rows = list(read_rows([args.openie] + part_files(args.openie)).values())
    print_stats(rows)
    shown = [r for r in rows if r.get("status") != "ok"][: args.show] + [r for r in rows if r.get("status") == "ok"][: args.show]
    for row in shown:
        print("=" * 100)
        print(f"PMIDs {row.get('pmids')} | status {row.get('status')} | parse {row.get('parse')} | attempts {row.get('attempts')}")
        print("PASSAGE:", row["passage"][:600].replace("\n", " "), "...")
        print("ENTITIES:", row["extracted_entities"][:20])
        for triple in row["extracted_triples"][:12]:
            print("   ", triple)
        if row.get("raw") and row.get("status") != "ok":
            print("RAW OUTPUT:", row["raw"][:600])


# ======================================================================= build
def cmd_build(args) -> None:
    from routerag import RouteRAG
    from routerag.embedding_model.Transformers import TransformersEmbeddingModel
    from routerag.information_extraction.openie_precomputed import load_precomputed_rows

    quiet_library_logs()
    chunks = load_corpus_chunks(args.corpus, args.limit)
    rows = load_precomputed_rows(args.openie)
    missing = [c for c in chunks if chunk_id_for_text(c.content) not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(chunks)} documents have no extraction in {args.openie}. "
                         "Run the extract step (same --corpus) until it reports Done.")

    used = [rows[chunk_id_for_text(c.content)] for c in chunks]
    extractors = {json.dumps(r.get("extractor"), sort_keys=True) for r in used}
    if len(extractors) != 1:
        raise SystemExit(f"Extraction rows come from several settings: {extractors}. Re-extract into one file.")
    extractor = json.loads(extractors.pop()) or {"model": "unknown"}

    index_dir = os.path.abspath(args.index_dir)
    if os.path.exists(index_dir) and os.listdir(index_dir):
        if not args.overwrite:
            raise SystemExit(f"{index_dir} is not empty. Pass --overwrite to rebuild it from scratch.")
        shutil.rmtree(index_dir)
    os.makedirs(index_dir)

    openie_copy = os.path.join(index_dir, "openie.jsonl")
    with open(openie_copy, "w", encoding="utf-8") as handle:
        for row in used:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    name = args.name or os.path.basename(index_dir)
    config = make_index_config(index_dir, extractor["model"], args.embedding_model, openie_path=openie_copy,
                               embedding_batch_size=args.embedding_batch_size)
    log(f"Loading embedding model {args.embedding_model}")
    embedding = TransformersEmbeddingModel(config, config.embedding_model_name, device=args.embedding_device)

    started = time.time()
    log(f"Indexing {len(chunks)} documents (vectors for passages, entities and facts, then the graph)")
    rag = RouteRAG(None, None, global_config=config, embedding_model=embedding, index_identity=name)
    rag.index(chunks)
    graph = rag.get_graph_info()
    rag.close()
    log(f"Index built in {(time.time() - started) / 60:.1f} min")

    stats = {"extraction": print_stats(used), "graph": graph, "build_minutes": round((time.time() - started) / 60, 2)}
    with open(os.path.join(index_dir, "index_stats.json"), "w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
    write_index_config(index_dir, config, name, {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus": {"file": os.path.basename(args.corpus), "sha256": file_sha256(args.corpus),
                   "documents_used": len(chunks), "limit": args.limit},
        "openie": {"file": "openie.jsonl", "sha256": file_sha256(openie_copy), "extractor": extractor},
        "stats": {"graph": graph},
    })
    log("Graph: " + json.dumps(graph))
    log(f"Index ready: {index_dir}")


# ======================================================================= evaluate
MODES = {"passage": "[passage]", "graph": "[graph]", "graph+passage": "[graph][passage]"}


def gold_pmids(question: dict):
    """PubMedQA: each question's gold document is the abstract with the same PMID."""
    return [str(question["pmid"])] if question.get("pmid") else []


def cmd_evaluate(args) -> None:
    quiet_library_logs()
    rag = open_prebuilt(args.index_dir, embedding_device=args.embedding_device)
    quiet_library_logs()
    questions = [q for q in read_jsonl(args.qa) if gold_pmids(q)]
    if args.limit:
        questions = questions[: args.limit]
    max_k = max(args.k)
    log(f"Evaluating retrieval on {len(questions)} questions, k = {args.k}")

    results = {}
    for mode in args.modes:
        recall = {k: 0.0 for k in args.k}
        hit = {k: 0 for k in args.k}
        started = time.time()
        for question in questions:
            gold = set(gold_pmids(question))
            docs = rag.search(f"{MODES[mode]} {question['question']}", num_to_retrieve=max_k)
            ranked = pmids_for_docs(rag, docs)
            for k in args.k:
                found = gold.intersection(p for pmids in ranked[:k] for p in pmids)
                recall[k] += len(found) / len(gold)
                hit[k] += bool(found)
        n = len(questions)
        results[mode] = {
            **{f"recall@{k}": round(recall[k] / n, 4) for k in args.k},
            **{f"hit@{k}": round(hit[k] / n, 4) for k in args.k},
            "seconds_per_query": round((time.time() - started) / n, 4),
        }
        log(f"{mode:14s} " + "  ".join(f"{key} {value}" for key, value in results[mode].items()))

    out = args.out or os.path.join(rag.global_config.save_dir, f"retrieval_eval_{os.path.splitext(os.path.basename(args.qa))[0]}.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"qa": os.path.basename(args.qa), "questions": len(questions), "results": results}, handle, indent=2)
    log(f"Saved {out}")
    print("\nhit@k = share of questions whose gold abstract is in the top k results "
          "(one gold abstract per question, so recall@k = hit@k). The agent retrieves 3 documents per search.")


# ======================================================================= package
def cmd_package(args) -> None:
    index_dir = os.path.abspath(args.index_dir)
    if not os.path.isfile(os.path.join(index_dir, "index_config.json")):
        raise SystemExit(f"{index_dir} is not a built index (no index_config.json).")
    out = args.out or index_dir.rstrip(os.sep) + ".zip"
    root_name = os.path.basename(index_dir.rstrip(os.sep))
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for folder, _, files in os.walk(index_dir):
            for filename in files:
                if filename.endswith((".lock", ".tmp", ".write_probe")):
                    continue
                path = os.path.join(folder, filename)
                archive.write(path, os.path.join(root_name, os.path.relpath(path, index_dir)))
    log(f"Wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB, sha256 {file_sha256(out)[:16]}...)")


# ======================================================================= CLI
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract", help="extract entities and triples with a local LLM (resumable)")
    p.add_argument("--corpus", required=True, help="corpus.jsonl (one document per line: title, abstract, pmid)")
    p.add_argument("--out", required=True, help="output JSONL; re-running with the same file continues")
    p.add_argument("--model", default=DEFAULT_EXTRACTOR)
    p.add_argument("--gpus", default="auto", help="'auto', 'cpu', or a list such as '0,1' (one process per GPU)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--max-triples", type=int, default=20)
    p.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--load-in-4bit", action="store_true", help="4-bit weights (bitsandbytes), e.g. for a 7B model on a T4")
    p.add_argument("--limit", type=int, help="only the first N documents (for a trial run)")
    p.add_argument("--keep-raw", action="store_true", help="also store raw model output for successful rows")
    p.add_argument("--shard-id", type=int, help=argparse.SUPPRESS)
    p.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--device", default="cuda:0", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("inspect", help="statistics and examples of an extraction file")
    p.add_argument("--openie", required=True)
    p.add_argument("--show", type=int, default=3, help="examples to print per group (problems / ok)")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("build", help="build the index folder from corpus + extracted triples")
    p.add_argument("--corpus", required=True)
    p.add_argument("--openie", required=True, help="output of the extract step")
    p.add_argument("--index-dir", required=True)
    p.add_argument("--name", help="index identity (default: folder name)")
    p.add_argument("--embedding-model", default=DEFAULT_EMBEDDING)
    p.add_argument("--embedding-device", default=None, help="e.g. cuda:0 or cpu (default: cuda if available)")
    p.add_argument("--embedding-batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, help="only the first N documents (must match the extract trial)")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("evaluate", help="retrieval recall of the gold documents")
    p.add_argument("--index-dir", required=True)
    p.add_argument("--qa", required=True, help="PubMedQA question file (each line has a pmid)")
    p.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    p.add_argument("--limit", type=int)
    p.add_argument("--embedding-device", default=None)
    p.add_argument("--out")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("package", help="zip the index folder for download / Kaggle upload")
    p.add_argument("--index-dir", required=True)
    p.add_argument("--out")
    p.set_defaults(func=cmd_package)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
