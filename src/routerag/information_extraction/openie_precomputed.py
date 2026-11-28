"""OpenIE backend that serves triples extracted ahead of time.

Extraction is the slow part of indexing. ``scripts/index_corpus.py extract`` runs it
once, in resumable batches, and writes one JSON object per chunk to a JSONL file::

    {"idx": "chunk-<md5>", "passage": "...", "extracted_entities": [...],
     "extracted_triples": [[s, r, o], ...], ...}

With ``openie_mode="precomputed"`` RouteRAG reads those rows instead of calling an LLM.
Once ``index()`` has stored them in ``openie_state.json``, the JSONL file is no longer
needed, so a finished index can be opened on another machine without any extraction model.
"""

import json
import os
from typing import Dict, Optional, Tuple

from ..utils.logging_utils import get_logger
from ..utils.misc_utils import NerRawOutput, TripleRawOutput

logger = get_logger(__name__)


def load_precomputed_rows(path: str) -> Dict[str, dict]:
    """Read a JSONL file of OpenIE rows keyed by chunk id. Later rows win on duplicates."""
    rows: Dict[str, dict] = {}
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
            if "idx" not in row:
                raise ValueError(f"{path}:{line_number} has no 'idx' field.")
            rows[row["idx"]] = row
    return rows


class PrecomputedOpenIE:
    """Serves OpenIE results from a JSONL file instead of running an extraction model."""

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self._rows: Optional[Dict[str, dict]] = None

    def close(self) -> None:
        self._rows = None

    def _load(self) -> Dict[str, dict]:
        if self._rows is None:
            if not self.path:
                raise ValueError(
                    "These chunks are not in the index yet and openie_precomputed_path is not set. "
                    "Run `scripts/index_corpus.py extract` first, then build with --openie pointing at its output."
                )
            if not os.path.isfile(self.path):
                raise FileNotFoundError(f"Pre-extracted OpenIE file not found: {self.path}")
            self._rows = load_precomputed_rows(self.path)
            logger.info(f"Loaded {len(self._rows)} pre-extracted OpenIE rows from {self.path}")
        return self._rows

    def batch_openie(self, chunks: Dict[str, dict]) -> Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
        rows = self._load()
        missing = [chunk_id for chunk_id in chunks if chunk_id not in rows]
        if missing:
            raise KeyError(
                f"{len(missing)} chunks have no pre-extracted OpenIE row in {self.path} (first: {missing[:3]}). "
                "Run the extract step on the same corpus file before building."
            )

        ner_results: Dict[str, NerRawOutput] = {}
        triple_results: Dict[str, TripleRawOutput] = {}
        for chunk_id, chunk in chunks.items():
            row = rows[chunk_id]
            if row.get("passage") is not None and row["passage"] != chunk["content"]:
                raise ValueError(f"Pre-extracted row {chunk_id} was produced from different text than the chunk being indexed.")
            entities = [str(entity) for entity in row.get("extracted_entities", [])]
            triples = [
                [str(value) for value in triple]
                for triple in row.get("extracted_triples", [])
                if isinstance(triple, (list, tuple)) and len(triple) == 3
            ]
            ner_results[chunk_id] = NerRawOutput(chunk_id=chunk_id, response=None, unique_entities=entities, metadata={})
            triple_results[chunk_id] = TripleRawOutput(chunk_id=chunk_id, response=None, triples=triples, metadata={})
        return ner_results, triple_results
