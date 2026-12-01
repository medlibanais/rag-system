"""Local, file-backed FAISS store. Exact inner-product search over L2-normalised vectors."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from ragsys.models import Chunk, ScoredChunk
from ragsys.stores.base import Vectors, chunk_from_payload, chunk_to_payload, validate_batch

_INDEX_FILE = "index.faiss"
_PAYLOAD_FILE = "payloads.json"


def _int_id(chunk_id: str) -> int:
    # 60 bits of the hex digest: fits a signed int64 FAISS label.
    return int(chunk_id[:15], 16)


class FaissStore:
    """``IndexFlatIP`` wrapped in ``IndexIDMap2`` so chunks can be replaced by id.

    Writes are buffered in memory; call :meth:`flush` (or :meth:`close`) to persist.
    """

    def __init__(self, dimension: int, path: str | Path | None = None) -> None:
        self.dimension = dimension
        self._path = Path(path) if path else None
        self._payloads: dict[int, dict[str, Any]] = {}
        self._dirty = False
        if self._path and (self._path / _INDEX_FILE).exists():
            self._index = faiss.read_index(str(self._path / _INDEX_FILE))
            if self._index.d != dimension:
                raise ValueError(f"index at {self._path} has dimension {self._index.d}")
            raw = json.loads((self._path / _PAYLOAD_FILE).read_text("utf-8"))
            self._payloads = {int(k): v for k, v in raw.items()}
        else:
            self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))

    def __len__(self) -> int:
        return int(self._index.ntotal)

    def upsert(self, chunks: Sequence[Chunk], vectors: Vectors) -> None:
        arr = validate_batch(chunks, vectors, self.dimension)
        if not chunks:
            return
        # Last write wins for duplicate ids inside one batch.
        latest = {_int_id(c.id): i for i, c in enumerate(chunks)}
        ids = np.fromiter(latest.keys(), dtype=np.int64)
        rows = np.ascontiguousarray(arr[list(latest.values())])
        faiss.normalize_L2(rows)
        self._index.remove_ids(ids)  # type: ignore[arg-type]  # SWIG stub is too narrow
        self._index.add_with_ids(rows, ids)
        for label, i in latest.items():
            self._payloads[label] = chunk_to_payload(chunks[i])
        self._dirty = True

    def delete_sources(self, sources: Iterable[str]) -> None:
        doomed = set(sources)
        labels = [label for label, p in self._payloads.items() if p["source"] in doomed]
        if not labels:
            return
        self._index.remove_ids(np.asarray(labels, dtype=np.int64))  # type: ignore[arg-type]
        for label in labels:
            del self._payloads[label]
        self._dirty = True

    def search(self, vector: Vectors, k: int) -> list[ScoredChunk]:
        if len(self) == 0 or k <= 0:
            return []
        q = np.ascontiguousarray(np.asarray(vector, dtype=np.float32).reshape(1, -1))
        faiss.normalize_L2(q)
        scores, labels = self._index.search(q, min(k, len(self)))
        return [
            ScoredChunk(chunk_from_payload(self._payloads[int(label)]), float(score))
            for score, label in zip(scores[0], labels[0], strict=True)
            if label != -1
        ]

    def flush(self) -> None:
        if not (self._path and self._dirty):
            return
        self._path.mkdir(parents=True, exist_ok=True)
        tmp_index = self._path / f"{_INDEX_FILE}.tmp"
        tmp_payload = self._path / f"{_PAYLOAD_FILE}.tmp"
        faiss.write_index(self._index, str(tmp_index))
        tmp_payload.write_text(json.dumps(self._payloads), "utf-8")
        os.replace(tmp_payload, self._path / _PAYLOAD_FILE)
        os.replace(tmp_index, self._path / _INDEX_FILE)
        self._dirty = False

    def close(self) -> None:
        self.flush()
