from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from ragsys.models import Chunk, ScoredChunk

Vectors = npt.NDArray[np.float32]


@runtime_checkable
class VectorStore(Protocol):
    """Cosine-similarity store keyed by ``Chunk.id`` (upserts are idempotent)."""

    dimension: int

    def upsert(self, chunks: Sequence[Chunk], vectors: Vectors) -> None: ...
    def search(self, vector: Vectors, k: int) -> list[ScoredChunk]: ...
    def delete_sources(self, sources: Iterable[str]) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...


def validate_batch(chunks: Sequence[Chunk], vectors: Vectors, dimension: int) -> Vectors:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != dimension:
        raise ValueError(f"expected vectors of shape (n, {dimension}), got {arr.shape}")
    if arr.shape[0] != len(chunks):
        raise ValueError(f"{len(chunks)} chunks but {arr.shape[0]} vectors")
    return arr


def chunk_to_payload(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.id,
        "text": chunk.text,
        "source": chunk.source,
        "start": chunk.start,
        "metadata": chunk.metadata,
    }


def chunk_from_payload(p: dict[str, Any]) -> Chunk:
    return Chunk(
        id=p["chunk_id"],
        text=p["text"],
        source=p["source"],
        start=int(p["start"]),
        metadata=dict(p.get("metadata") or {}),
    )
