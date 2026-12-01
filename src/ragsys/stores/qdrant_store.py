"""Qdrant store: a server (``url``), an embedded on-disk DB (``path``) or in-memory (neither)."""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence

from qdrant_client import QdrantClient, models

from ragsys.models import Chunk, ScoredChunk
from ragsys.stores.base import Vectors, chunk_from_payload, chunk_to_payload, validate_batch

_BATCH = 256


class QdrantStore:
    def __init__(
        self,
        dimension: int,
        collection: str = "documents",
        *,
        url: str | None = None,
        api_key: str | None = None,
        path: str | None = None,
    ) -> None:
        self.dimension = dimension
        self.collection = collection
        self._remote = bool(url)
        if url:
            self._client = QdrantClient(url=url, api_key=api_key)
        elif path:
            self._client = QdrantClient(path=path)
        else:
            self._client = QdrantClient(location=":memory:")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(self.collection):
            params = self._client.get_collection(self.collection).config.params.vectors
            size = params.size if isinstance(params, models.VectorParams) else None
            if size != self.dimension:
                raise ValueError(
                    f"collection {self.collection!r} has dimension {size}, "
                    f"expected {self.dimension}"
                )
            return
        self._client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(
                size=self.dimension, distance=models.Distance.COSINE
            ),
        )
        if self._remote:  # payload indexes only matter (and only work) on a Qdrant server
            self._client.create_payload_index(
                self.collection, field_name="source", field_schema=models.PayloadSchemaType.KEYWORD
            )

    def __len__(self) -> int:
        return int(self._client.count(self.collection, exact=True).count)

    def upsert(self, chunks: Sequence[Chunk], vectors: Vectors) -> None:
        arr = validate_batch(chunks, vectors, self.dimension)
        points = [
            models.PointStruct(
                id=str(uuid.UUID(hex=c.id)), vector=v.tolist(), payload=chunk_to_payload(c)
            )
            for c, v in zip(chunks, arr, strict=True)
        ]
        for i in range(0, len(points), _BATCH):
            self._client.upsert(self.collection, points=points[i : i + _BATCH], wait=True)

    def delete_sources(self, sources: Iterable[str]) -> None:
        values = sorted(set(sources))
        if not values:
            return
        self._client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source", match=models.MatchAny(any=values))]
                )
            ),
            wait=True,
        )

    def search(self, vector: Vectors, k: int) -> list[ScoredChunk]:
        if k <= 0:
            return []
        result = self._client.query_points(
            self.collection, query=vector.tolist(), limit=k, with_payload=True
        )
        return [
            ScoredChunk(chunk_from_payload(p.payload or {}), float(p.score)) for p in result.points
        ]

    def flush(self) -> None:
        """Qdrant persists on write."""

    def close(self) -> None:
        self._client.close()
