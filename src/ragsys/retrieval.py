"""Two-stage retrieval: wide dense recall, then precise cross-encoder reranking."""

from __future__ import annotations

from ragsys.embeddings import Embedder, Reranker
from ragsys.models import ScoredChunk
from ragsys.stores import VectorStore


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker | None = None,
        *,
        candidates: int = 20,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> None:
        if top_k <= 0 or candidates < top_k:
            raise ValueError("require 0 < top_k <= candidates")
        self._embedder = embedder
        self._store = store
        self._reranker = reranker
        self._candidates = candidates if reranker else top_k
        self._top_k = top_k
        self._min_score = min_score

    def retrieve(self, question: str) -> list[ScoredChunk]:
        """Best chunks for ``question``, best first. ``min_score`` applies to the final score
        (reranker score when a reranker is set, cosine similarity otherwise)."""
        if not question.strip():
            raise ValueError("question must not be blank")
        hits = self._store.search(self._embedder.embed_query(question), self._candidates)
        if self._reranker and hits:
            scores = self._reranker.score(question, [h.chunk.text for h in hits])
            hits = sorted(
                (ScoredChunk(h.chunk, s) for h, s in zip(hits, scores, strict=True)),
                key=lambda h: h.score,
                reverse=True,
            )
        if self._min_score is not None:
            hits = [h for h in hits if h.score >= self._min_score]
        return hits[: self._top_k]
