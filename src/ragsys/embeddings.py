"""Embedding and reranking seams plus local ONNX implementations (FastEmbed, no API key)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]


class Embedder(Protocol):
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> Vectors: ...
    def embed_query(self, text: str) -> Vectors: ...


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance score per passage, higher is better (same order as ``passages``)."""
        ...


class FastEmbedEmbedder:
    """Bi-encoder via FastEmbed. BGE models use a query instruction, applied by ``query_embed``."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model)
        self._batch_size = batch_size
        self.dimension = int(self.embed_query("dimension probe").shape[0])

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.asarray(
            list(self._model.passage_embed(list(texts), batch_size=self._batch_size)),
            dtype=np.float32,
        )

    def embed_query(self, text: str) -> Vectors:
        return np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32)


class CrossEncoderReranker:
    """Cross-encoder reranker: reads query and passage together, far sharper than cosine."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.rerank(query, list(passages))]
