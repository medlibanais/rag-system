"""Build a production pipeline from :class:`Settings`."""

from __future__ import annotations

from ragsys.chunking import Chunker
from ragsys.config import Settings
from ragsys.embeddings import CrossEncoderReranker, Embedder, FastEmbedEmbedder
from ragsys.generation import LLM, AnswerGenerator
from ragsys.pipeline import RAGPipeline
from ragsys.retrieval import Retriever
from ragsys.stores import FaissStore, QdrantStore, VectorStore


def build_store(settings: Settings, dimension: int) -> VectorStore:
    if settings.store == "faiss":
        return FaissStore(dimension, settings.data_dir / "faiss" / settings.collection)
    return QdrantStore(
        dimension,
        settings.collection,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        path=None if settings.qdrant_url else str(settings.data_dir / "qdrant"),
    )


def build_pipeline(
    settings: Settings,
    *,
    api_key: str | None = None,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
) -> RAGPipeline:
    """``api_key`` is the end user's own Anthropic key; it is only needed to generate answers."""
    embedder = embedder or FastEmbedEmbedder(settings.embedding_model)
    if llm is None:
        from ragsys.llm import AnthropicLLM

        llm = AnthropicLLM(settings.llm_model, effort=settings.llm_effort, api_key=api_key)
    store = build_store(settings, embedder.dimension)
    reranker = CrossEncoderReranker(settings.reranker_model) if settings.reranker_model else None
    return RAGPipeline(
        chunker=Chunker(settings.chunk_size, settings.chunk_overlap),
        embedder=embedder,
        store=store,
        retriever=Retriever(
            embedder,
            store,
            reranker,
            candidates=settings.candidates,
            top_k=settings.top_k,
            min_score=settings.min_score,
        ),
        generator=AnswerGenerator(llm),
    )
