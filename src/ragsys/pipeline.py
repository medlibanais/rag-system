"""Composition root: ingest documents, answer questions."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ragsys.chunking import Chunker
from ragsys.embeddings import Embedder
from ragsys.generation import AnswerGenerator
from ragsys.loaders import load_documents
from ragsys.models import Answer, ScoredChunk
from ragsys.retrieval import Retriever
from ragsys.stores import VectorStore

log = logging.getLogger(__name__)

_EMBED_BATCH = 128


@dataclass(frozen=True, slots=True)
class IngestReport:
    documents: int
    chunks: int


class RAGPipeline:
    def __init__(
        self,
        *,
        chunker: Chunker,
        embedder: Embedder,
        store: VectorStore,
        retriever: Retriever,
        generator: AnswerGenerator,
    ) -> None:
        if embedder.dimension != store.dimension:
            raise ValueError(
                f"embedder dimension {embedder.dimension} != store dimension {store.dimension}"
            )
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._retriever = retriever
        self._generator = generator

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    @property
    def indexed_chunks(self) -> int:
        return len(self._store)

    def ingest(self, paths: Iterable[str | Path]) -> IngestReport:
        docs = load_documents(paths)
        chunks = self._chunker.split(docs)
        # Embed everything before touching the index, so a model failure mid-way
        # cannot leave a document half-replaced.
        texts = [c.text for c in chunks]
        vectors = [
            self._embedder.embed_documents(texts[i : i + _EMBED_BATCH])
            for i in range(0, len(texts), _EMBED_BATCH)
        ]
        # Replace, don't merge: an edited document must not leave stale chunks behind.
        self._store.delete_sources(d.source for d in docs)
        for i, batch_vectors in enumerate(vectors):
            batch = chunks[i * _EMBED_BATCH : (i + 1) * _EMBED_BATCH]
            self._store.upsert(batch, batch_vectors)
        self._store.flush()
        log.info("ingested %d documents as %d chunks", len(docs), len(chunks))
        return IngestReport(documents=len(docs), chunks=len(chunks))

    def retrieve(self, question: str) -> list[ScoredChunk]:
        return self._retriever.retrieve(question)

    def ask(self, question: str) -> Answer:
        return self._generator.generate(question, self.retrieve(question))

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> RAGPipeline:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
