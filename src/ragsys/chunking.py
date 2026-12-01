"""Split documents into overlapping, source-addressable chunks."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragsys.models import Chunk, Document

# Prefer structural boundaries (Markdown headings, paragraphs, sentences) before hard cuts.
_SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]


def chunk_id(source: str, start: int, text: str) -> str:
    """Stable id: re-ingesting the same content upserts instead of duplicating."""
    return hashlib.sha256(f"{source}\x00{start}\x00{text}".encode()).hexdigest()[:32]


class Chunker:
    """Recursive character splitter. Sizes are in characters."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
            raise ValueError("require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=_SEPARATORS,
            add_start_index=True,
            strip_whitespace=True,
        )

    def split(self, documents: Iterable[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in documents:
            if not doc.text.strip():
                continue
            for part in self._splitter.create_documents([doc.text]):
                start = int(part.metadata["start_index"])
                chunks.append(
                    Chunk(
                        id=chunk_id(doc.source, start, part.page_content),
                        text=part.page_content,
                        source=doc.source,
                        start=start,
                        metadata=dict(doc.metadata),
                    )
                )
        return chunks
