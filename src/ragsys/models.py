"""Core value objects shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Document:
    """A loaded source document before chunking."""

    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable span of a document. ``start`` is its character offset in the source."""

    id: str
    text: str
    source: str
    start: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Citation:
    """A source the answer relies on. ``marker`` is the ``[n]`` number used in the answer."""

    marker: int
    chunk: Chunk


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    text: str
    citations: list[Citation]
    contexts: list[ScoredChunk]

    @property
    def sources(self) -> list[str]:
        """Distinct cited sources, in citation order."""
        return list(dict.fromkeys(c.chunk.source for c in self.citations))
