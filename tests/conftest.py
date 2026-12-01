"""Shared test doubles. Fakes live at the seams (Embedder, Reranker, LLM), never inside modules."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np
import pytest

from ragsys.models import Chunk

DIM = 64
_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words have high cosine similarity."""

    dimension = DIM

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for tok in _TOKEN.findall(text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class ScriptedLLM:
    """Returns a fixed reply and records the prompts it was given."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        return self.reply


def make_chunk(text: str, source: str = "doc.md", start: int = 0) -> Chunk:
    from ragsys.chunking import chunk_id

    return Chunk(id=chunk_id(source, start, text), text=text, source=source, start=start)


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()
