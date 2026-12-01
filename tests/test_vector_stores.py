"""One behavioural contract, run against every VectorStore backend."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from ragsys.stores import FaissStore, QdrantStore, VectorStore
from tests.conftest import DIM, HashingEmbedder, make_chunk

StoreFactory = Callable[[Path], VectorStore]

BACKENDS: dict[str, StoreFactory] = {
    "faiss": lambda p: FaissStore(dimension=DIM, path=p / "faiss"),
    "qdrant": lambda p: QdrantStore(dimension=DIM, collection="test", path=str(p / "qdrant")),
}


@pytest.fixture(params=sorted(BACKENDS))
def factory(request: pytest.FixtureRequest) -> Iterator[StoreFactory]:
    opened: list[VectorStore] = []

    def make(path: Path) -> VectorStore:
        store = BACKENDS[request.param](path)
        opened.append(store)
        return store

    yield make
    for store in opened:
        store.close()


TEXTS = [
    "Employees accrue 25 days of paid vacation per year.",
    "Expense reports must be filed within 30 days with receipts.",
    "Laptops must use full disk encryption and a password manager.",
]


def _filled(factory: StoreFactory, tmp_path: Path, emb: HashingEmbedder) -> VectorStore:
    store = factory(tmp_path)
    chunks = [make_chunk(t, f"doc{i}.md") for i, t in enumerate(TEXTS)]
    store.upsert(chunks, emb.embed_documents(TEXTS))
    return store


def test_search_returns_nearest_chunk_first(
    factory: StoreFactory, tmp_path: Path, embedder: HashingEmbedder
) -> None:
    store = _filled(factory, tmp_path, embedder)

    hits = store.search(embedder.embed_query("how many vacation days do employees get"), k=2)

    assert hits[0].chunk.source == "doc0.md"
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score


def test_exact_vector_scores_cosine_one(
    factory: StoreFactory, tmp_path: Path, embedder: HashingEmbedder
) -> None:
    store = _filled(factory, tmp_path, embedder)
    hit = store.search(embedder.embed_query(TEXTS[1]), k=1)[0]
    assert hit.chunk.text == TEXTS[1]
    assert hit.score == pytest.approx(1.0, abs=1e-4)


def test_reupserting_same_chunks_does_not_duplicate(
    factory: StoreFactory, tmp_path: Path, embedder: HashingEmbedder
) -> None:
    store = _filled(factory, tmp_path, embedder)
    chunks = [make_chunk(t, f"doc{i}.md") for i, t in enumerate(TEXTS)]
    store.upsert(chunks, embedder.embed_documents(TEXTS))

    assert len(store) == 3
    assert len(store.search(embedder.embed_query("anything"), k=10)) == 3


def test_empty_store_returns_no_hits(factory: StoreFactory, tmp_path: Path) -> None:
    assert factory(tmp_path).search(np.ones(DIM, np.float32), k=5) == []


def test_round_trips_chunk_payload(
    factory: StoreFactory, tmp_path: Path, embedder: HashingEmbedder
) -> None:
    store = factory(tmp_path)
    chunk = make_chunk("Remote work requires manager approval.", "policies/remote.md", start=42)
    chunk.metadata["title"] = "Remote work"
    store.upsert([chunk], embedder.embed_documents([chunk.text]))

    assert store.search(embedder.embed_query(chunk.text), k=1)[0].chunk == chunk


def test_rejects_vectors_of_wrong_dimension(factory: StoreFactory, tmp_path: Path) -> None:
    store = factory(tmp_path)
    with pytest.raises(ValueError):
        store.upsert([make_chunk("x")], np.ones((1, DIM + 1), np.float32))


def test_rejects_mismatched_chunk_and_vector_counts(factory: StoreFactory, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        factory(tmp_path).upsert([make_chunk("x")], np.ones((2, DIM), np.float32))


def test_index_persists_across_reopen(
    factory: StoreFactory, tmp_path: Path, embedder: HashingEmbedder
) -> None:
    store = _filled(factory, tmp_path, embedder)
    store.close()

    reopened = factory(tmp_path)

    assert len(reopened) == 3
    assert reopened.search(embedder.embed_query(TEXTS[2]), k=1)[0].chunk.text == TEXTS[2]


def test_delete_sources_removes_only_that_sources_chunks(
    factory: StoreFactory, tmp_path: Path, embedder: HashingEmbedder
) -> None:
    store = _filled(factory, tmp_path, embedder)

    store.delete_sources(["doc0.md", "missing.md"])

    assert len(store) == 2
    assert "doc0.md" not in {h.chunk.source for h in store.search(embedder.embed_query("x"), k=10)}
