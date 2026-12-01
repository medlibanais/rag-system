from collections.abc import Sequence

import pytest

from ragsys.retrieval import Retriever
from ragsys.stores import FaissStore
from tests.conftest import DIM, HashingEmbedder, make_chunk

TEXTS = [
    "Vacation: employees get 25 days of paid vacation each year.",
    "Vacation carry-over: up to 5 unused vacation days roll into next year.",
    "Expenses: submit receipts within 30 days.",
    "Security: report phishing emails to security@acme.example.",
]


class KeywordReranker:
    """Scores 1.0 when the passage contains ``keyword``, else 0.0."""

    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.seen: list[int] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.seen.append(len(passages))
        return [1.0 if self.keyword in p else 0.0 for p in passages]


@pytest.fixture
def store(embedder: HashingEmbedder) -> FaissStore:
    s = FaissStore(dimension=DIM)
    s.upsert(
        [make_chunk(t, f"d{i}.md") for i, t in enumerate(TEXTS)], embedder.embed_documents(TEXTS)
    )
    return s


def test_dense_retrieval_returns_top_k_most_similar(
    store: FaissStore, embedder: HashingEmbedder
) -> None:
    hits = Retriever(embedder, store, top_k=2).retrieve("how many vacation days do I get")
    assert len(hits) == 2
    assert {h.chunk.source for h in hits} == {"d0.md", "d1.md"}


def test_reranker_reorders_candidates_and_truncates_to_top_k(
    store: FaissStore, embedder: HashingEmbedder
) -> None:
    reranker = KeywordReranker("carry-over")
    hits = Retriever(embedder, store, reranker=reranker, candidates=4, top_k=1).retrieve(
        "vacation days"
    )

    assert [h.chunk.source for h in hits] == ["d1.md"]
    assert hits[0].score == 1.0
    assert reranker.seen == [4]  # reranked the whole candidate pool, not just top_k


def test_min_score_filters_weak_matches(store: FaissStore, embedder: HashingEmbedder) -> None:
    hits = Retriever(embedder, store, top_k=4, min_score=0.99).retrieve(TEXTS[2])
    assert [h.chunk.source for h in hits] == ["d2.md"]


def test_blank_question_is_rejected(store: FaissStore, embedder: HashingEmbedder) -> None:
    with pytest.raises(ValueError):
        Retriever(embedder, store).retrieve("  ")


def test_candidates_must_cover_top_k(store: FaissStore, embedder: HashingEmbedder) -> None:
    with pytest.raises(ValueError):
        Retriever(embedder, store, candidates=2, top_k=5)
