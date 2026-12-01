"""Real embedding + reranker models. Skipped when the models can't be downloaded (offline/CI)."""

from pathlib import Path

import pytest

from ragsys.chunking import Chunker
from ragsys.generation import AnswerGenerator
from ragsys.pipeline import RAGPipeline
from ragsys.retrieval import Retriever
from ragsys.stores import QdrantStore
from tests.conftest import ScriptedLLM

pytestmark = pytest.mark.models
DOCS = Path(__file__).parent.parent / "data" / "company_docs"


@pytest.fixture(scope="module")
def models():  # type: ignore[no-untyped-def]
    try:
        from ragsys.embeddings import CrossEncoderReranker, FastEmbedEmbedder

        return FastEmbedEmbedder(), CrossEncoderReranker()
    except Exception as e:  # network/model hub unavailable
        pytest.skip(f"models unavailable: {e}")


@pytest.mark.parametrize(
    ("question", "source"),
    [
        ("How many vacation days do full-time employees get?", "hr/leave-policy.md"),
        ("What is the hotel cap per night when travelling?", "finance/travel-and-expenses.md"),
        ("What do I do if I clicked a phishing link?", "it/security-policy.md"),
    ],
)
def test_real_models_retrieve_the_right_policy(models, question: str, source: str) -> None:  # type: ignore[no-untyped-def]
    embedder, reranker = models
    store = QdrantStore(embedder.dimension)
    rag = RAGPipeline(
        chunker=Chunker(),
        embedder=embedder,
        store=store,
        retriever=Retriever(embedder, store, reranker, candidates=20, top_k=3),
        generator=AnswerGenerator(ScriptedLLM("x [1]")),
    )
    rag.ingest([DOCS])
    assert rag.retrieve(question)[0].chunk.source == source
