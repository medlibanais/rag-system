"""End-to-end behaviour through the public pipeline API, with fakes only at model seams."""

from pathlib import Path

import pytest

from ragsys.chunking import Chunker
from ragsys.generation import NO_ANSWER, AnswerGenerator
from ragsys.pipeline import RAGPipeline
from ragsys.retrieval import Retriever
from ragsys.stores import FaissStore
from tests.conftest import DIM, HashingEmbedder, ScriptedLLM


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    (docs / "hr").mkdir(parents=True)
    (docs / "hr" / "pto.md").write_text(
        "# Paid Time Off\nFull-time employees accrue 25 vacation days per year.", "utf-8"
    )
    (docs / "security.md").write_text(
        "# Security\nReport phishing emails to the security team within one hour.", "utf-8"
    )
    return docs


def _pipeline(tmp_path: Path, reply: str) -> tuple[RAGPipeline, ScriptedLLM]:
    emb, llm = HashingEmbedder(), ScriptedLLM(reply)
    store = FaissStore(DIM, tmp_path / "index")
    return (
        RAGPipeline(
            chunker=Chunker(200, 20),
            embedder=emb,
            store=store,
            retriever=Retriever(emb, store, top_k=1),
            generator=AnswerGenerator(llm),
        ),
        llm,
    )


def test_ask_answers_from_ingested_documents_with_source_citations(
    corpus: Path, tmp_path: Path
) -> None:
    rag, llm = _pipeline(tmp_path, "Employees accrue 25 vacation days per year [1].")

    report = rag.ingest([corpus])
    answer = rag.ask("How many vacation days do employees accrue?")

    assert report.documents == 2
    assert report.chunks >= 2
    assert answer.sources == ["hr/pto.md"]
    assert "25 vacation days" in llm.calls[0][1]  # retrieved text reached the LLM


def test_reingesting_is_idempotent(corpus: Path, tmp_path: Path) -> None:
    rag, _ = _pipeline(tmp_path, "x")
    first = rag.ingest([corpus])
    rag.ingest([corpus])
    assert rag.indexed_chunks == first.chunks


def test_index_survives_restart(corpus: Path, tmp_path: Path) -> None:
    rag, _ = _pipeline(tmp_path, "x")
    rag.ingest([corpus])
    rag.close()

    restarted, _ = _pipeline(tmp_path, "Report within one hour [1].")
    assert restarted.ask("How fast must phishing be reported?").sources == ["security.md"]


def test_ask_on_empty_index_says_it_does_not_know(tmp_path: Path) -> None:
    rag, llm = _pipeline(tmp_path, "hallucination")
    assert rag.ask("Anything?").text == NO_ANSWER
    assert llm.calls == []


def test_reingesting_an_edited_document_replaces_its_old_chunks(
    corpus: Path, tmp_path: Path
) -> None:
    rag, _ = _pipeline(tmp_path, "x")
    rag.ingest([corpus])
    (corpus / "hr" / "pto.md").write_text("# Paid Time Off\nEmployees get 30 days.", "utf-8")

    rag.ingest([corpus])

    hits = rag.retrieve("vacation days paid time off employees")
    texts = " ".join(h.chunk.text for h in hits)
    assert "25 vacation days" not in texts
    assert rag.indexed_chunks == 2
