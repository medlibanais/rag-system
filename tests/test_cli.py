import json
from pathlib import Path

import pytest

from ragsys.chunking import Chunker
from ragsys.cli import main
from ragsys.config import Settings
from ragsys.factory import build_store
from ragsys.generation import AnswerGenerator
from ragsys.pipeline import RAGPipeline
from ragsys.retrieval import Retriever
from tests.conftest import DIM, HashingEmbedder, ScriptedLLM


@pytest.fixture
def factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RAG_STORE", "qdrant")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    def make(settings: Settings, api_key: str | None) -> RAGPipeline:
        emb = HashingEmbedder()
        store = build_store(settings, DIM)
        return RAGPipeline(
            chunker=Chunker(settings.chunk_size, settings.chunk_overlap),
            embedder=emb,
            store=store,
            retriever=Retriever(emb, store, top_k=2),
            generator=AnswerGenerator(ScriptedLLM("Twenty-five days [1].")),
        )

    return make


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir()
    (d / "pto.md").write_text("# PTO\nEmployees get 25 vacation days.", "utf-8")
    return d


@pytest.mark.parametrize("store", ["qdrant", "faiss"])
def test_ingest_then_ask_prints_answer_with_sources(
    factory, docs: Path, store: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--store", store, "ingest", str(docs)], factory) == 0
    assert "Indexed 1 documents" in capsys.readouterr().out

    assert main(["--store", store, "ask", "How many vacation days?"], factory) == 0
    out = capsys.readouterr().out
    assert "Twenty-five days [1]." in out
    assert "[1] pto.md (char 0)" in out


def test_eval_without_ragas_prints_retrieval_metrics(
    factory, docs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps(
            {"question": "vacation days", "reference": "25", "expected_sources": ["pto.md"]}
        ),
        "utf-8",
    )
    main(["ingest", str(docs)], factory)
    capsys.readouterr()

    main(["eval", str(cases), "--no-ragas"], factory)

    assert json.loads(capsys.readouterr().out) == {"hit_rate": 1.0, "mrr": 1.0, "recall": 1.0}
