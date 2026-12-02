"""Each end user supplies their own Anthropic key: env var, or a hidden prompt. Never stored."""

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

USER_KEY = "sk-ant-user-own-key"


class Recorder:
    def __init__(self) -> None:
        self.keys: list[str | None] = []

    def __call__(self, settings: Settings, api_key: str | None) -> RAGPipeline:
        self.keys.append(api_key)
        emb = HashingEmbedder()
        store = build_store(settings, DIM)
        return RAGPipeline(
            chunker=Chunker(),
            embedder=emb,
            store=store,
            retriever=Retriever(emb, store),
            generator=AnswerGenerator(ScriptedLLM("ok")),
        )


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # no stray .env
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_ask_prompts_for_the_users_key_and_never_prints_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    factory, prompts = Recorder(), []

    def prompt(msg: str) -> str:
        prompts.append(msg)
        return f"  {USER_KEY}\n"

    assert main(["ask", "q"], factory, prompt=prompt) == 0

    assert factory.keys == [USER_KEY]
    assert len(prompts) == 1
    out = capsys.readouterr()
    assert USER_KEY not in out.out + out.err


def test_key_from_environment_is_used_without_prompting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", USER_KEY)
    factory = Recorder()

    def prompt(_: str) -> str:
        raise AssertionError("must not prompt")

    main(["ask", "q"], factory, prompt=prompt)
    assert factory.keys == [USER_KEY]


def test_ingest_and_retrieval_only_eval_never_ask_for_a_key(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("hello", "utf-8")
    cases = tmp_path / "c.jsonl"
    cases.write_text('{"question": "hello", "reference": "r", "expected_sources": ["doc.md"]}')
    factory = Recorder()

    def prompt(_: str) -> str:
        raise AssertionError("must not prompt")

    main(["ingest", str(tmp_path / "doc.md")], factory, prompt=prompt)
    main(["eval", str(cases), "--no-ragas"], factory, prompt=prompt)
    assert factory.keys == [None, None]


@pytest.mark.parametrize("typed", [None, "   "])
def test_missing_key_fails_with_instructions(
    typed: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    prompt = None if typed is None else (lambda _: typed)

    assert main(["ask", "q"], Recorder(), prompt=prompt) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
