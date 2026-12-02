"""The README demo must keep working and keep telling the truth."""

import importlib.util
from pathlib import Path

import pytest

DEMO = Path(__file__).parent.parent / "demo" / "demo.py"


@pytest.fixture(scope="module")
def demo():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("rag_demo", DEMO)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(demo, tmp_path: Path, capsys: pytest.CaptureFixture[str], *argv: str) -> str:  # type: ignore[no-untyped-def]
    assert demo.run(argv, tmp_path) == 0
    return capsys.readouterr().out


def test_demo_session_answers_with_the_right_sources_and_refuses_unknowns(  # type: ignore[no-untyped-def]
    demo, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(demo, tmp_path, capsys, "ingest", "data/company_docs")

    carry = _run(demo, tmp_path, capsys, "ask", "How many vacation days can I carry over?")
    assert "[1] hr/leave-policy.md" in carry and "carried into the next calendar year" in carry

    hotel = _run(demo, tmp_path, capsys, "ask", "What is the hotel limit per night in London?")
    assert "[1] finance/travel-and-expenses.md" in hotel and "$350" in hotel

    phishing = _run(demo, tmp_path, capsys, "ask", "What should I do if I clicked a phishing link?")
    assert "[1] it/security-policy.md" in phishing

    unknown = _run(demo, tmp_path, capsys, "ask", "What is the CEO's salary?")
    assert "couldn't find this" in unknown and "Sources" not in unknown


def test_demo_retrieval_scores_are_perfect_on_the_sample_set(  # type: ignore[no-untyped-def]
    demo, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(demo, tmp_path, capsys, "ingest", "data/company_docs")
    out = _run(demo, tmp_path, capsys, "eval", "eval/company_docs.jsonl", "--no-ragas")
    assert '"hit_rate": 1.0' in out
