import json
from pathlib import Path

import pytest

from ragsys.evaluation import EvalCase, load_cases, retrieval_metrics, to_ragas_samples
from ragsys.models import Answer, Citation, ScoredChunk
from tests.conftest import make_chunk


class StubRetriever:
    def __init__(self, ranked: dict[str, list[str]]) -> None:
        self.ranked = ranked

    def retrieve(self, question: str) -> list[ScoredChunk]:
        return [
            ScoredChunk(make_chunk(f"t{i}", s, i), 1.0) for i, s in enumerate(self.ranked[question])
        ]


def test_retrieval_metrics_hit_rate_mrr_and_recall() -> None:
    cases = [
        EvalCase("q1", "r", ["a.md"]),  # hit at rank 1
        EvalCase("q2", "r", ["b.md", "c.md"]),  # first hit at rank 2, finds 1 of 2
        EvalCase("q3", "r", ["z.md"]),  # miss
    ]
    retriever = StubRetriever({"q1": ["a.md", "x.md"], "q2": ["x.md", "b.md"], "q3": ["x.md"]})

    m = retrieval_metrics(retriever, cases)

    assert m["hit_rate"] == pytest.approx(2 / 3)
    assert m["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert m["recall"] == pytest.approx((1 + 0.5 + 0) / 3)


def test_duplicate_chunks_from_one_source_count_once() -> None:
    retriever = StubRetriever({"q": ["a.md", "a.md"]})
    assert retrieval_metrics(retriever, [EvalCase("q", "r", ["a.md"])])["recall"] == 1.0


def test_load_cases_reads_jsonl_and_skips_blank_lines(tmp_path: Path) -> None:
    f = tmp_path / "cases.jsonl"
    row = {"question": "q", "reference": "r", "expected_sources": ["a.md"]}
    f.write_text(json.dumps(row) + "\n\n", "utf-8")
    assert load_cases(f) == [EvalCase("q", "r", ["a.md"])]


def test_load_cases_reports_line_of_bad_row(tmp_path: Path) -> None:
    f = tmp_path / "cases.jsonl"
    f.write_text('{"question": "q"}\n', "utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_cases(f)


def test_ragas_samples_carry_question_answer_contexts_and_reference() -> None:
    chunk = make_chunk("25 days.", "pto.md")
    answer = Answer("q", "25 days [1].", [Citation(1, chunk)], [ScoredChunk(chunk, 0.9)])

    (sample,) = to_ragas_samples([EvalCase("q", "Twenty-five days.", ["pto.md"])], [answer])

    assert sample.user_input == "q"
    assert sample.response == "25 days [1]."
    assert sample.retrieved_contexts == ["25 days."]
    assert sample.reference == "Twenty-five days."
