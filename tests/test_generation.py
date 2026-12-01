import pytest

from ragsys.generation import NO_ANSWER, AnswerGenerator
from ragsys.models import ScoredChunk
from tests.conftest import ScriptedLLM, make_chunk

CONTEXTS = [
    ScoredChunk(make_chunk("Employees get 25 vacation days.", "hr/pto.md"), 0.9),
    ScoredChunk(make_chunk("Unused days carry over (max 5).", "hr/pto.md", start=100), 0.8),
    ScoredChunk(make_chunk("Receipts are due within 30 days.", "finance/expenses.md"), 0.7),
]


def test_prompt_numbers_each_context_with_its_source() -> None:
    llm = ScriptedLLM("25 days [1].")
    AnswerGenerator(llm).generate("How much PTO?", CONTEXTS)

    _, prompt = llm.calls[0]
    assert '<source id="1" file="hr/pto.md">' in prompt
    assert "Employees get 25 vacation days." in prompt
    assert '<source id="3" file="finance/expenses.md">' in prompt
    assert "How much PTO?" in prompt


def test_citations_map_markers_to_chunks_in_order_of_first_use() -> None:
    answer = AnswerGenerator(
        ScriptedLLM("You get 25 days [1], up to 5 carry over [2][1].")
    ).generate("PTO?", CONTEXTS)

    assert [(c.marker, c.chunk.text) for c in answer.citations] == [
        (1, CONTEXTS[0].chunk.text),
        (2, CONTEXTS[1].chunk.text),
    ]
    assert answer.sources == ["hr/pto.md"]


def test_grouped_markers_are_understood() -> None:
    answer = AnswerGenerator(ScriptedLLM("Both apply [1, 3].")).generate("q", CONTEXTS)
    assert [c.marker for c in answer.citations] == [1, 3]


def test_out_of_range_markers_are_removed_from_text_and_citations() -> None:
    answer = AnswerGenerator(ScriptedLLM("Fact [1]. Made up [7].")).generate("q", CONTEXTS)

    assert answer.text == "Fact [1]. Made up."
    assert [c.marker for c in answer.citations] == [1]


def test_no_context_returns_no_answer_without_calling_llm() -> None:
    llm = ScriptedLLM("should not be used")
    answer = AnswerGenerator(llm).generate("Unknown?", [])

    assert answer.text == NO_ANSWER
    assert answer.citations == []
    assert llm.calls == []


def test_answer_keeps_retrieved_contexts_for_evaluation() -> None:
    answer = AnswerGenerator(ScriptedLLM("x [1]")).generate("q", CONTEXTS)
    assert answer.contexts == CONTEXTS


@pytest.mark.parametrize("reply", ["", "   "])
def test_empty_llm_reply_becomes_no_answer(reply: str) -> None:
    assert AnswerGenerator(ScriptedLLM(reply)).generate("q", CONTEXTS).text == NO_ANSWER
