"""Evaluation: deterministic retrieval metrics plus RAGAS LLM-judged answer quality."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ragsys.models import Answer, ScoredChunk

if TYPE_CHECKING:
    from ragas import SingleTurnSample

    from ragsys.embeddings import Embedder


@dataclass(frozen=True, slots=True)
class EvalCase:
    question: str
    reference: str
    expected_sources: list[str]


class _Retriever(Protocol):
    def retrieve(self, question: str) -> list[ScoredChunk]: ...


def load_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for n, line in enumerate(Path(path).read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            cases.append(EvalCase(row["question"], row["reference"], list(row["expected_sources"])))
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            raise ValueError(f"{path}: bad eval case on line {n}: {e}") from e
    return cases


def retrieval_metrics(retriever: _Retriever, cases: Sequence[EvalCase]) -> dict[str, float]:
    """Source-level hit rate, MRR and recall over the retriever's final (top-k) results."""
    if not cases:
        raise ValueError("no eval cases")
    hit = mrr = recall = 0.0
    for case in cases:
        ranked = list(dict.fromkeys(h.chunk.source for h in retriever.retrieve(case.question)))
        expected = set(case.expected_sources)
        rank = next((i for i, s in enumerate(ranked, 1) if s in expected), None)
        if rank:
            hit += 1
            mrr += 1 / rank
        recall += len(expected & set(ranked)) / len(expected)
    n = len(cases)
    return {"hit_rate": hit / n, "mrr": mrr / n, "recall": recall / n}


def to_ragas_samples(
    cases: Sequence[EvalCase], answers: Sequence[Answer]
) -> list[SingleTurnSample]:
    from ragas import SingleTurnSample

    return [
        SingleTurnSample(
            user_input=case.question,
            response=answer.text,
            retrieved_contexts=[c.chunk.text for c in answer.contexts],
            reference=case.reference,
        )
        for case, answer in zip(cases, answers, strict=True)
    ]


def ragas_metrics(
    cases: Sequence[EvalCase],
    answers: Sequence[Answer],
    *,
    judge_model: str,
    embedder: Embedder,
    api_key: str | None = None,
) -> dict[str, float]:
    """Faithfulness, answer relevancy, context precision and context recall (0-1, higher is
    better), judged by Claude. Needs ``pip install ragsys[eval]`` and ANTHROPIC_API_KEY."""
    from langchain_anthropic import ChatAnthropic
    from langchain_core.embeddings import Embeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    class _Embeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return embedder.embed_documents(texts).tolist()  # type: ignore[no-any-return]

        def embed_query(self, text: str) -> list[float]:
            return embedder.embed_query(text).tolist()  # type: ignore[no-any-return]

    from pydantic import SecretStr

    key_kwargs: dict[str, Any] = {"api_key": SecretStr(api_key)} if api_key else {}
    judge = ChatAnthropic(model=judge_model, max_tokens=4096, **key_kwargs)  # type: ignore[call-arg]
    llm = LangchainLLMWrapper(judge)
    result: Any = evaluate(
        EvaluationDataset(samples=list[Any](to_ragas_samples(cases, answers))),
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=llm,
        embeddings=LangchainEmbeddingsWrapper(_Embeddings()),
        show_progress=False,
    )
    frame = result.to_pandas()
    return {
        name: float(frame[name].mean())
        for name in frame.columns
        if name not in {"user_input", "response", "retrieved_contexts", "reference"}
    }
