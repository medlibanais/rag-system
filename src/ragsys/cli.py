"""``rag`` command line: ingest, ask, eval."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence

from ragsys.config import Settings
from ragsys.models import Answer
from ragsys.pipeline import RAGPipeline

PipelineFactory = Callable[[Settings], RAGPipeline]


def _default_factory(settings: Settings) -> RAGPipeline:
    from ragsys.factory import build_pipeline

    return build_pipeline(settings)


def format_answer(answer: Answer) -> str:
    lines = [answer.text]
    if answer.citations:
        lines += ["", "Sources:"]
        lines += [
            f"  [{c.marker}] {c.chunk.source} (char {c.chunk.start})" for c in answer.citations
        ]
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag", description="Ask questions about your documents.")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--store", choices=["qdrant", "faiss"], help="override RAG_STORE")
    sub = p.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="index files or folders (.md, .txt, .pdf)")
    ingest.add_argument("paths", nargs="+")
    ask = sub.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    ev = sub.add_parser("eval", help="retrieval metrics + RAGAS on a JSONL eval set")
    ev.add_argument("cases")
    ev.add_argument("--no-ragas", action="store_true", help="retrieval metrics only (no LLM)")
    return p


def main(argv: Sequence[str] | None = None, factory: PipelineFactory = _default_factory) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    overrides = {"store": args.store} if args.store else {}
    settings = Settings(**overrides)

    with factory(settings) as rag:
        if args.command == "ingest":
            report = rag.ingest(args.paths)
            print(f"Indexed {report.documents} documents as {report.chunks} chunks.")
        elif args.command == "ask":
            print(format_answer(rag.ask(args.question)))
        else:
            from ragsys.evaluation import load_cases, ragas_metrics, retrieval_metrics

            cases = load_cases(args.cases)
            scores = retrieval_metrics(rag, cases)
            if not args.no_ragas:
                answers = [rag.ask(c.question) for c in cases]
                scores |= ragas_metrics(
                    cases, answers, judge_model=settings.llm_model, embedder=rag.embedder
                )
            print(json.dumps({k: round(v, 4) for k, v in scores.items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
