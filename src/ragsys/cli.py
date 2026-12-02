"""``rag`` command line: ingest, ask, eval."""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import sys
from collections.abc import Callable, Sequence
from typing import Final, cast

from ragsys.config import Settings
from ragsys.models import Answer
from ragsys.pipeline import RAGPipeline

PipelineFactory = Callable[[Settings, str | None], RAGPipeline]
Prompt = Callable[[str], str]
_AUTO: Final = object()  # main(prompt=...) default: hidden prompt when attached to a terminal

KEY_HELP = (
    "An Anthropic API key is needed to generate answers.\n"
    "Create one at https://console.anthropic.com (Settings > API Keys), then either\n"
    "  export ANTHROPIC_API_KEY=sk-ant-...   (or put it in a .env file), or\n"
    "  run this command in a terminal and paste it when asked."
)


class MissingAPIKeyError(Exception):
    pass


def _default_factory(settings: Settings, api_key: str | None) -> RAGPipeline:
    from ragsys.factory import build_pipeline

    return build_pipeline(settings, api_key=api_key)


def _default_prompt() -> Prompt | None:
    return getpass.getpass if sys.stdin.isatty() else None


def resolve_api_key(settings: Settings, prompt: Prompt | None) -> str:
    """The user's own key: from the environment, else asked for with hidden input.
    It lives in memory for this run only and is never written or printed."""
    if settings.anthropic_api_key and settings.anthropic_api_key.get_secret_value().strip():
        return settings.anthropic_api_key.get_secret_value().strip()
    key = prompt("Your Anthropic API key (input hidden): ").strip() if prompt else ""
    if not key:
        raise MissingAPIKeyError(KEY_HELP)
    return key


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


def main(
    argv: Sequence[str] | None = None,
    factory: PipelineFactory = _default_factory,
    prompt: Prompt | object | None = _AUTO,
) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    overrides = {"store": args.store} if args.store else {}
    settings = Settings(**overrides)
    ask = _default_prompt() if prompt is _AUTO else cast(Prompt | None, prompt)

    needs_llm = args.command == "ask" or (args.command == "eval" and not args.no_ragas)
    try:
        api_key = resolve_api_key(settings, ask) if needs_llm else None
    except MissingAPIKeyError as e:
        print(e, file=sys.stderr)
        return 2

    with factory(settings, api_key) as rag:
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
                    cases,
                    answers,
                    judge_model=settings.llm_model,
                    embedder=rag.embedder,
                    api_key=api_key,
                )
            print(json.dumps({k: round(v, 4) for k, v in scores.items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
