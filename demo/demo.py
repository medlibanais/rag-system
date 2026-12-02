"""Offline demo of the real ``rag`` CLI: no model downloads and no API key.

Everything is the production code path (loading, chunking, Qdrant, retrieval, citation handling,
CLI, evaluation) except two stand-ins:

* ``LexicalEmbedder``  - hashed bag of words instead of bge-small
* ``ExtractiveAnswerer`` - quotes the best sentence of source [1] instead of asking Claude

    python demo/demo.py            # runs the whole scripted session
    python demo/demo.py ask "How many vacation days can I carry over?"
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ragsys.chunking import Chunker  # noqa: E402
from ragsys.cli import main as cli_main  # noqa: E402
from ragsys.config import Settings  # noqa: E402
from ragsys.factory import build_store  # noqa: E402
from ragsys.generation import AnswerGenerator  # noqa: E402
from ragsys.pipeline import RAGPipeline  # noqa: E402
from ragsys.retrieval import Retriever  # noqa: E402

DIM = 4096
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    [
        "the",
        "a",
        "an",
        "is",
        "are",
        "do",
        "does",
        "i",
        "how",
        "what",
        "many",
        "much",
        "to",
        "of",
        "can",
        "if",
        "my",
        "in",
        "for",
        "per",
        "and",
        "or",
        "it",
        "be",
        "on",
        "at",
        "by",
        "we",
        "you",
        "your",
        "with",
        "as",
        "that",
        "this",
        "from",
        "when",
        "who",
    ]
)

# The scripted session: (command shown to the viewer, CLI argv, caption)
SESSION: list[tuple[str, list[str], str]] = [
    ("ingest data/company_docs", ["ingest", "data/company_docs"], "Index the company folder"),
    (
        'ask "How many vacation days can I carry over?"',
        ["ask", "How many vacation days can I carry over?"],
        "A plain-language question gets a sourced answer",
    ),
    (
        'ask "What is the hotel limit per night in London?"',
        ["ask", "What is the hotel limit per night in London?"],
        "Another policy, another file, same citation format",
    ),
    (
        'ask "What should I do if I clicked a phishing link?"',
        ["ask", "What should I do if I clicked a phishing link?"],
        "Urgent question: exact instructions plus the source to verify",
    ),
    (
        'ask "What is the CEO\'s salary?"',
        ["ask", "What is the CEO's salary?"],
        "Not in the documents: it says so instead of guessing",
    ),
    (
        "eval eval/company_docs.jsonl --no-ragas",
        ["eval", "eval/company_docs.jsonl", "--no-ragas"],
        "Check retrieval quality on 10 test questions",
    ),
]


class LexicalEmbedder:
    """Stand-in for bge-small: hashed bag of words with stopwords removed."""

    dimension = DIM

    def _vec(self, text: str) -> npt.NDArray[np.float32]:
        v = np.zeros(DIM, dtype=np.float32)
        for w in _WORD.findall(text.lower()):
            if w not in _STOP and len(w) > 1:
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> npt.NDArray[np.float32]:
        return self._vec(text)


def _stems(words: Sequence[str]) -> set[str]:
    return {w[:4] for w in words}


class ExtractiveAnswerer:
    """Stand-in for Claude: returns the sentence of source [1] that best overlaps the question."""

    def complete(self, system: str, prompt: str) -> str:
        question = re.search(r"<question>(.*?)</question>", prompt, re.S)
        source = re.search(r'<source id="1".*?>\n(.*?)\n</source>', prompt, re.S)
        if not (question and source):
            return ""
        wanted = _stems([w for w in _WORD.findall(question.group(1).lower()) if w not in _STOP])
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n", source.group(1))
            if len(s.strip()) > 25 and not s.startswith("#")
        ]
        best = max(sentences, key=lambda s: len(wanted & _stems(_WORD.findall(s.lower()))))
        return f"{best} [1]"


def build_demo_pipeline(settings: Settings, api_key: str | None) -> RAGPipeline:
    embedder = LexicalEmbedder()
    store = build_store(settings, DIM)
    return RAGPipeline(
        chunker=Chunker(settings.chunk_size, settings.chunk_overlap),
        embedder=embedder,
        store=store,
        # min_score lets the demo refuse questions the documents do not cover.
        retriever=Retriever(embedder, store, top_k=3, min_score=0.08),
        generator=AnswerGenerator(ExtractiveAnswerer()),
    )


def run(argv: Sequence[str], data_dir: Path) -> int:
    os.environ["RAG_DATA_DIR"] = str(data_dir)
    os.environ["RAG_STORE"] = "qdrant"
    os.environ["ANTHROPIC_API_KEY"] = "demo-not-used"
    os.chdir(ROOT)
    return cli_main(list(argv), build_demo_pipeline)


def main() -> int:
    data_dir = Path(tempfile.mkdtemp(prefix="ragsys-demo-"))
    try:
        if len(sys.argv) > 1:  # single command against a fresh index of the sample docs
            run(["ingest", "data/company_docs"], data_dir)
            return run(sys.argv[1:], data_dir)
        for shown, argv, _caption in SESSION:
            print(f"$ rag {shown}")
            code = run(argv, data_dir)
            print()
            if code:
                return code
        return 0
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
