"""Load Markdown, text and PDF files into :class:`Document` objects."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from pathlib import Path

from ragsys.models import Document

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = frozenset({".md", ".markdown", ".txt", ".pdf"})
_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


def _read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text("utf-8", errors="replace")


def _files(root: Path) -> list[tuple[Path, Path]]:
    """(file, base) pairs; ``source`` is the file's path relative to ``base``."""
    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_file():
        return [(root, root.parent)]
    return [(p, root) for p in sorted(root.rglob("*")) if p.is_file()]


def load_documents(paths: Iterable[str | Path]) -> list[Document]:
    docs: list[Document] = []
    for root in map(Path, paths):
        for file, base in _files(root):
            if file.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            text = _read(file)
            meta: dict[str, str] = {"path": str(file)}
            if m := _HEADING.search(text):
                meta["title"] = m.group(1)
            docs.append(
                Document(text=text, source=file.relative_to(base).as_posix(), metadata=meta)
            )
            log.debug("loaded %s (%d chars)", file, len(text))
    return docs
