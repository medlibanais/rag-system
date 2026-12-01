from pathlib import Path

import pytest

from ragsys.loaders import load_documents


def test_loads_supported_files_recursively_with_relative_sources(tmp_path: Path) -> None:
    (tmp_path / "hr").mkdir()
    (tmp_path / "hr" / "pto.md").write_text("# PTO\n25 days.", "utf-8")
    (tmp_path / "it.txt").write_text("Use the VPN.", "utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG")

    docs = load_documents([tmp_path])

    assert {d.source: d.text for d in docs} == {
        "hr/pto.md": "# PTO\n25 days.",
        "it.txt": "Use the VPN.",
    }


def test_title_metadata_comes_from_first_markdown_heading(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("intro\n# Expense Policy\nbody", "utf-8")
    assert load_documents([tmp_path])[0].metadata["title"] == "Expense Policy"


def test_single_file_path_is_accepted(tmp_path: Path) -> None:
    f = tmp_path / "x.md"
    f.write_text("hello", "utf-8")
    assert [d.source for d in load_documents([f])] == ["x.md"]


def test_loads_pdf_text(tmp_path: Path) -> None:
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    w.write(tmp_path / "blank.pdf")

    docs = load_documents([tmp_path])
    assert [d.source for d in docs] == ["blank.pdf"]


def test_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents([tmp_path / "nope"])
