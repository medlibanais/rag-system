from ragsys.chunking import Chunker
from ragsys.models import Document


def _doc(text: str, source: str = "handbook.md") -> Document:
    return Document(text=text, source=source)


def test_short_document_becomes_one_chunk_with_source() -> None:
    chunks = Chunker(chunk_size=200, chunk_overlap=20).split([_doc("Employees get 25 days PTO.")])

    assert [c.text for c in chunks] == ["Employees get 25 days PTO."]
    assert chunks[0].source == "handbook.md"
    assert chunks[0].start == 0


def test_long_document_is_split_within_size_and_offsets_point_back_into_source() -> None:
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    chunks = Chunker(chunk_size=300, chunk_overlap=50).split([_doc(text)])

    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(text[c.start : c.start + len(c.text)] == c.text for c in chunks)


def test_chunk_ids_are_deterministic_and_unique() -> None:
    text = "\n\n".join("Section " + "x " * 120 for _ in range(4))  # identical paragraphs
    first = Chunker(chunk_size=200, chunk_overlap=0).split([_doc(text)])
    second = Chunker(chunk_size=200, chunk_overlap=0).split([_doc(text)])

    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == len(first)


def test_same_text_in_different_sources_gets_different_ids() -> None:
    a, b = Chunker().split([_doc("Same text.", "a.md"), _doc("Same text.", "b.md")])
    assert a.id != b.id


def test_blank_documents_produce_no_chunks() -> None:
    assert Chunker().split([_doc("   \n\n  ")]) == []


def test_overlap_must_be_smaller_than_size() -> None:
    import pytest

    with pytest.raises(ValueError):
        Chunker(chunk_size=100, chunk_overlap=100)
