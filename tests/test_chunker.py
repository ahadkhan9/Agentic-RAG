"""Unit tests for ingestion.chunker."""

import pytest

from ingestion.chunker import chunk_document, chunk_documents, chunk_table, chunk_text
from ingestion.loader import DocumentChunk


def test_chunk_text_empty_and_whitespace() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []


def test_chunk_text_short_text_single_chunk() -> None:
    assert chunk_text("Short manual note.", chunk_size=100, overlap=10) == ["Short manual note."]


def test_chunk_text_tail_terminates_without_infinite_loop() -> None:
    # Regression test for tail infinite loop when end == len(text) and overlap > 0
    text = "Sentence one. Sentence two. Sentence three. Sentence four."
    chunks = chunk_text(text, chunk_size=30, overlap=15)
    assert len(chunks) >= 2
    assert chunks[0].startswith("Sentence one.")
    assert chunks[-1].endswith("Sentence four.")


def test_chunk_text_zero_overlap_is_respected() -> None:
    # Previously `overlap = overlap or config.chunk_overlap` replaced 0 with 50
    text = "A" * 20 + "B" * 20
    chunks = chunk_text(text, chunk_size=20, overlap=0)
    assert chunks == ["A" * 20, "B" * 20]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-10, 0),
        (50, -1),
        (50, 50),
        (50, 80),
    ],
)
def test_chunk_text_invalid_bounds_raise(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("Some text long enough to validate.", chunk_size=chunk_size, overlap=overlap)


def test_chunk_table_preserves_header_for_large_tables() -> None:
    header = "| Part | Qty |"
    sep = "| --- | --- |"
    rows = [f"| BOLT-{i:03d} | {i} |" for i in range(15)]
    table = "\n".join([header, sep, *rows])

    chunks = chunk_table(table, max_chunk_size=100)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.startswith(f"{header}\n{sep}\n")


def test_chunk_table_invalid_size_raises() -> None:
    with pytest.raises(ValueError):
        chunk_table("| a | b |\n| --- | --- |\n| 1 | 2 |", max_chunk_size=0)


def test_chunk_document_and_documents_preserve_metadata() -> None:
    heading = DocumentChunk(
        content="Section 1: LOTO",
        source_file="sop.docx",
        file_type="docx",
        page_number=2,
        section="Section 1",
        content_type="heading",
    )
    body = DocumentChunk(
        content="Turn off the breaker and apply the lock before servicing Pump P100.",
        source_file="sop.docx",
        file_type="docx",
        slide_number=4,
        section="Section 1",
        content_type="text",
    )
    heading_chunks = chunk_document(heading)
    assert len(heading_chunks) == 1
    assert heading_chunks[0].content == "Section 1: LOTO"

    all_chunks = chunk_documents([heading, body])
    assert len(all_chunks) == 2
    assert all_chunks[0].page_number == 2
    assert all_chunks[1].page_number == 4
    assert all_chunks[1].source_file == "sop.docx"
