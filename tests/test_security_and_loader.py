"""Unit tests for upload sanitization, config parsing, loader limits, and registry persistence."""

from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from docx import Document as DocxDocument

from api import resolve_safe_upload_path, sanitize_upload_filename
from config import DEFAULT_ALLOWED_ORIGINS, config, parse_allowed_origins
from ingestion.loader import clean_text, load_document, load_docx, load_pdf
from vectordb import doc_registry


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("manual.pdf", "manual.pdf"),
        ("../../etc/secret.pdf", "secret.pdf"),
        (r"..\..\windows\evil.docx", "evil.docx"),
        ("subdir/notes.TXT", "notes.TXT"),
    ],
)
def test_sanitize_upload_filename_strips_paths(raw_name: str, expected: str) -> None:
    assert sanitize_upload_filename(raw_name) == expected


@pytest.mark.parametrize(
    "bad_name",
    [
        None,
        "",
        "   ",
        ".hidden.pdf",
        "malware.exe",
        "noext",
        "bad\x00.pdf",
        "bad\nname.pdf",
    ],
)
def test_sanitize_upload_filename_rejects_invalid(bad_name: str | None) -> None:
    with pytest.raises(ValueError):
        sanitize_upload_filename(bad_name)


def test_resolve_safe_upload_path_prevents_escape(tmp_path: Path) -> None:
    safe = resolve_safe_upload_path(tmp_path, "report.pdf")
    assert safe == (tmp_path / "report.pdf").resolve()

    with pytest.raises(ValueError):
        resolve_safe_upload_path(tmp_path, "../escape.pdf")


def test_parse_allowed_origins_defaults_to_localhost() -> None:
    assert parse_allowed_origins(None) == DEFAULT_ALLOWED_ORIGINS
    assert parse_allowed_origins("  ") == DEFAULT_ALLOWED_ORIGINS
    assert parse_allowed_origins("https://app.example.com, https://admin.example.com ") == [
        "https://app.example.com",
        "https://admin.example.com",
    ]


def test_load_pdf_enforces_max_doc_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf_path = tmp_path / "three_pages.pdf"
    doc = pymupdf.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1} content")
    doc.save(pdf_path)
    doc.close()

    monkeypatch.setattr(config, "max_doc_pages", 2)
    with pytest.raises(ValueError, match="exceeding limit of 2"):
        load_pdf(str(pdf_path))

    monkeypatch.setattr(config, "max_doc_pages", 5)
    chunks = load_pdf(str(pdf_path))
    assert len(chunks) == 3


def test_load_docx_handles_heading_style_variants(tmp_path: Path) -> None:
    docx_path = tmp_path / "headings.docx"
    doc = DocxDocument()
    p1 = doc.add_paragraph("Overview")
    p1.style = "Heading 1"
    # Simulate a custom style whose name starts with "Heading" without a plain integer suffix
    custom = doc.styles.add_style("Heading 2 Char Custom", 1)
    p2 = doc.add_paragraph("Subheading")
    p2.style = custom
    doc.add_paragraph("Body detail paragraph.")
    doc.save(docx_path)

    chunks = load_docx(str(docx_path))
    assert [c.content_type for c in chunks] == ["heading", "heading", "text"]
    assert chunks[1].section == "Subheading"
    assert chunks[1].section_path == ["Overview", "Subheading"]


def test_doc_registry_persists_and_clears(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg_file = tmp_path / "doc_registry.json"
    monkeypatch.setattr(config, "doc_registry_path", str(reg_file))

    with patch(
        "vectordb.doc_registry.call_gemini",
        return_value="SUMMARY: Pump safety guide.\nTOPICS: pump, LOTO, safety",
    ):
        meta = doc_registry.register_document(
            filename="pump.pdf",
            full_text="Lock out power before opening Pump P100.",
            chunk_count=3,
            api_key="AIza" + "B" * 35,
        )

    assert reg_file.exists()
    # Force reload from disk to prove persistence across process restarts
    doc_registry._loaded_path = None
    docs = doc_registry.list_documents()
    assert len(docs) == 1
    assert docs[0].doc_id == meta.doc_id
    assert docs[0].summary == "Pump safety guide."

    doc_registry.clear_registry()
    assert not reg_file.exists()
    assert doc_registry.list_documents() == []


def test_xls_is_rejected_with_clear_message(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\.xls.*xlsx"):
        sanitize_upload_filename("legacy.xls")

    legacy_file = tmp_path / "legacy.xls"
    legacy_file.write_bytes(b"fake xls")
    with pytest.raises(ValueError, match=r"\.xls.*xlsx"):
        load_document(str(legacy_file))


def test_clean_text_preserves_sop_metadata_inline_text_and_numbers() -> None:
    raw = "\n".join(
        [
            "Page 3 of 12",
            "- 3 -",
            "Confidential",
            "Internal Use Only",
            "Draft",
            "Copyright © 2026 Acme Manufacturing",
            "Document ID: SOP-1042",
            "Revision: 3.2",
            "150",
            "Keep confidential vendor specs locked in cabinet B.",
            "See Page 2 of 10 for the wiring diagram.",
            "Status: Draft review required before shutdown.",
            "Section 4 mentions INTERNAL USE ONLY labeling.",
        ]
    )

    cleaned = clean_text(raw)

    assert "Document ID: SOP-1042" in cleaned
    assert "Revision: 3.2" in cleaned
    assert "\n150\n" in cleaned
    assert "Keep confidential vendor specs locked in cabinet B." in cleaned
    assert "See Page 2 of 10 for the wiring diagram." in cleaned
    assert "Status: Draft review required before shutdown." in cleaned
    assert "Section 4 mentions INTERNAL USE ONLY labeling." in cleaned

    for removed in (
        "Page 3 of 12",
        "- 3 -",
        "Copyright © 2026 Acme Manufacturing",
    ):
        assert removed not in cleaned
    assert not any(
        line.strip().lower() in {"confidential", "internal use only", "draft"}
        for line in cleaned.splitlines()
    )
