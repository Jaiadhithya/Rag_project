"""Unit tests for document extraction and overlapping chunking."""

from pathlib import Path

import pytest
from fpdf import FPDF

from backend.chunker import chunk_document


def test_chunk_markdown_with_overlap():
    text = (
        "Paragraph one explains our vacation policy and how employees earn 24 paid days off each year.\n\n"
        "Paragraph two describes the engineering sabbatical after four years of service at the company.\n\n"
        "Paragraph three details workstation stipends, monitor budgets, and conference travel approvals."
    )
    chunks = chunk_document("policy.md", text.encode("utf-8"), chunk_size=140, chunk_overlap=35)

    assert len(chunks) >= 2
    assert all(c.source == "policy.md" for c in chunks)
    assert all(c.page is None for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(len(c.text) <= 140 for c in chunks)


def test_chunk_pdf_preserves_page_numbers():
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, "First page content about local vector embeddings.")
    pdf.add_page()
    pdf.multi_cell(0, 8, "Second page content about cosine similarity retrieval.")
    raw = bytes(pdf.output())

    chunks = chunk_document("guide.pdf", raw, chunk_size=500, chunk_overlap=50)

    assert len(chunks) == 2
    assert chunks[0].page == 1
    assert "local vector embeddings" in chunks[0].text
    assert chunks[1].page == 2
    assert "cosine similarity" in chunks[1].text


def test_chunk_sample_pdf_file():
    pdf_path = Path("sample_docs/local_rag_architecture.pdf")
    assert pdf_path.exists()
    chunks = chunk_document(pdf_path.name, pdf_path.read_bytes())
    assert len(chunks) >= 2
    assert {c.page for c in chunks} == {1, 2}


def test_unsupported_extension_raises():
    with pytest.raises(ValueError, match="Unsupported file format"):
        chunk_document("archive.zip", b"PK\x03\x04")


def test_empty_file_raises():
    with pytest.raises(ValueError, match="no readable text"):
        chunk_document("empty.txt", b"   \n\t  ")


def test_short_text_produces_single_chunk():
    chunks = chunk_document("short.txt", b"Folio local RAG pipeline.", chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 1
    assert chunks[0].text == "Folio local RAG pipeline."
    assert chunks[0].source == "short.txt"
