"""
Unit tests for PDF Ingestion module src/ingestion/pdf_loader.py
"""

import pytest
from src.ingestion.pdf_loader import load_pdf


def test_load_pdf_nonexistent_file():
    """Verify load_pdf raises FileNotFoundError for missing paths."""
    with pytest.raises(FileNotFoundError):
        load_pdf("non_existent_paper.pdf")


def test_load_pdf_invalid_extension(temp_dir):
    """Verify load_pdf raises ValueError for non-pdf files."""
    txt_file = temp_dir / "test.txt"
    txt_file.write_text("Hello World")

    with pytest.raises(ValueError, match="Expected a PDF file"):
        load_pdf(str(txt_file))


def test_load_pdf_empty_file(temp_dir):
    """Verify load_pdf raises ValueError for 0-byte PDF files."""
    empty_pdf = temp_dir / "empty.pdf"
    empty_pdf.write_bytes(b"")

    with pytest.raises(ValueError, match="is empty"):
        load_pdf(str(empty_pdf))


def test_load_pdf_valid(sample_pdf_path):
    """Verify load_pdf returns page list with page_number keys."""
    pages = load_pdf(str(sample_pdf_path))
    assert isinstance(pages, list)
    assert len(pages) > 0
    assert pages[0]["page_number"] == 1
    assert "text" in pages[0]
