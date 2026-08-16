"""
Pytest Shared Fixtures for ResearchIQ
"""

import tempfile
import sys
from pathlib import Path
import pytest
from pypdf import PdfWriter
from pypdf.annotations import FreeText


@pytest.fixture
def temp_dir():
    """Provide temporary working directory with Windows-safe cleanup handling."""
    if sys.version_info >= (3, 10):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            yield Path(tmpdir)
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)


@pytest.fixture
def sample_pdf_path():
    """Return path to project sample PDF if available, or generate a synthetic text PDF."""
    project_doc = Path(__file__).resolve().parent.parent / "data" / "documents" / "Paper Final.pdf"
    if project_doc.exists():
        return project_doc

    # Fallback to creating a temporary PDF with annotations/text
    tmp_dir = Path(tempfile.gettempdir())
    pdf_file = tmp_dir / "test_sample_paper.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)

    annotation = FreeText(
        text="Sample Research Paper Text Content for ResearchIQ Test",
        rect=(50, 50, 500, 500),
        font_size="12pt",
        bold=True,
    )
    writer.add_annotation(page_number=0, annotation=annotation)

    with open(pdf_file, "wb") as f:
        writer.write(f)

    return pdf_file


@pytest.fixture
def sample_pages():
    """Sample extracted PDF page structures."""
    return [
        {
            "page_number": 1,
            "text": "ResearchIQ is an AI Research & Knowledge Intelligence Platform. It processes PDF papers using semantic chunking and Gemini embeddings.",
        },
        {
            "page_number": 2,
            "text": "The vector database used is ChromaDB which persists document chunks locally for semantic similarity retrieval and grounded QA.",
        },
    ]
