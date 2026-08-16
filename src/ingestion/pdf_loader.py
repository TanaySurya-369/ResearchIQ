"""
ResearchIQ - PDF Ingestion Module

Reads PDF research papers and extracts text page by page with full page-number preservation.
"""

from pathlib import Path
from typing import Dict, List
from pypdf import PdfReader


def load_pdf(pdf_path: str) -> List[Dict]:
    """
    Read a PDF file and extract text page by page.

    Returns:
        List[Dict]: A list of page dicts containing:
            - page_number (int): 1-based page index
            - text (str): Extracted clean page text
    """
    if not pdf_path or not str(pdf_path).strip():
        raise ValueError("PDF path cannot be empty.")

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file (.pdf), but received: {path.name}")

    if path.stat().st_size <= 0:
        raise ValueError(f"PDF file is empty (0 bytes): {path.name}")

    try:
        reader = PdfReader(str(path))
    except Exception as error:
        raise RuntimeError(f"Failed to open PDF file {path.name}: {error}") from error

    if not reader.pages:
        raise ValueError(f"No pages could be read from PDF: {path.name}")

    pages = []
    has_any_text = False

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text(extraction_mode="layout") or ""
        except Exception:
            try:
                raw_text = page.extract_text() or ""
            except Exception:
                raw_text = ""

        # Clean null bytes and unprintable control characters
        cleaned = raw_text.replace("\x00", "").strip()

        if cleaned:
            has_any_text = True

        pages.append({
            "page_number": page_number,
            "text": cleaned,
        })

    if not has_any_text:
        raise RuntimeError(
            f"No extractable text was found in {path.name}. "
            "The PDF may be scanned, image-only, or encrypted."
        )

    return pages