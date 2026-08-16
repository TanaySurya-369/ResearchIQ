"""
Unit tests for Text Chunker module src/chunking/text_chunker.py
"""

import pytest
from src.chunking.text_chunker import chunk_pages


def test_chunk_pages_basic(sample_pages):
    """Verify chunk_pages splits pages into chunk dicts with page numbers."""
    chunks = chunk_pages(sample_pages, chunk_size=100, chunk_overlap=20, document_id="doc123")
    assert isinstance(chunks, list)
    assert len(chunks) > 0

    for chunk in chunks:
        assert "chunk_id" in chunk
        assert "page_number" in chunk
        assert "text" in chunk
        assert chunk["chunk_id"].startswith("doc123_")


def test_chunk_pages_validation():
    """Verify chunk_pages validates invalid size and overlap parameters."""
    pages = [{"page_number": 1, "text": "Sample"}]

    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=0)

    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=100, chunk_overlap=-1)


def test_chunk_pages_empty():
    """Verify chunk_pages handles empty pages list safely."""
    assert chunk_pages([]) == []
    assert chunk_pages([{"page_number": 1, "text": "   "}]) == []
