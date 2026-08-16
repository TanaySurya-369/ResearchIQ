"""
ResearchIQ - Text Chunking Module

Splits page-level extracted PDF text into overlapping semantic chunks
while preserving page-level source attributions.
"""

import hashlib
from typing import Dict, List
from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE


def chunk_pages(
    pages: List[Dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    document_id: str = "",
) -> List[Dict]:
    """
    Split extracted PDF page dictionaries into sliding-window text chunks.

    Args:
        pages: List of page dicts with "page_number" and "text"
        chunk_size: Target maximum characters per chunk
        chunk_overlap: Overlap in characters between adjacent chunks
        document_id: Optional document identifier prefix for unique chunk IDs

    Returns:
        List[Dict]: Chunk dicts containing:
            - chunk_id (str)
            - page_number (int)
            - text (str)
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    if not isinstance(pages, list):
        raise TypeError("pages must be a list of dictionaries.")

    chunks = []
    doc_prefix = f"{document_id}_" if document_id else ""

    for page in pages:
        if not isinstance(page, dict):
            continue

        page_number = int(page.get("page_number", 0))
        text = str(page.get("text", "")).strip()

        if not text:
            continue

        start = 0
        chunk_index = 1

        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Try not to break in the middle of a sentence/word near boundary if possible
            if end < len(text):
                last_space = text.rfind(" ", start + int(chunk_size * 0.8), end)
                if last_space != -1 and last_space > start:
                    end = last_space

            chunk_text = text[start:end].strip()

            if chunk_text:
                digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:10]
                cid = f"{doc_prefix}p{page_number}_c{chunk_index}_{digest}"

                chunks.append({
                    "chunk_id": cid,
                    "page_number": page_number,
                    "text": chunk_text,
                })

            if end >= len(text):
                break

            # Move window start forward respecting overlap
            step = end - start - chunk_overlap
            if step <= 0:
                step = max(1, end - start)
            start += step
            chunk_index += 1

    return chunks