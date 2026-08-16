"""
Unit tests for ChromaVectorStore in src/vectorstore/chroma_store.py
"""

import pytest
from src.vectorstore.chroma_store import ChromaVectorStore


def test_chroma_store_add_and_search(temp_dir):
    """Verify adding chunks and searching with document isolation."""
    store_dir = temp_dir / "chroma_db"
    store = ChromaVectorStore(database_path=str(store_dir), collection_name="test_col")

    chunks_doc1 = [
        {"chunk_id": "c1", "page_number": 1, "text": "Quantum computing uses qubits for superposition."},
        {"chunk_id": "c2", "page_number": 2, "text": "Entanglement enables fast parallel state processing."},
    ]
    vecs_doc1 = [[0.1] * 768, [0.2] * 768]

    store.add_chunks(
        chunks=chunks_doc1,
        embeddings=vecs_doc1,
        source="quantum_paper.pdf",
        document_id="doc_quantum",
    )

    chunks_doc2 = [
        {"chunk_id": "c1", "page_number": 1, "text": "Photosynthesis converts light into chemical energy."},
    ]
    vecs_doc2 = [[0.9] * 768]

    store.add_chunks(
        chunks=chunks_doc2,
        embeddings=vecs_doc2,
        source="biology_paper.pdf",
        document_id="doc_biology",
    )

    assert store.count() == 3
    assert store.count(document_id="doc_quantum") == 2
    assert store.count(document_id="doc_biology") == 1

    # Search filtering by document_id
    results_quantum = store.search(query_embedding=[0.12] * 768, top_k=5, document_id="doc_quantum")
    assert len(results_quantum) == 2
    for r in results_quantum:
        assert r["document_id"] == "doc_quantum"

    # Search filtering by doc2
    results_bio = store.search(query_embedding=[0.88] * 768, top_k=5, document_id="doc_biology")
    assert len(results_bio) == 1
    assert results_bio[0]["document_id"] == "doc_biology"

    # Delete doc1
    store.delete_document(document_id="doc_quantum")
    assert store.count(document_id="doc_quantum") == 0
    assert store.count() == 1
