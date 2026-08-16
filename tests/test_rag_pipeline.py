"""
Integration & unit tests for ResearchIQ end-to-end RAG pipeline.
"""

from src.retrieval.query_engine import (
    calculate_grounding_confidence,
    classify_query,
)
from src.retrieval.hybrid_reranker import extract_keywords, rerank_candidates
from src.vectorstore.chroma_store import ChromaVectorStore


def test_rag_query_classification_and_grounding():
    """Verify query classification and grounding calculations."""
    q_info = classify_query("What is the proposed system architecture?")
    assert q_info["intent"] == "METHODOLOGY"
    assert q_info["recommended_top_k"] == 6

    retrieved = [
        {"chunk_id": "c1", "page_number": 1, "text": "Passage 1", "distance": 0.42},
        {"chunk_id": "c2", "page_number": 2, "text": "Passage 2", "distance": 0.58},
    ]

    g_score = calculate_grounding_confidence(retrieved)
    assert g_score["level"] == "STRONG"
    assert g_score["min_distance"] == 0.42


def test_hybrid_reranker_boosts_exact_keywords():
    """Verify reranking boosts chunks containing exact technical terms like YOLOv11."""
    query = "What is the accuracy of YOLOv11 on WMT dataset?"
    kws = extract_keywords(query)
    assert "yolov11" in kws
    assert "wmt" in kws

    candidates = [
        {"chunk_id": "c1", "page_number": 1, "text": "Generic object detection model discussion.", "distance": 0.3},
        {"chunk_id": "c2", "page_number": 2, "text": "YOLOv11 achieves high accuracy on WMT benchmark dataset.", "distance": 0.5},
    ]

    reranked = rerank_candidates(query=query, candidates=candidates, final_k=2)
    assert len(reranked) == 2
    # Candidate c2 should be boosted to top rank due to exact technical term matches (YOLOv11, WMT)
    assert reranked[0]["chunk_id"] == "c2"
    assert reranked[0]["lexical_score"] > reranked[1]["lexical_score"]


def test_chroma_document_isolated_search(temp_dir):
    """Verify vector search returns isolated results matching document_id."""
    store_dir = temp_dir / "chroma_db"
    store = ChromaVectorStore(database_path=str(store_dir), collection_name="rag_test")

    store.add_chunks(
        chunks=[{"chunk_id": "c1", "page_number": 1, "text": "YOLO traffic control system."}],
        embeddings=[[0.1] * 768],
        source="yolo.pdf",
        document_id="doc_yolo",
    )

    store.add_chunks(
        chunks=[{"chunk_id": "c1", "page_number": 1, "text": "Transformer architecture survey."}],
        embeddings=[[0.8] * 768],
        source="transformer.pdf",
        document_id="doc_transformer",
    )

    # Isolated retrieval for doc_yolo
    yolo_results = store.search(query_embedding=[0.12] * 768, top_k=5, document_id="doc_yolo")
    assert len(yolo_results) == 1
    assert yolo_results[0]["document_id"] == "doc_yolo"
    assert "YOLO" in yolo_results[0]["text"]

    # Isolated retrieval for doc_transformer
    trans_results = store.search(query_embedding=[0.75] * 768, top_k=5, document_id="doc_transformer")
    assert len(trans_results) == 1
    assert trans_results[0]["document_id"] == "doc_transformer"
    assert "Transformer" in trans_results[0]["text"]
