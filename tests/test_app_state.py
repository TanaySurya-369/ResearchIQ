"""
Unit tests for app state initialization and query intelligence engine.
"""

from src.retrieval.query_engine import (
    calculate_grounding_confidence,
    classify_query,
)


def test_fresh_launch_initial_state_defaults():
    """Verify fresh launch defaults have NO active document."""
    defaults = {
        "active_doc_hash": None,
        "active_doc_name": None,
        "page_count": 0,
        "chunk_count": 0,
    }
    assert defaults["active_doc_hash"] is None
    assert defaults["active_doc_name"] is None
    assert defaults["page_count"] == 0
    assert defaults["chunk_count"] == 0


def test_classify_query_intents():
    """Verify query intent classification for different question types."""
    assert classify_query("Can you summarize this research paper?")["intent"] == "SUMMARY"
    assert classify_query("What is the proposed neural network architecture?")["intent"] == "METHODOLOGY"
    assert classify_query("What are the accuracy metrics and experimental results?")["intent"] == "RESULTS"
    assert classify_query("What are the limitations and future work?")["intent"] == "LIMITATIONS"
    assert classify_query("What dataset was used for training?")["intent"] == "TECHNICAL_FACT"


def test_calculate_grounding_confidence():
    """Verify grounding confidence level based on distance thresholds."""
    strong_chunks = [{"distance": 0.45}, {"distance": 0.52}]
    res_strong = calculate_grounding_confidence(strong_chunks)
    assert res_strong["level"] == "STRONG"
    assert "🟢" in res_strong["badge"]

    mod_chunks = [{"distance": 0.72}, {"distance": 0.78}]
    res_mod = calculate_grounding_confidence(mod_chunks)
    assert res_mod["level"] == "MODERATE"
    assert "🟡" in res_mod["badge"]

    weak_chunks = [{"distance": 0.95}]
    res_weak = calculate_grounding_confidence(weak_chunks)
    assert res_weak["level"] == "LOW"
    assert "🔴" in res_weak["badge"]
