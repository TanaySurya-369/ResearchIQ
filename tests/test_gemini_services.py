"""
Unit tests for Gemini Embedder and Generator error handling.
"""

import pytest
from src.embeddings.gemini_embedder import GeminiEmbedder
from src.llm.gemini_generator import GeminiGenerator


def test_embedder_missing_api_key(monkeypatch):
    """Verify GeminiEmbedder raises RuntimeError when API key is missing."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY was not found"):
        GeminiEmbedder(api_key="")


def test_generator_missing_api_key(monkeypatch):
    """Verify GeminiGenerator raises RuntimeError when API key is missing."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY was not found"):
        GeminiGenerator(api_key="")
