"""
ResearchIQ - Gemini Embeddings Service

Generates dense text embedding vectors using Google's official Gemini API client.
"""

import os
from typing import List
from dotenv import load_dotenv
from google import genai
from google.genai import types
from src.config import DEFAULT_EMBEDDING_MODEL, EMBEDDING_DIMENSIONS

load_dotenv()


class GeminiEmbedder:
    """Generates text embeddings using Google's Gemini EmbedContent API."""

    def __init__(self, api_key: str = None, model: str = DEFAULT_EMBEDDING_MODEL):
        key = api_key or os.getenv("GEMINI_API_KEY")

        if not key or not key.strip():
            raise RuntimeError(
                "GEMINI_API_KEY was not found in environment or .env file. "
                "Please configure your Gemini API key."
            )

        try:
            self.client = genai.Client(api_key=key.strip())
        except Exception as error:
            raise RuntimeError(f"Failed to initialize Gemini Client: {error}") from error

        self.model = model
        self.dimensions = EMBEDDING_DIMENSIONS

    def embed_text(self, text: str) -> List[float]:
        """Convert a single document text string into an embedding vector."""
        if not text or not str(text).strip():
            raise ValueError("Cannot create an embedding from empty text.")

        try:
            response = self.client.models.embed_content(
                model=self.model,
                contents=str(text).strip(),
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=self.dimensions,
                ),
            )
            return response.embeddings[0].values
        except Exception as error:
            raise RuntimeError(f"Gemini embedding API call failed: {error}") from error

    def embed_texts(self, texts: List[str], batch_size: int = 50) -> List[List[float]]:
        """Convert multiple document texts into embedding vectors with automatic batching."""
        if not texts:
            raise ValueError("Cannot create embeddings from an empty text list.")

        cleaned_texts = [str(t).strip() for t in texts if str(t).strip()]
        if not cleaned_texts:
            raise ValueError("All provided texts were empty.")

        all_embeddings = []

        # Batch API calls to avoid request payload limit
        for i in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[i : i + batch_size]
            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=self.dimensions,
                    ),
                )
                batch_vectors = [e.values for e in response.embeddings]
                all_embeddings.extend(batch_vectors)
            except Exception as error:
                raise RuntimeError(
                    f"Gemini batch embedding failed for batch range [{i}:{i+len(batch)}]: {error}"
                ) from error

        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        """Convert a search question into a retrieval-query embedding vector."""
        if not query or not str(query).strip():
            raise ValueError("Cannot create an embedding from an empty query.")

        try:
            response = self.client.models.embed_content(
                model=self.model,
                contents=str(query).strip(),
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=self.dimensions,
                ),
            )
            return response.embeddings[0].values
        except Exception as error:
            raise RuntimeError(f"Gemini query embedding failed: {error}") from error