"""
ResearchIQ - Gemini Answer Generator Service

Generates grounded, evidence-backed answers using Google's Gemini LLM based strictly
on retrieved research passages from ChromaDB.
"""

import html
import os
import re
from typing import Dict, List
from dotenv import load_dotenv
from google import genai
from src.config import DEFAULT_GENERATION_MODEL

load_dotenv()


class GeminiGenerator:
    """Generates grounded research answers strictly using retrieved context chunks."""

    def __init__(self, api_key: str = None, model: str = DEFAULT_GENERATION_MODEL):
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

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict],
    ) -> str:
        """
        Generate a grounded answer using ONLY retrieved research evidence.

        Args:
            question: User's query
            retrieved_chunks: Context dictionaries retrieved from ChromaDB

        Returns:
            str: Grounded markdown answer string
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        question = question.strip()

        if not retrieved_chunks:
            return "I could not find enough relevant evidence in the research paper to answer this question."

        # Build evidence context
        evidence_parts = []
        for index, chunk in enumerate(retrieved_chunks, start=1):
            if not isinstance(chunk, dict):
                continue

            text = str(chunk.get("text", "")).strip()
            if not text:
                continue

            source = str(chunk.get("source", "Research Paper"))
            page_number = chunk.get("page_number", "Unknown")
            chunk_id = str(chunk.get("chunk_id", f"chunk-{index}"))

            evidence_parts.append(
                f"EVIDENCE {index} (Source: {source}, Page: {page_number}, ID: {chunk_id}):\n{text}"
            )

        if not evidence_parts:
            return "I could not find usable evidence in the research paper to answer this question."

        evidence_text = "\n\n---\n\n".join(evidence_parts)

        prompt = f"""
You are ResearchIQ, an expert research assistant.

Your goal is to answer the user's research question using ONLY the provided document evidence below.

========================
USER QUESTION
========================
{question}

========================
RETRIEVED DOCUMENT EVIDENCE
========================
{evidence_text}

========================
STRICT GROUNDING & RESPONSE RULES
========================
1. Answer using ONLY the supplied evidence. Do NOT use external knowledge.
2. If the evidence does not contain enough information to answer the question, explicitly state:
   "The retrieved evidence from this paper does not contain sufficient details to answer this question."
3. Do NOT invent or hallucinate facts, metrics, equations, or authors.
4. Synthesize details clearly and cite page numbers when referencing specific facts (e.g., "[Page 4]").
5. Output format must be clean, readable Markdown (headings, bullet points, bold text).
6. DO NOT generate HTML, CSS, JavaScript, <div>, <span>, or code fence blocks. Do NOT output source code.

Provide a direct, comprehensive research answer:
"""

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        except Exception as error:
            raise RuntimeError(f"Gemini generation API call failed: {error}") from error

        if response is None:
            raise RuntimeError("Gemini returned no response.")

        answer = getattr(response, "text", None)
        if not answer or not str(answer).strip():
            raise RuntimeError("Gemini returned an empty answer.")

        answer = answer.strip()

        # Post-process: strip outer ```markdown or ``` wrapper code fences if present
        if answer.startswith("```") and answer.endswith("```"):
            lines = answer.splitlines()
            if len(lines) >= 3:
                answer = "\n".join(lines[1:-1]).strip()

        # Safety check against accidental HTML markup in answer
        forbidden_tags = ("<div", "</div>", "<span", "</span>", "<style", "</style>", "<script", "</script>")
        if any(tag in answer.lower() for tag in forbidden_tags):
            # Escape HTML to prevent injection
            answer = html.escape(answer)

        return answer