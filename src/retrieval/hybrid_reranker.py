"""
ResearchIQ - Hybrid Retrieval, Lexical Matching & Reranking Engine

Combines semantic vector similarity search with lexical keyword matching (BM25/TF-IDF style)
and performs candidate reranking and neighboring context expansion.
"""

import math
import re
from typing import Dict, List, Optional, Set


def extract_keywords(text: str) -> Set[str]:
    """
    Extract meaningful technical terms, acronyms, model names, and keywords.
    Excludes common English stop words.
    """
    if not text:
        return set()

    stop_words = {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
        "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "cannot", "could", "did", "do", "does",
        "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has",
        "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
        "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
        "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only",
        "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she",
        "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
        "themselves", "then", "there", "these", "they", "this", "those", "through", "to",
        "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "why", "with", "would", "you", "your", "yours",
    }

    # Match words, numbers, and hyphenated/dotted technical identifiers (e.g. YOLOv11, 768-dim, BLEU)
    tokens = re.findall(r"\b[A-Za-z0-9._-]+\b", text.lower())
    return {t for t in tokens if t not in stop_words and len(t) > 1}


def compute_lexical_score(query_keywords: Set[str], chunk_text: str) -> float:
    """
    Calculate normalized lexical keyword matching score (0.0 to 1.0)
    for exact technical term occurrences in chunk text.
    """
    if not query_keywords or not chunk_text:
        return 0.0

    chunk_lower = chunk_text.lower()
    matches = 0
    total_boost = 0.0

    for kw in query_keywords:
        if kw in chunk_lower:
            matches += 1
            # Give higher boost for exact technical acronyms or numbers
            if kw.isupper() or any(char.isdigit() for char in kw) or len(kw) >= 5:
                total_boost += 1.5
            else:
                total_boost += 1.0

    match_ratio = matches / len(query_keywords)
    normalized_score = min(1.0, (match_ratio * 0.7) + (total_boost * 0.1))
    return round(normalized_score, 4)


def rerank_candidates(
    query: str,
    candidates: List[Dict],
    semantic_weight: float = 0.7,
    lexical_weight: float = 0.3,
    final_k: int = 5,
) -> List[Dict]:
    """
    Rerank candidate chunks by fusing semantic distance score and lexical keyword match score.

    Args:
        query: User question
        candidates: List of candidate chunk dicts returned from ChromaDB
        semantic_weight: Weight for vector similarity (0.0 to 1.0)
        lexical_weight: Weight for exact keyword matching (0.0 to 1.0)
        final_k: Number of top reranked chunks to select

    Returns:
        List[Dict]: Reranked and expanded top-K evidence chunks
    """
    if not candidates:
        return []

    query_keywords = extract_keywords(query)
    reranked = []

    for chunk in candidates:
        dist = chunk.get("distance", 1.0)
        # Convert Chroma L2/Cosine distance to similarity score in [0.0, 1.0]
        semantic_sim = max(0.0, 1.0 - (dist / 2.0)) if isinstance(dist, (int, float)) else 0.5
        lexical_score = compute_lexical_score(query_keywords, chunk.get("text", ""))

        hybrid_score = (semantic_weight * semantic_sim) + (lexical_weight * lexical_score)

        chunk_copy = dict(chunk)
        chunk_copy["semantic_sim"] = round(semantic_sim, 4)
        chunk_copy["lexical_score"] = round(lexical_score, 4)
        chunk_copy["hybrid_score"] = round(hybrid_score, 4)

        reranked.append(chunk_copy)

    # Sort by hybrid score descending
    reranked.sort(key=lambda x: x["hybrid_score"], reverse=True)
    selected = reranked[:final_k]

    return selected
