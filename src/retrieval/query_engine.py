"""
ResearchIQ - Query Intelligence & Grounding Analysis Engine

Classifies user query intent and calculates defensible evidence grounding confidence scores
based on vector distance metrics from ChromaDB retrieval.
"""

from typing import Dict, List


def classify_query(question: str) -> Dict:
    """
    Classify research query intent to optimize RAG parameters.

    Returns:
        Dict: Contains:
            - intent (str): SUMMARY, METHODOLOGY, RESULTS, LIMITATIONS, or TECHNICAL_FACT
            - recommended_top_k (int): Adjusted top_k for search
    """
    if not isinstance(question, str):
        return {"intent": "TECHNICAL_FACT", "recommended_top_k": 5}

    q_lower = question.lower().strip()

    if any(kw in q_lower for kw in ["summarize", "summary", "overview", "abstract", "about", "contribution", "main objective"]):
        return {"intent": "SUMMARY", "recommended_top_k": 7}

    if any(kw in q_lower for kw in ["method", "architecture", "approach", "algorithm", "pipeline", "framework", "how does"]):
        return {"intent": "METHODOLOGY", "recommended_top_k": 6}

    if any(kw in q_lower for kw in ["result", "accuracy", "performance", "metric", "benchmark", "experiment", "table", "evaluat"]):
        return {"intent": "RESULTS", "recommended_top_k": 6}

    if any(kw in q_lower for kw in ["limitation", "drawback", "weakness", "future work", "challenge", "threat"]):
        return {"intent": "LIMITATIONS", "recommended_top_k": 6}

    return {"intent": "TECHNICAL_FACT", "recommended_top_k": 5}


def calculate_grounding_confidence(retrieved_chunks: List[Dict]) -> Dict:
    """
    Calculate a defensible evidence grounding score based on ChromaDB vector distance metrics.

    Distance in Chroma (L2 or Cosine distance):
    - Lower distance means higher semantic similarity.
    - Min distance < 0.65 -> Strong evidence match
    - Min distance < 0.85 -> Moderate evidence match
    - Min distance >= 0.85 or empty -> Low evidence match

    Returns:
        Dict: Grounding level, display badge text, color, and average distance metric
    """
    if not retrieved_chunks:
        return {
            "level": "LOW",
            "badge": "🔴 Insufficient Evidence",
            "color": "#ef4444",
            "min_distance": None,
            "avg_distance": None,
        }

    distances = [
        c["distance"] for c in retrieved_chunks if isinstance(c.get("distance"), (int, float))
    ]

    if not distances:
        return {
            "level": "MODERATE",
            "badge": "🟡 Moderate Evidence Grounding",
            "color": "#eab308",
            "min_distance": None,
            "avg_distance": None,
        }

    min_dist = min(distances)
    avg_dist = sum(distances) / len(distances)

    if min_dist < 0.65:
        return {
            "level": "STRONG",
            "badge": "🟢 Strong Evidence Grounding",
            "color": "#22c55e",
            "min_distance": round(min_dist, 4),
            "avg_distance": round(avg_dist, 4),
        }

    if min_dist < 0.85:
        return {
            "level": "MODERATE",
            "badge": "🟡 Moderate Evidence Grounding",
            "color": "#eab308",
            "min_distance": round(min_dist, 4),
            "avg_distance": round(avg_dist, 4),
        }

    return {
        "level": "LOW",
        "badge": "🔴 Weak Evidence Match",
        "color": "#ef4444",
        "min_distance": round(min_dist, 4),
        "avg_distance": round(avg_dist, 4),
    }
