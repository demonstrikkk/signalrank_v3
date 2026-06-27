"""Candidate archetype classification.

Archetypes avoid collapsing every strong profile into one label. They also make
recruiter review easier because candidates can be compared by what kind of
engineer they appear to be.
"""
from __future__ import annotations

from typing import Any

from .text import normalize_text


def classify_archetype(candidate: dict[str, Any], scores: dict[str, float], semantic_score: float = 0.0) -> str:
    profile = candidate.get("profile") or {}
    text = normalize_text(" ".join(str(x) for x in [
        profile.get("headline", ""), profile.get("summary", ""), profile.get("current_title", ""), profile.get("current_industry", "")
    ]))
    retrieval = scores.get("retrieval_ranking", 0.0)
    production = scores.get("production_ml", 0.0)
    evaluation = scores.get("evaluation_depth", 0.0)
    python_stack = scores.get("python_ai_stack", 0.0)
    product = scores.get("product_ownership", 0.0) + scores.get("product_context", 0.0)

    if retrieval >= 0.68 and evaluation >= 0.38:
        return "Search / Ranking Relevance Engineer"
    if retrieval >= 0.58 and ("recommend" in text or "personal" in text or "marketplace" in text):
        return "Recommendation / Marketplace Matching Engineer"
    if production >= 0.62 and python_stack >= 0.45:
        return "ML Platform / Production AI Engineer"
    if retrieval >= 0.45 and semantic_score >= 0.45:
        return "Plain-Language Retrieval Builder"
    if python_stack >= 0.55 and production >= 0.36:
        return "Applied AI Product Engineer"
    if product >= 0.6 and python_stack >= 0.35:
        return "Startup AI Builder"
    if "research" in text or "phd" in text or "publication" in text:
        return "Research-Heavy AI Candidate"
    if production >= 0.45:
        return "Backend/Data Engineer with ML Systems Exposure"
    if python_stack >= 0.35:
        return "General AI / ML Engineer"
    return "Low-Evidence / Adjacent Candidate"
