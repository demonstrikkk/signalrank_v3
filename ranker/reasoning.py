"""Grounded, template-based explanations for top-ranked candidates."""
from __future__ import annotations

from typing import Any


def _join(items: list[str], fallback: str, limit: int = 4) -> str:
    if not items:
        return fallback
    return "; ".join(str(x) for x in items[:limit])


def _evidence_phrase(dna: Any) -> str:
    ledger = getattr(dna, "evidence_ledger", []) or []
    strong = [x for x in ledger if x.get("strength", 0) >= 0.35]
    if strong:
        parts = []
        for item in strong[:3]:
            hits = ", ".join(item.get("hits", [])[:3])
            parts.append(f"{item.get('cluster','evidence').replace('_',' ')} via {item.get('source','source')} ({hits})")
        return "; ".join(parts)
    evidence = getattr(dna, "evidence", []) or []
    clusters = sorted({getattr(e, "cluster", "").replace("_", " ") for e in evidence if getattr(e, "strength", 0) >= 0.25})[:4]
    return ", ".join(clusters) if clusters else "limited explicit evidence"


def reasoning(dna: Any, score: float, rank: int | None = None) -> str:
    years = f"{float(getattr(dna, 'years_experience', 0)):.1f} yrs" if getattr(dna, "years_experience", 0) else "experience not stated"
    role = getattr(dna, "current_title", "") or getattr(dna, "headline", "") or "candidate"
    positives = _join(getattr(dna, "positive_drivers", []), "relevant technical signals found", 4)
    risks = _join(getattr(dna, "risk_drivers", []), "no major risk flagged", 3)
    evidence_text = _evidence_phrase(dna)
    confidence_val = float(getattr(dna, "confidence", 0) or getattr(dna, "scores", {}).get("confidence", 0))
    confidence = "high" if confidence_val >= 0.78 else "medium" if confidence_val >= 0.58 else "low"
    scores = getattr(dna, "scores", {}) or {}
    trap = scores.get("trap_risk", scores.get("trap_penalty", 0))
    trap_text = "low trust risk" if trap < 0.12 else "medium trust risk" if trap < 0.32 else "high trust risk"
    gap = scores.get("claim_evidence_gap", 0)
    gap_text = "claims are well-supported" if gap < 0.18 else "some claims need verification" if gap < 0.35 else "claims require careful proof"
    return (
        f"{role} with {years}; archetype: {getattr(dna, 'archetype', 'candidate')}. "
        f"Evidence used: {evidence_text}. Positive drivers: {positives}. "
        f"Risks/limits: {risks}. Confidence is {confidence}; {trap_text}; {gap_text}."
    )[:480]


def top_positive(dna: Any) -> str:
    return dna.positive_drivers[0] if getattr(dna, "positive_drivers", []) else "relevant evidence found"


def top_risk(dna: Any) -> str:
    risks = getattr(dna, "risk_drivers", []) or []
    clean = [r for r in risks if r != "no major risk flagged"]
    return clean[0] if clean else "no major risk flagged"
