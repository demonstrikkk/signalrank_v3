"""Final ranking score composition for SignalRank v3."""
from __future__ import annotations

from typing import Any

from .evidence import CandidateDNA
from .text import clamp
from .verdicts import decide_verdict


def _formula_weight(jd: dict[str, Any], name: str, default: float) -> float:
    try:
        for component in jd.get("ranking_formula", {}).get("components", []):
            if component.get("name") == name:
                return float(component.get("weight", default))
    except (TypeError, ValueError):
        return default
    return default


def final_score(dna: CandidateDNA, jd: dict[str, Any]) -> float:
    """Final score.

    Redrob/static mode deliberately preserves the high-performing v3 formula.
    Dynamic Role DNA remains available for non-Redrob roles, but it should not
    overwrite the challenge-tuned AI/search ranking behavior.
    """
    s = dna.scores
    scoring_mode = str(jd.get("scoring_mode", "")).lower()

    if scoring_mode == "dynamic_role_formula":
        role_fit = s.get("role_dimension_fit", s.get("technical_fit", 0))
        proof_fit = s.get("career_proof_fit", s.get("career_evidence", 0))
        semantic_recovery_score = s.get("semantic_recovery", 0)
        seniority = s.get("seniority_fit", 0)
        hireability_score = s.get("behavioral_hireability", 0)
        logistics_score = s.get("logistics_fit", 0)
        risk_score = s.get("trap_risk", s.get("trap_penalty", 0))
        confidence = s.get("confidence", dna.confidence)
        score = (
            _formula_weight(jd, "role_dimension_fit", 0.48) * role_fit +
            _formula_weight(jd, "career_proof_fit", 0.22) * proof_fit +
            _formula_weight(jd, "semantic_recovery", 0.08) * semantic_recovery_score +
            _formula_weight(jd, "seniority_fit", 0.06) * seniority +
            _formula_weight(jd, "behavioral_hireability", 0.07) * hireability_score +
            _formula_weight(jd, "logistics_fit", 0.03) * logistics_score +
            _formula_weight(jd, "confidence", 0.04) * confidence +
            _formula_weight(jd, "risk_penalty", -0.35) * risk_score
        )
        # Keep dynamic mode conservative but avoid collapsing good-fit candidates
        # for ordinary availability uncertainty.
        if s.get("claim_evidence_gap", 0) >= 0.30:
            score -= 0.015
        if risk_score >= 0.35:
            score -= 0.035
        if risk_score < 0.28:
            score += 0.045
        score += 0.03 * (confidence - 0.50)
        return round(clamp(score), 6)

    # High-score v3 formula from the best checkpoint. Do not replace this with
    # role-dimension averaging for the Redrob AI/Search challenge.
    technical_evidence_score = clamp(
        0.35 * s.get("retrieval_ranking", 0) +
        0.20 * s.get("career_evidence", 0) +
        0.16 * s.get("production_ml", 0) +
        0.12 * s.get("evaluation_depth", 0) +
        0.10 * s.get("python_ai_stack", 0) +
        0.07 * s.get("seniority_fit", 0)
    )
    semantic_recovery_score = s.get("semantic_recovery", 0)
    production_depth_score = s.get("production_ml", 0)
    evaluation_depth_score = s.get("evaluation_depth", 0)
    hireability_score = s.get("behavioral_hireability", 0)
    logistics_score = s.get("logistics_fit", 0)
    risk_score = s.get("trap_risk", s.get("trap_penalty", 0))
    confidence = s.get("confidence", dna.confidence)

    score = (
        0.48 * technical_evidence_score +
        0.16 * semantic_recovery_score +
        0.14 * production_depth_score +
        0.10 * evaluation_depth_score +
        0.08 * hireability_score +
        0.04 * logistics_score -
        0.35 * risk_score
    )
    score += 0.04 * (confidence - 0.50)
    return round(clamp(score), 6)

def verdict(score: float, dna: CandidateDNA) -> str:
    return decide_verdict(score, dna.scores, getattr(dna, "risk_drivers", []), getattr(dna, "trap_flags", []))
