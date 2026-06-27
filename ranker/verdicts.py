"""Risk-aware recruiter verdicts. Auto-shortlist is intentionally hard."""
from __future__ import annotations

from typing import Any


def decide_verdict(score: float, scores: dict[str, float], risk_drivers: list[str] | None = None, trap_flags: list[str] | None = None) -> str:
    risk_drivers = risk_drivers or []
    trap_flags = trap_flags or []
    confidence = scores.get("confidence", 0.0)
    trap = scores.get("trap_risk", scores.get("trap_penalty", 0.0))
    technical = scores.get("technical_fit", 0.0)
    behavioral = scores.get("behavioral_hireability", 0.0)
    gap = scores.get("claim_evidence_gap", 0.0)
    injection = scores.get("prompt_injection_risk", 0.0)
    verification = scores.get("verification_strength", 0.0)
    risk_text = " ".join(risk_drivers).lower()
    major_availability_risk = any(x in risk_text for x in ["not explicitly open", "weak recruiter", "inactive", "long notice", "availability risk"])
    major_risk = major_availability_risk or "not india-based" in risk_text

    if injection > 0:
        return "Risk review"
    if trap >= 0.45:
        return "Risk review"
    if gap >= 0.38:
        return "Risk review"
    if (score >= 0.84 and confidence >= 0.78 and trap <= 0.10 and technical >= 0.80
            and behavioral >= 0.70 and verification >= 0.55 and gap <= 0.20
            and not major_risk and not trap_flags):
        return "Auto-shortlist"
    if score >= 0.76 and technical >= 0.72 and (major_availability_risk or behavioral < 0.70):
        return "Technical strong / availability uncertain"
    if score >= 0.78 and confidence >= 0.62 and trap <= 0.25:
        return "Strong human review"
    if score >= 0.67 and technical >= 0.55 and trap <= 0.32:
        return "High potential / verify claims"
    if score >= 0.58:
        return "Backup review"
    return "Downrank"
