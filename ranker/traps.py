"""Continuous trap-risk scoring for inflated, contradictory or unsafe profiles."""
from __future__ import annotations

from typing import Any

from .evidence_types import EvidenceItem
from .prompt_injection import InjectionReport
from .text import clamp, normalize_text, safe_float
from .verification import ClaimVerificationReport

WRONG_DOMAIN_TITLES = [
    "marketing", "sales", "content", "graphic", "accountant", "finance executive",
    "customer support", "civil engineer", "mechanical engineer", "operations", "hr manager"
]
RESEARCH_TERMS = ["research only", "publication", "papers", "academic", "phd", "lab", "thesis"]
DEMO_ONLY_TERMS = ["langchain demo", "chatbot demo", "prompt engineering only", "toy project", "weekend project"]


def trap_risk_category(risk: float) -> str:
    """Human-readable risk bands used in reports; the score remains continuous."""
    if risk < 0.10:
        return "low"
    if risk < 0.25:
        return "mild"
    if risk < 0.45:
        return "medium"
    return "high"


def continuous_trap_risk(
    candidate: dict[str, Any],
    evidence: list[EvidenceItem],
    scores: dict[str, float],
    verification: ClaimVerificationReport,
    injection: InjectionReport,
    behavioral_details: dict[str, Any],
    jd: dict[str, Any],
) -> tuple[float, list[str], dict[str, float]]:
    profile = candidate.get("profile") or {}
    full_text = normalize_text(" ".join(str(x) for x in [
        profile.get("headline", ""), profile.get("summary", ""), profile.get("current_title", ""), profile.get("current_industry", ""),
        " ".join(str(s.get("name", "")) for s in candidate.get("skills", []) if isinstance(s, dict)),
        " ".join(str(r.get("description", "")) for r in candidate.get("career_history", []) if isinstance(r, dict)),
    ]))
    title = normalize_text(profile.get("current_title", ""))
    industry = normalize_text(profile.get("current_industry", ""))
    skill_count = len(candidate.get("skills", []) or [])
    years = safe_float(profile.get("years_of_experience"), 0.0)
    flags: list[str] = []
    components: dict[str, float] = {}

    # 1. Keyword stuffing / unsupported AI claims.
    components["claim_evidence_gap"] = clamp(verification.claim_evidence_gap * 0.75)
    if verification.claim_evidence_gap >= 0.28:
        flags.append("claim-evidence gap: advanced claims exceed proof")

    if skill_count >= 18 and verification.career_evidence_depth < 0.35:
        components["keyword_stuffing"] = clamp((skill_count - 14) / 22 * (1 - verification.career_evidence_depth))
        flags.append("keyword-stuffer risk: many skills with thin career evidence")
    else:
        components["keyword_stuffing"] = 0.0

    # 2. Wrong-domain AI profile.
    wrong_title = any(t in title for t in WRONG_DOMAIN_TITLES) or any(t in industry for t in WRONG_DOMAIN_TITLES)
    components["wrong_domain_ai"] = 0.32 if wrong_title and verification.claim_strength > 0.45 and verification.proof_strength < 0.38 else 0.0
    if components["wrong_domain_ai"]:
        flags.append("wrong-domain AI claim risk")

    # 3. Research-only / demo-only risk.
    research_hits = sum(1 for t in RESEARCH_TERMS if t in full_text)
    demo_hits = sum(1 for t in DEMO_ONLY_TERMS if t in full_text)
    production = scores.get("production_ml", 0.0)
    components["research_only"] = clamp(0.08 * research_hits) if research_hits and production < 0.35 else 0.0
    if components["research_only"]:
        flags.append("research-heavy profile with limited production evidence")
    components["demo_only"] = clamp(0.12 * demo_hits) if demo_hits and production < 0.45 else 0.0
    if components["demo_only"]:
        flags.append("demo-only AI project risk")

    # 4. Seniority/skill contradiction.
    components["fake_seniority"] = verification.fake_seniority_risk
    if verification.fake_seniority_risk >= 0.18:
        flags.append("seniority/skill consistency risk")

    # 5. Behavioral / availability risk.
    mode = str(jd.get("scoring_mode", "")).lower()
    legacy_redrob = mode in {"", "static_ai_search_formula", "redrob_legacy_v3_highscore", "redrob_ai_search_ranking_formula"}
    if legacy_redrob:
        # Preserve the high-score v3 checkpoint behavior. Availability matters,
        # but it must not dominate technical evidence.
        response = behavioral_details.get("response_rate", 0.0)
        open_to_work = behavioral_details.get("open_to_work", 0.0)
        recency = behavioral_details.get("recency", 0.0)
        notice_score = behavioral_details.get("notice_score", 0.0)
        behavioral_risk = 0.0
        if response < 0.20:
            behavioral_risk += 0.08
        if open_to_work < 0.5:
            behavioral_risk += 0.06
        if recency < 0.35:
            behavioral_risk += 0.06
        if notice_score < 0.25:
            behavioral_risk += 0.05
        components["behavioral_risk"] = clamp(behavioral_risk)
        if behavioral_risk >= 0.12:
            flags.append("hireability risk from weak activity/availability signals")
    else:
        # Availability/hireability risk is distinct from fraud risk. It may move a
        # candidate into verification review but never means the profile is fake.
        response = behavioral_details.get("response_rate", 0.0)
        response_known = behavioral_details.get("response_rate_known", True)
        days_inactive = behavioral_details.get("days_inactive")
        notice_days = behavioral_details.get("notice_period_days", 90)
        notice_known = behavioral_details.get("notice_period_known", True)
        availability_risk = 0.0
        if response_known and response < 0.35:
            availability_risk += 0.18
            flags.append("availability risk: weak recruiter response")
        elif response < 0.50:
            availability_risk += 0.12
            flags.append("availability risk: below-average recruiter response")
        elif response < 0.65:
            availability_risk += 0.06
        if days_inactive is not None:
            if days_inactive >= 90:
                availability_risk += 0.18
                flags.append("availability risk: profile inactive 90+ days")
            elif days_inactive >= 60:
                availability_risk += 0.12
                flags.append("availability risk: profile inactive 60+ days")
            elif days_inactive >= 30:
                availability_risk += 0.06
        if notice_known and notice_days >= 90:
            availability_risk += 0.12
            flags.append("availability risk: long notice period")
        elif notice_known and notice_days >= 60:
            availability_risk += 0.08
        elif notice_known and notice_days >= 45:
            availability_risk += 0.04
        components["availability_risk"] = clamp(availability_risk, 0.0, 0.28)

    # 6. Prompt injection.
    components["prompt_injection"] = injection.risk
    if injection.risk > 0:
        flags.extend([f"prompt-injection risk: {f}" for f in injection.flags[:3]])

    # 7. Missing verification when claims are high.
    components["missing_verification"] = verification.missing_verification_risk
    if verification.missing_verification_risk >= 0.18:
        flags.append("advanced claims lack verification support")

    # Combine as risk union, not naive sum. Multiple mild risks compound but saturate.
    non_zero = [clamp(v) for v in components.values() if v > 0]
    union = 1.0
    for v in non_zero:
        union *= (1.0 - v)
    risk = clamp(1.0 - union)
    return round(risk, 6), flags[:12], {k: round(float(v), 6) for k, v in components.items()}
