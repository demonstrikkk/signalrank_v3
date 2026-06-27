"""Candidate DNA, evidence extraction, trust scoring and risk-aware signals.

SignalRank v3 thesis:
    Most recruiting systems rank claims. SignalRank ranks evidence.

This file keeps the official ranking deterministic, offline and CPU-only. It
uses exact matching, concept-level semantic recovery, claim verification and
continuous risk scoring, but never executes untrusted resume instructions.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict
from datetime import date, datetime
from typing import Any

from .archetypes import classify_archetype
from .evidence_types import EvidenceItem
from .prompt_injection import detect_prompt_injection
from .semantic import semantic_recovery
from .text import clamp, normalize_text, safe_float, tokenize
from .traps import continuous_trap_risk, trap_risk_category
from .verification import confidence_from_verification, verify_claims

TODAY = date(2026, 6, 23)

@dataclass
class CandidateDNA:
    candidate_id: str
    headline: str
    current_title: str
    current_company: str
    location: str
    country: str
    years_experience: float
    archetype: str
    evidence: list[EvidenceItem]
    scores: dict[str, float]
    signals: dict[str, Any]
    positive_drivers: list[str]
    risk_drivers: list[str]
    trap_flags: list[str]
    confidence: float
    semantic_matches: list[dict[str, Any]]
    verification: dict[str, Any]
    prompt_injection: dict[str, Any]
    risk_components: dict[str, float]
    evidence_ledger: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["evidence"] = [e.to_dict() for e in self.evidence]
        return data


def _profile(candidate: dict[str, Any]) -> dict[str, Any]:
    return candidate.get("profile") or {}


def _signals(candidate: dict[str, Any]) -> dict[str, Any]:
    return candidate.get("redrob_signals") or {}


def _skill_names(candidate: dict[str, Any]) -> list[str]:
    return [str(s.get("name", "")) for s in candidate.get("skills", []) if isinstance(s, dict)]


def _career_texts(candidate: dict[str, Any]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for i, role in enumerate(candidate.get("career_history", []) or []):
        if not isinstance(role, dict):
            continue
        title = role.get("title", "")
        company = role.get("company", "")
        desc = role.get("description", "")
        industry = role.get("industry", "")
        source = f"career_history[{i}] {title} @ {company}".strip()
        rows.append((source, f"{title}. {company}. {industry}. {desc}"))
    return rows


def _project_texts(candidate: dict[str, Any]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for i, project in enumerate(candidate.get("projects", []) or []):
        if not isinstance(project, dict):
            continue
        name = project.get("name", project.get("title", ""))
        description = project.get("description", project.get("summary", ""))
        stack = project.get("tech_stack", project.get("technologies", ""))
        rows.append((f"project[{i}] {name}".strip(), f"{name}. {description}. {stack}"))
    return rows


def full_candidate_text(candidate: dict[str, Any]) -> str:
    p = _profile(candidate)
    bits: list[str] = [
        p.get("headline", ""), p.get("summary", ""), p.get("current_title", ""),
        p.get("current_company", ""), p.get("current_industry", ""), p.get("location", ""), p.get("country", ""),
        " ".join(_skill_names(candidate)),
    ]
    for _, text in _career_texts(candidate):
        bits.append(text)
    for _, text in _project_texts(candidate):
        bits.append(text)
    for cert in candidate.get("certifications", []) or []:
        if isinstance(cert, dict):
            bits.append(" ".join(str(v) for v in cert.values()))
        else:
            bits.append(str(cert))
    return "\n".join(str(x) for x in bits if x)


def _fast_hits(norm_text: str, norm_terms: list[str], limit: int = 15, pattern=None) -> list[str]:
    if not norm_text:
        return []
    if pattern is not None:
        seen: list[str] = []
        for m in pattern.finditer(norm_text):
            hit = m.group(0)
            if hit not in seen:
                seen.append(hit)
                if len(seen) >= limit:
                    break
        return seen
    hits: list[str] = []
    padded = f" {norm_text} "
    for term in norm_terms:
        if term and term in padded:
            hits.append(term)
            if len(hits) >= limit:
                break
    return hits


def _cluster_score_from_hits(hit_count: int, max_for_full: int = 8) -> float:
    if hit_count <= 0:
        return 0.0
    return clamp(math.log1p(hit_count) / math.log1p(max_for_full))


def _snippet(text: str, hits: list[str], limit: int = 320) -> str:
    norm = normalize_text(text)
    if not hits:
        return norm[:limit]
    first = min([norm.find(normalize_text(h)) for h in hits if normalize_text(h) in norm] or [0])
    start = max(0, first - 90)
    return norm[start:start+limit]


def collect_evidence(candidate: dict[str, Any], jd: dict[str, Any]) -> list[EvidenceItem]:
    """Extract claim/proof evidence by source.

    Trust hierarchy:
      career history > profile summary/headline > skills list.
    """
    evidence: list[EvidenceItem] = []
    clusters = jd.get("clusters", {})
    p = _profile(candidate)

    legacy_redrob = str(jd.get("scoring_mode", "")).lower() in {"", "static_ai_search_formula", "redrob_legacy_v3_highscore", "redrob_ai_search_ranking_formula"}
    skill_weight = 0.30 if legacy_redrob else 0.22
    profile_weight = 0.55 if legacy_redrob else 0.45
    source_texts: list[tuple[str, str, float, int]] = [
        ("skills", " ".join(_skill_names(candidate)), skill_weight, 1),
        ("profile", " ".join(str(x) for x in [p.get("headline", ""), p.get("summary", ""), p.get("current_title", ""), p.get("current_industry", "")]), profile_weight, 2),
    ]
    for source, text in _career_texts(candidate):
        source_texts.append((source, text, 1.00, 3))
    for source, text in _project_texts(candidate):
        source_texts.append((source, text, 0.78, 3))

    for cluster, cfg in clusters.items():
        if cluster.startswith("negative") or cluster == "wrong_domain":
            continue
        terms = cfg.get("norm_terms") or [normalize_text(t) for t in cfg.get("terms", [])]
        pattern = cfg.get("regex")
        for source, text, trust_weight, base_level in source_texts:
            norm_text = normalize_text(text)
            hits = _fast_hits(norm_text, terms, pattern=pattern)
            if not hits:
                continue
            strength = trust_weight * _cluster_score_from_hits(len(hits), 7)
            impact_language = any(tok in norm_text for tok in ["improved", "reduced", "%", "latency", "users", "production", "launched", "scale", "throughput", "revenue"])
            verification_level = base_level + (1 if impact_language and base_level >= 2 else 0)
            evidence.append(EvidenceItem(cluster, source, hits, round(clamp(strength), 6), _snippet(text, hits), min(5, verification_level)))
    return evidence


def evidence_score(evidence: list[EvidenceItem], cluster: str, *, career_only: bool = False) -> float:
    vals = []
    for e in evidence:
        if e.cluster != cluster:
            continue
        if career_only and not e.source.startswith("career_history"):
            continue
        vals.append(e.strength)
    if not vals:
        return 0.0
    # Probability-union style so multiple independent evidence points compound.
    return clamp(1 - math.prod([1 - clamp(v) for v in vals]))


def _evidence_score_any(evidence: list[EvidenceItem], clusters: list[str], *, career_only: bool = False, project_ok: bool = False) -> float:
    vals: list[float] = []
    wanted = set(clusters)
    for e in evidence:
        if e.cluster not in wanted:
            continue
        if career_only and not e.source.startswith("career_history"):
            if not (project_ok and e.source.startswith("project")):
                continue
        vals.append(e.strength)
    if not vals:
        return 0.0
    return clamp(1 - math.prod([1 - clamp(v) for v in vals]))


def _dimension_keys(role_dimensions: list[dict[str, Any]], *needles: str) -> list[str]:
    keys: list[str] = []
    for dim in role_dimensions:
        key = str(dim.get("key", "")).lower()
        label = str(dim.get("label", "")).lower()
        hay = f"{key} {label}"
        if any(needle in hay for needle in needles):
            keys.append(str(dim.get("key", "")))
    return [k for k in keys if k]


def seniority_score(years: float, jd: dict[str, Any]) -> float:
    pref = jd.get("target_role", {}).get("preferred_experience_years", {})
    mn, mx = pref.get("min", 5), pref.get("max", 9)
    soft_min, soft_max = pref.get("soft_min", 4), pref.get("soft_max", 12)
    if mn <= years <= mx:
        return 1.0
    if soft_min <= years < mn:
        return clamp(0.7 + 0.3 * (years - soft_min) / max(0.1, mn - soft_min))
    if mx < years <= soft_max:
        return clamp(1.0 - 0.3 * (years - mx) / max(0.1, soft_max - mx))
    if years < soft_min:
        return clamp(years / max(1, soft_min) * 0.65)
    return clamp(0.7 - min(0.35, (years - soft_max) * 0.04))


def product_context_score(candidate: dict[str, Any], jd: dict[str, Any]) -> float:
    p = _profile(candidate)
    company = normalize_text(p.get("current_company", ""))
    industry = normalize_text(p.get("current_industry", ""))
    text = normalize_text(" ".join(str(x) for x in [p.get("headline", ""), p.get("summary", ""), p.get("current_industry", ""), p.get("current_company", "")]))
    prod_terms = jd.get("norm_product_company_keywords") or [normalize_text(x) for x in jd.get("product_company_keywords", [])]
    prod_hits = _fast_hits(text, prod_terms, limit=10, pattern=jd.get("product_regex"))
    service_companies = jd.get("norm_service_companies") or [normalize_text(x) for x in jd.get("service_companies", [])]
    service_penalty = 0.18 if any(svc and svc in company for svc in service_companies) or "it services" in industry else 0.0
    return clamp(0.22 + 0.10 * len(prod_hits) - service_penalty)


def parse_date(value: object) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except Exception:
        return None


def behavioral_score(candidate: dict[str, Any]) -> tuple[float, dict[str, Any], list[str], list[str]]:
    s = _signals(candidate)
    positives: list[str] = []
    risks: list[str] = []
    profile_complete = clamp(safe_float(s.get("profile_completeness_score")) / 100)
    response_rate_known = s.get("recruiter_response_rate") not in (None, "")
    response_rate = clamp(safe_float(s.get("recruiter_response_rate")))
    response_hours = safe_float(s.get("avg_response_time_hours"), 999.0)
    response_speed = clamp(1 - min(response_hours, 240) / 240)
    interview_completion = clamp(safe_float(s.get("interview_completion_rate")))
    offer_acceptance = clamp(safe_float(s.get("offer_acceptance_rate")))
    github = clamp(safe_float(s.get("github_activity_score")) / 100)
    saved = clamp(safe_float(s.get("saved_by_recruiters_30d")) / 20)
    search = clamp(safe_float(s.get("search_appearance_30d")) / 500)
    open_to_work = 1.0 if s.get("open_to_work_flag") is True else 0.35
    notice_known = s.get("notice_period_days") not in (None, "")
    notice = safe_float(s.get("notice_period_days"), 90)
    notice_score = clamp(1 - min(max(notice - 15, 0), 105) / 105)
    verified = sum(1 for key in ["verified_email", "verified_phone", "linkedin_connected"] if s.get(key)) / 3
    last_active = parse_date(s.get("last_active_date"))
    if last_active:
        days_inactive = max(0, (TODAY - last_active).days)
        recency = clamp(1 - min(days_inactive, 180) / 180)
    else:
        days_inactive = None
        recency = 0.35

    score = clamp(
        0.12 * profile_complete +
        0.18 * response_rate +
        0.10 * response_speed +
        0.12 * interview_completion +
        0.08 * offer_acceptance +
        0.08 * github +
        0.07 * saved +
        0.04 * search +
        0.11 * open_to_work +
        0.06 * notice_score +
        0.04 * verified
    )
    if response_rate_known and response_rate >= 0.65: positives.append("high recruiter response rate")
    elif response_rate_known and response_rate < 0.20: risks.append("weak recruiter response rate")
    if open_to_work >= 1: positives.append("open to work")
    else: risks.append("not explicitly open to work")
    if notice_known and notice <= 30: positives.append("short notice period")
    elif notice_known and notice >= 75: risks.append("long notice period")
    if recency >= 0.75: positives.append("recently active")
    elif recency < 0.45: risks.append("inactive profile")
    if github >= 0.70: positives.append("strong GitHub activity signal")

    return score, {
        "profile_completeness": round(profile_complete, 3),
        "response_rate": round(response_rate, 3),
        "response_rate_known": response_rate_known,
        "response_speed": round(response_speed, 3),
        "interview_completion": round(interview_completion, 3),
        "offer_acceptance": round(offer_acceptance, 3),
        "github_activity": round(github, 3),
        "saved_by_recruiters": round(saved, 3),
        "search_appearance": round(search, 3),
        "open_to_work": round(open_to_work, 3),
        "notice_score": round(notice_score, 3),
        "verified": round(verified, 3),
        "recency": round(recency, 3),
        "days_inactive": days_inactive,
        "notice_period_days": notice,
        "notice_period_known": notice_known,
    }, positives, risks


def logistics_score(candidate: dict[str, Any], jd: dict[str, Any]) -> tuple[float, list[str], list[str]]:
    p = _profile(candidate)
    s = _signals(candidate)
    positives: list[str] = []
    risks: list[str] = []
    country = normalize_text(p.get("country", ""))
    location = normalize_text(p.get("location", ""))
    willing = s.get("willing_to_relocate") is True
    work_mode = normalize_text(s.get("preferred_work_mode", ""))
    preferred = jd.get("norm_preferred_locations") or [normalize_text(x) for x in jd.get("target_role", {}).get("preferred_locations", [])]
    score = 0.35
    if "india" in country:
        score += 0.32; positives.append("India-based")
    if any(loc and loc in location for loc in preferred):
        score += 0.22; positives.append("preferred hiring location")
    if willing:
        score += 0.18; positives.append("willing to relocate")
    if "hybrid" in work_mode or "onsite" in work_mode:
        score += 0.08
    if "india" not in country and not willing:
        risks.append("not India-based and no relocation signal")
    return clamp(score), positives, risks


def _evidence_trust(source: str, snippet: str) -> tuple[float, str]:
    source_l = source.lower()
    has_impact = any(token in normalize_text(snippet) for token in ["improved", "reduced", "%", "latency", "scale", "production", "users"])
    if source_l.startswith("career_history"):
        return (1.0 if has_impact else 0.85), "proof"
    if source_l.startswith("project"):
        return (0.78 if has_impact else 0.68), "proof"
    if source_l == "profile":
        return 0.42, "claim"
    if source_l == "skills":
        return 0.22, "claim"
    return 0.10, "claim"


def build_evidence_ledger(evidence: list[EvidenceItem], verification: dict[str, Any], semantic_matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ledger: list[dict[str, Any]] = []
    for e in sorted(evidence, key=lambda x: (-x.strength, x.cluster, x.source))[:30]:
        trust_weight, claim_type = _evidence_trust(e.source, e.snippet)
        ledger.append({
            "cluster": e.cluster,
            "source": e.source,
            "strength": e.strength,
            "verification_level": e.verification_level,
            "source_trust_weight": trust_weight,
            "claim_vs_proof": claim_type,
            "hits": e.hits[:8],
            "snippet": e.snippet[:260],
        })
    for m in semantic_matches[:8]:
        ledger.append({
            "cluster": f"semantic:{m.get('concept')}",
            "source": "semantic_recovery",
            "strength": m.get("score", 0),
            "verification_level": 2,
            "source_trust_weight": 0.35,
            "claim_vs_proof": "support_signal",
            "hits": m.get("matched_aliases", [])[:8],
            "snippet": "Concept-level recovery for candidates who may not use exact JD keywords.",
        })
    return ledger


def _add_timing(timings: dict[str, float] | None, key: str, elapsed: float) -> None:
    if timings is not None:
        timings[key] = timings.get(key, 0.0) + elapsed


def build_candidate_dna(candidate: dict[str, Any], jd: dict[str, Any], timings: dict[str, float] | None = None) -> CandidateDNA:
    p = _profile(candidate)
    text_start = time.perf_counter()
    text = full_candidate_text(candidate)
    _add_timing(timings, "candidate_text_seconds", time.perf_counter() - text_start)
    evidence_start = time.perf_counter()
    evidence = collect_evidence(candidate, jd)
    _add_timing(timings, "evidence_extraction_seconds", time.perf_counter() - evidence_start)
    semantic_start = time.perf_counter()
    semantic_score, semantic_matches = semantic_recovery(text, jd)
    semantic_dicts = [m.to_dict() for m in semantic_matches]
    _add_timing(timings, "semantic_recovery_seconds", time.perf_counter() - semantic_start)
    injection_start = time.perf_counter()
    injection = detect_prompt_injection(text)
    _add_timing(timings, "prompt_injection_seconds", time.perf_counter() - injection_start)

    retrieval = evidence_score(evidence, "retrieval_ranking")
    production = evidence_score(evidence, "production_ml")
    eval_depth = max(evidence_score(evidence, "evaluation_metrics"), evidence_score(evidence, "evaluation"))
    python_stack = evidence_score(evidence, "python_ai_stack")
    product_own = evidence_score(evidence, "product_ownership")
    career_retrieval = evidence_score(evidence, "retrieval_ranking", career_only=True)
    career_production = evidence_score(evidence, "production_ml", career_only=True)

    years = safe_float(p.get("years_of_experience"))
    seniority = seniority_score(years, jd)
    product_ctx = product_context_score(candidate, jd)
    behavior, behavior_details, behavior_pos, behavior_risks = behavioral_score(candidate)
    logistics, logistics_pos, logistics_risks = logistics_score(candidate, jd)

    career = clamp(0.32 * career_retrieval + 0.28 * career_production + 0.18 * product_own + 0.14 * eval_depth + 0.08 * semantic_score)
    technical = clamp(0.32 * retrieval + 0.22 * production + 0.16 * python_stack + 0.14 * eval_depth + 0.16 * semantic_score)
    role_dimensions = jd.get("role_dimensions", []) if isinstance(jd.get("role_dimensions"), list) else []
    role_dimension_scores: dict[str, float] = {}
    role_dimension_proof_scores: dict[str, float] = {}
    if role_dimensions:
        weighted_fit = 0.0
        weighted_proof = 0.0
        total_weight = 0.0
        for dim in role_dimensions:
            key = str(dim.get("key", ""))
            if not key:
                continue
            weight = float(dim.get("weight", 1.0) or 1.0)
            dim_score = evidence_score(evidence, key)
            proof_score = _evidence_score_any(evidence, [key], career_only=True, project_ok=True)
            role_dimension_scores[key] = round(dim_score, 6)
            role_dimension_proof_scores[key] = round(proof_score, 6)
            weighted_fit += weight * dim_score
            weighted_proof += weight * proof_score
            total_weight += weight
        # Only generic dynamic jobs should replace canonical technical/career scores
        # with a pure role-dimension average. The high-scoring Redrob checkpoint
        # used canonical cluster scoring; averaging optional role dimensions caused
        # the quality drop and score compression.
        dynamic_mode = str(jd.get("scoring_mode", "")).lower() == "dynamic_role_formula"
        if dynamic_mode and total_weight > 0:
            technical = clamp(weighted_fit / total_weight)
            career = clamp(weighted_proof / total_weight)

        # Compatibility bridge: dynamic/curated Role DNA dimensions use richer
        # keys like search_ranking_ownership or production_ml_systems, while
        # older downstream modules expect canonical retrieval_ranking,
        # production_ml and evaluation_depth scores. Preserve both.
        retrieval_keys = _dimension_keys(role_dimensions, "retrieval", "ranking", "search", "recommend", "matching")
        production_keys = _dimension_keys(role_dimensions, "production", "serving", "ml_system", "ml systems", "inference")
        evaluation_keys = _dimension_keys(role_dimensions, "evaluation", "metric", "experiment", "ranking_evaluation")
        product_keys = _dimension_keys(role_dimensions, "product", "startup", "marketplace", "hrtech", "ownership")
        retrieval = max(retrieval, _evidence_score_any(evidence, retrieval_keys))
        production = max(production, _evidence_score_any(evidence, production_keys))
        eval_depth = max(eval_depth, _evidence_score_any(evidence, evaluation_keys))
        product_own = max(product_own, _evidence_score_any(evidence, product_keys))
        career_retrieval = max(career_retrieval, _evidence_score_any(evidence, retrieval_keys, career_only=True, project_ok=True))
        career_production = max(career_production, _evidence_score_any(evidence, production_keys, career_only=True, project_ok=True))

    scores: dict[str, float] = {
        "retrieval_ranking": retrieval,
        "semantic_recovery": semantic_score,
        "production_ml": production,
        "evaluation_depth": eval_depth,
        "python_ai_stack": python_stack,
        "product_ownership": product_own,
        "career_evidence": career,
        "career_retrieval_evidence": career_retrieval,
        "career_production_evidence": career_production,
        "technical_fit": technical,
        "role_dimension_fit": technical,
        "career_proof_fit": career,
        "seniority_fit": seniority,
        "product_context": product_ctx,
        "behavioral_hireability": behavior,
        "logistics_fit": logistics,
    }

    verification_start = time.perf_counter()
    verification_report = verify_claims(candidate, jd, evidence, scores, behavior_details)
    _add_timing(timings, "verification_seconds", time.perf_counter() - verification_start)
    trap_start = time.perf_counter()
    trap_risk, trap_flags, risk_components = continuous_trap_risk(candidate, evidence, scores, verification_report, injection, behavior_details, jd)
    _add_timing(timings, "trap_analysis_seconds", time.perf_counter() - trap_start)
    confidence_start = time.perf_counter()
    prompt_safety = 1.0 - injection.risk
    confidence = confidence_from_verification(verification_report, behavior_details, prompt_safety, trap_risk)
    arch = classify_archetype(candidate, scores, semantic_score)
    _add_timing(timings, "confidence_archetype_seconds", time.perf_counter() - confidence_start)

    scores.update({
        "claim_evidence_gap": verification_report.claim_evidence_gap,
        "consistency_score": verification_report.consistency_score,
        "verification_strength": verification_report.verification_strength,
        "fake_seniority_risk": verification_report.fake_seniority_risk,
        "missing_verification_risk": verification_report.missing_verification_risk,
        "prompt_injection_risk": injection.risk,
        "trap_risk": trap_risk,
        "trap_penalty": trap_risk,
        "confidence": confidence,
    })
    behavior_details["trap_risk_category"] = trap_risk_category(trap_risk)
    behavior_details["role_dimension_scores"] = role_dimension_scores
    behavior_details["role_dimension_proof_scores"] = role_dimension_proof_scores

    positives: list[str] = []
    risks: list[str] = []
    if retrieval >= 0.60: positives.append("strong retrieval/ranking evidence")
    elif retrieval >= 0.35: positives.append("some retrieval/ranking evidence")
    elif semantic_score >= 0.38: positives.append("semantic recovery found adjacent search/matching evidence")
    else: risks.append("limited explicit retrieval/ranking evidence")
    if semantic_score >= 0.42: positives.append("plain-language semantic fit recovered")
    if production >= 0.55: positives.append("production ML/system deployment depth")
    elif production < 0.25: risks.append("weak production ML evidence")
    if eval_depth >= 0.45: positives.append("ranking/evaluation metric exposure")
    elif eval_depth < 0.18: risks.append("little evaluation metric evidence")
    if verification_report.claim_evidence_gap >= 0.25: risks.append("advanced claims need stronger proof")
    if confidence >= 0.78: positives.append("high assessment confidence")
    elif confidence < 0.55: risks.append("low confidence due to sparse or inconsistent evidence")
    if seniority >= 0.80: positives.append("seniority fits the role")
    elif seniority < 0.55: risks.append("seniority is outside preferred range")
    positives.extend(behavior_pos[:3]); positives.extend(logistics_pos[:2])
    risks.extend(behavior_risks[:3]); risks.extend(logistics_risks[:2]); risks.extend(trap_flags[:5]); risks.extend(injection.flags[:3])

    verification_dict = verification_report.to_dict()
    ledger_start = time.perf_counter()
    evidence_ledger = build_evidence_ledger(evidence, verification_dict, semantic_dicts)
    _add_timing(timings, "evidence_ledger_seconds", time.perf_counter() - ledger_start)

    return CandidateDNA(
        str(candidate.get("candidate_id", "")),
        str(p.get("headline", "")),
        str(p.get("current_title", "")),
        str(p.get("current_company", "")),
        str(p.get("location", "")),
        str(p.get("country", "")),
        years,
        arch,
        evidence,
        {k: round(float(v), 6) for k, v in scores.items()},
        behavior_details,
        positives[:10],
        risks[:12] if risks else ["no major risk flagged"],
        trap_flags,
        round(confidence, 6),
        semantic_dicts,
        verification_dict,
        injection.to_dict(),
        risk_components,
        evidence_ledger,
    )
