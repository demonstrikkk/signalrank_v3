"""Claim verification, consistency checks and confidence calibration."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

from .evidence_types import EvidenceItem
from .text import clamp, normalize_text, safe_float, tokenize

ADVANCED_AI_TERMS = {
    "faiss", "milvus", "qdrant", "weaviate", "pinecone", "reranking", "learning to rank",
    "ndcg", "mrr", "map", "rag", "llm", "lora", "qlora", "peft", "transformers",
    "vector search", "semantic search", "hybrid search", "recommendation system", "recommender",
    "mlops", "model serving", "kubernetes", "kubeflow", "bentoml", "mlflow"
}

HIGH_TRUST_SOURCES = {"career", "career_history", "project", "profile_and_career"}

@dataclass
class ClaimVerificationReport:
    evidence_coverage: float
    source_diversity: float
    career_evidence_depth: float
    claim_strength: float
    proof_strength: float
    claim_evidence_gap: float
    consistency_score: float
    verification_strength: float
    fake_seniority_risk: float
    missing_verification_risk: float
    checked_claims: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _skill_claim_strength(candidate: dict[str, Any], jd: dict[str, Any]) -> tuple[float, list[str]]:
    skill_names = []
    for s in candidate.get("skills", []) or []:
        if isinstance(s, dict):
            skill_names.append(str(s.get("name", "")))
    skill_text = normalize_text(" ".join(skill_names))
    hits = []
    for term in ADVANCED_AI_TERMS:
        if normalize_text(term) in skill_text:
            hits.append(term)
    # Also include JD cluster skill-list hits to avoid hardcoding only known terms.
    for cfg in jd.get("clusters", {}).values():
        for term in cfg.get("terms", []):
            nt = normalize_text(term)
            if nt and nt in skill_text and term not in hits:
                hits.append(term)
    return clamp(math.log1p(len(set(hits))) / math.log1p(18)), sorted(set(hits))[:30]


def _verification_strength(candidate: dict[str, Any], behavioral_details: dict[str, Any]) -> float:
    signals = candidate.get("redrob_signals") or {}
    verified = behavioral_details.get("verified", 0.0)
    github = behavioral_details.get("github_activity", 0.0)
    assessments = signals.get("skill_assessment_scores") or {}
    assessment_strength = 0.0
    if isinstance(assessments, dict) and assessments:
        vals = [safe_float(v) for v in assessments.values()]
        assessment_strength = clamp((sum(vals) / max(1, len(vals))) / 100.0)
    return clamp(0.45 * verified + 0.30 * github + 0.25 * assessment_strength)


def _consistency(candidate: dict[str, Any], claim_strength: float, proof_strength: float) -> tuple[float, float, list[str]]:
    profile = candidate.get("profile") or {}
    title = normalize_text(profile.get("current_title", ""))
    years = safe_float(profile.get("years_of_experience"), 0.0)
    skill_count = len(candidate.get("skills", []) or [])
    flags: list[str] = []
    risk = 0.0

    senior_titles = ["principal", "staff", "lead", "architect", "head", "director", "senior"]
    if years < 3 and any(t in title for t in senior_titles):
        risk += 0.28; flags.append("senior title with low stated experience")
    if years < 3 and skill_count >= 18:
        risk += 0.22; flags.append("many advanced skills for low experience")
    if claim_strength >= 0.72 and proof_strength < 0.35:
        risk += 0.26; flags.append("advanced claims not supported by career evidence")
    if years > 14 and "intern" in title:
        risk += 0.18; flags.append("title/seniority mismatch")
    return clamp(1.0 - risk), clamp(risk), flags


def verify_claims(candidate: dict[str, Any], jd: dict[str, Any], evidence: list[EvidenceItem], scores: dict[str, float], behavioral_details: dict[str, Any]) -> ClaimVerificationReport:
    high_evidence = [e for e in evidence if e.strength >= 0.25]
    clusters_with_evidence = {e.cluster for e in high_evidence}
    sources = {e.source.split("[")[0] for e in high_evidence}
    career_items = [e for e in high_evidence if e.source.startswith(("career_history", "project")) or e.source in HIGH_TRUST_SOURCES]

    role_dimensions = jd.get("role_dimensions", []) if isinstance(jd.get("role_dimensions"), list) else []
    if role_dimensions:
        important_clusters = [str(dim.get("key")) for dim in role_dimensions if dim.get("required") and dim.get("key")][:5]
        if len(important_clusters) < 3:
            important_clusters += [str(dim.get("key")) for dim in role_dimensions if dim.get("key") and str(dim.get("key")) not in important_clusters][:5 - len(important_clusters)]
    else:
        important_clusters = ["retrieval_ranking", "production_ml", "evaluation_metrics", "python_ai_stack", "product_ownership"]
    evidence_coverage = clamp(len(set(important_clusters) & clusters_with_evidence) / max(1, len(important_clusters)))
    source_diversity = clamp(len(sources) / 4.0)
    career_evidence_depth = clamp(sum(e.strength for e in career_items) / 4.0)
    claim_strength, claim_hits = _skill_claim_strength(candidate, jd)
    proof_strength = clamp(0.50 * scores.get("career_proof_fit", scores.get("career_evidence", 0.0)) + 0.30 * scores.get("retrieval_ranking", 0.0) + 0.20 * scores.get("production_ml", 0.0))
    claim_evidence_gap = clamp(max(0.0, claim_strength - proof_strength))
    consistency_score, fake_seniority_risk, consistency_flags = _consistency(candidate, claim_strength, proof_strength)
    verification_strength = _verification_strength(candidate, behavioral_details)
    missing_verification_risk = clamp(max(0.0, claim_strength - verification_strength) * 0.45)

    checked_claims: list[dict[str, Any]] = []
    for cluster in important_clusters:
        cluster_items = [e for e in evidence if e.cluster == cluster]
        level = 0
        if any(e.source == "skills" for e in cluster_items): level = max(level, 1)
        if any(e.source == "profile" for e in cluster_items): level = max(level, 2)
        if any(e.source.startswith(("career_history", "project")) for e in cluster_items): level = max(level, 3)
        if any(any(tok in normalize_text(e.snippet) for tok in ["improved", "reduced", "%", "latency", "users", "scale", "production", "launched"]) for e in cluster_items): level = max(level, 4)
        if verification_strength >= 0.55 and level >= 2: level = max(level, 5)
        checked_claims.append({
            "cluster": cluster,
            "verification_level": level,
            "support": "high" if level >= 4 else "medium" if level >= 2 else "weak" if level == 1 else "missing",
            "evidence_count": len(cluster_items),
            "sample_hits": sorted({h for e in cluster_items for h in e.hits})[:8],
        })
    for flag in consistency_flags:
        checked_claims.append({"cluster": "consistency", "verification_level": 0, "support": "risk", "evidence_count": 0, "sample_hits": [flag]})

    return ClaimVerificationReport(
        round(evidence_coverage, 6), round(source_diversity, 6), round(career_evidence_depth, 6),
        round(claim_strength, 6), round(proof_strength, 6), round(claim_evidence_gap, 6),
        round(consistency_score, 6), round(verification_strength, 6), round(fake_seniority_risk, 6),
        round(missing_verification_risk, 6), checked_claims[:20]
    )


def confidence_from_verification(report: ClaimVerificationReport, behavioral_details: dict[str, Any], prompt_safety: float, trap_risk: float) -> float:
    behavioral_completeness = clamp(0.5 * behavioral_details.get("profile_completeness", 0.0) + 0.5 * (1.0 if behavioral_details else 0.0))
    confidence = (
        0.25 * report.evidence_coverage +
        0.20 * report.source_diversity +
        0.18 * report.career_evidence_depth +
        0.15 * report.consistency_score +
        0.10 * report.verification_strength +
        0.07 * behavioral_completeness +
        0.05 * prompt_safety
    )
    confidence -= 0.18 * report.claim_evidence_gap
    confidence -= 0.15 * trap_risk
    return round(clamp(confidence), 6)
