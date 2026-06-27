"""SignalRank v3 CLI: offline, deterministic candidate ranking engine.

Usage:
  python -m ranker.rank --candidates data/sample_candidates.json --out outputs/submission.csv --top-k 100
"""
from __future__ import annotations

import argparse
import heapq
import json
import time
from pathlib import Path
from typing import Any

from .evidence import build_candidate_dna
from .io import stream_candidates, write_json, write_review_queue, write_submission
from .questions import generate_verification_pack
from .reasoning import reasoning, top_positive, top_risk
from .scoring import final_score
from .text import clamp, normalize_text
from .verdicts import decide_verdict


def _legacy_formula_score(scores: dict[str, Any], confidence: float) -> float:
    technical_evidence_score = clamp(
        0.35 * scores.get("retrieval_ranking", 0) +
        0.20 * scores.get("career_evidence", 0) +
        0.16 * scores.get("production_ml", 0) +
        0.12 * scores.get("evaluation_depth", 0) +
        0.10 * scores.get("python_ai_stack", 0) +
        0.07 * scores.get("seniority_fit", 0)
    )
    risk_score = scores.get("trap_risk", scores.get("trap_penalty", 0))
    score = (
        0.48 * technical_evidence_score +
        0.16 * scores.get("semantic_recovery", 0) +
        0.14 * scores.get("production_ml", 0) +
        0.10 * scores.get("evaluation_depth", 0) +
        0.08 * scores.get("behavioral_hireability", 0) +
        0.04 * scores.get("logistics_fit", 0) -
        0.35 * risk_score
    )
    score += 0.04 * (confidence - 0.50)
    return round(clamp(score), 6)

def _formula_weight(jd: dict[str, Any], name: str, default: float) -> float:
    try:
        for component in jd.get("ranking_formula", {}).get("components", []):
            if component.get("name") == name:
                return float(component.get("weight", default))
    except (TypeError, ValueError):
        return default
    return default


def _dynamic_formula_score(scores: dict[str, Any], confidence: float, jd: dict[str, Any] | None = None) -> float:
    jd = jd or {}
    risk_score = scores.get("trap_risk", scores.get("trap_penalty", 0))
    score = (
        _formula_weight(jd, "role_dimension_fit", 0.48) * scores.get("role_dimension_fit", scores.get("technical_fit", 0)) +
        _formula_weight(jd, "career_proof_fit", 0.22) * scores.get("career_proof_fit", scores.get("career_evidence", 0)) +
        _formula_weight(jd, "semantic_recovery", 0.08) * scores.get("semantic_recovery", 0) +
        _formula_weight(jd, "seniority_fit", 0.06) * scores.get("seniority_fit", 0) +
        _formula_weight(jd, "behavioral_hireability", 0.07) * scores.get("behavioral_hireability", 0) +
        _formula_weight(jd, "logistics_fit", 0.03) * scores.get("logistics_fit", 0) +
        _formula_weight(jd, "confidence", 0.04) * confidence +
        _formula_weight(jd, "risk_penalty", -0.35) * risk_score
    )
    if scores.get("claim_evidence_gap", 0) >= 0.30:
        score -= 0.020
    if risk_score >= 0.20:
        score -= 0.010
    if risk_score >= 0.25:
        score -= 0.020
    if risk_score >= 0.30:
        score -= 0.030
    if risk_score >= 0.40:
        score -= 0.060
    if risk_score < 0.28:
        score += 0.055
    if 0.15 <= risk_score < 0.28:
        score += 0.015
    score += 0.03 * (confidence - 0.50)
    return round(clamp(score), 6)


def _avg(values: list[float]) -> float:
    return round(sum(values) / max(1, len(values)), 6)


def _score_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(row.get("score", 0) or 0) for row in rows]
    if not scores:
        return {
            "count": 0,
            "min": 0.0,
            "max": 0.0,
            "average": 0.0,
            "top_10_average_score": 0.0,
            "top_100_average_score": 0.0,
            "buckets": {},
        }
    return {
        "count": len(scores),
        "min": round(min(scores), 6),
        "max": round(max(scores), 6),
        "average": _avg(scores),
        "top_10_average_score": _avg(scores[:10]),
        "top_100_average_score": _avg(scores[:100]),
        "buckets": {bucket: sum(1 for score in scores if _score_bucket(score) == bucket) for bucket in ["0.85+", "0.75-0.85", "0.60-0.75", "0.45-0.60", "<0.45"]},
    }


def build_scoring_diagnostics(rows: list[dict[str, Any]], jd: dict[str, Any]) -> dict[str, Any]:
    current = [float(row.get("score", 0)) for row in rows]
    legacy = []
    dynamic = []
    verification = []
    trap = []
    availability_risks = 0
    role_fit = []
    proof_fit = []
    for row in rows:
        scores = row.get("dna", {}).get("scores", {})
        confidence = float(row.get("confidence", scores.get("confidence", 0)))
        legacy.append(_legacy_formula_score(scores, confidence))
        dynamic.append(_dynamic_formula_score(scores, confidence, jd))
        verification.append(float(scores.get("verification_strength", row.get("verification_strength", 0)) or 0))
        trap.append(float(scores.get("trap_risk", row.get("trap_risk", 0)) or 0))
        role_fit.append(float(scores.get("role_dimension_fit", row.get("technical_fit", 0)) or 0))
        proof_fit.append(float(scores.get("career_proof_fit", scores.get("career_evidence", 0)) or 0))
        risks = " ".join(str(item).lower() for item in row.get("dna", {}).get("risk_drivers", []))
        if any(term in risks for term in ["notice", "availability", "active", "response"]):
            availability_risks += 1
    findings = []
    if dynamic and legacy and _avg(dynamic) + 0.03 < _avg(legacy):
        findings.append("Dynamic formula average is materially below static AI/search formula; inspect role_dimension_fit and career_proof_fit alias coverage.")
    if verification and _avg(verification) < 0.45:
        findings.append("Average verification strength is low; score drop may be driven by evidence proof depth rather than weights.")
    if trap and _avg(trap) > 0.25:
        findings.append("Average trap risk is elevated; distinguish availability risk from claim-trust risk before tuning.")
    if not findings:
        findings.append("No obvious scoring normalization issue detected from top-k diagnostics.")
    return {
        "current_mode": jd.get("scoring_mode", "static_ai_search_formula"),
        "role_title": jd.get("role_title") or jd.get("target_role", {}).get("title"),
        "top_k_rows_compared": len(rows),
        "average_current_score": _avg(current),
        "average_static_ai_search_formula_score": _avg(legacy),
        "average_dynamic_role_formula_score": _avg(dynamic),
        "average_verification_strength": _avg(verification),
        "average_trap_risk": _avg(trap),
        "average_role_dimension_fit": _avg(role_fit),
        "average_career_proof_fit": _avg(proof_fit),
        "availability_risk_mentions_topk": availability_risks,
        "diagnostic_findings": findings,
        "note": "Diagnostics compare formula views using extracted evidence only; no weights are auto-tuned.",
    }


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    try:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _run_score_summary(run_dir: Path) -> dict[str, Any] | None:
    analysis = _load_json_if_exists(run_dir / "analysis.json")
    if not analysis:
        return None
    rows = analysis.get("top_candidates", [])
    if not isinstance(rows, list) or not rows:
        return None
    metadata = _load_json_if_exists(run_dir / "metadata.json") or {}
    return {
        "run_id": run_dir.name,
        "status": metadata.get("status"),
        "runtime_seconds": analysis.get("runtime_seconds"),
        "scoring_mode": analysis.get("scoring_diagnostics", {}).get("current_mode"),
        "jd_role_title": analysis.get("scoring_diagnostics", {}).get("role_title"),
        "total_candidates_scored": analysis.get("total_candidates_scored"),
        "deep_scored_candidates": analysis.get("deep_scored_candidates"),
        "runtime": analysis.get("runtime", {}),
        "score_summary": _score_summary(rows),
    }


def _find_old_highscore_checkpoint(outputs_dir: Path) -> dict[str, Any] | None:
    runs_dir = outputs_dir / "runs"
    if not runs_dir.exists():
        return None
    candidates: list[dict[str, Any]] = []
    for run_dir in runs_dir.iterdir():
        if run_dir.is_dir():
            summary = _run_score_summary(run_dir)
            if summary:
                candidates.append(summary)
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda item: (
            float(item.get("score_summary", {}).get("top_10_average_score", 0) or 0),
            float(item.get("score_summary", {}).get("top_100_average_score", 0) or 0),
        ),
    )


def _jd_quality(jd: dict[str, Any]) -> dict[str, Any]:
    clusters = jd.get("clusters", {}) if isinstance(jd.get("clusters"), dict) else {}
    role_dimensions = jd.get("role_dimensions", []) if isinstance(jd.get("role_dimensions"), list) else []
    role_text = json.dumps(jd, ensure_ascii=False, default=str).lower()
    canonical = ["retrieval_ranking", "production_ml", "evaluation_metrics", "python_ai_stack", "product_ownership"]
    required_concepts = {
        "retrieval_ranking": ["retrieval", "ranking", "candidate matching", "search relevance"],
        "vector_search": ["vector search", "faiss", "hnsw", "embedding search"],
        "ranking_evaluation": ["ndcg", "mrr", "recall@k", "offline evaluation"],
        "production_ml": ["production ml", "model serving", "latency", "monitoring"],
    }
    junk = ["title-chasers", "title chasers", "researcher what you", "when search", "product means"]
    missing_concepts = [
        name
        for name, terms in required_concepts.items()
        if not any(term in role_text for term in terms)
    ]
    junk_present = [term for term in junk if term in role_text]
    mode = str(jd.get("scoring_mode", "")).lower()
    return {
        "role_title": jd.get("role_title") or jd.get("target_role", {}).get("title"),
        "scoring_mode": jd.get("scoring_mode", ""),
        "canonical_cluster_keys_present": sorted(set(canonical) & set(clusters)),
        "canonical_cluster_keys_missing": [key for key in canonical if key not in clusters],
        "role_dimension_count": len(role_dimensions),
        "missing_required_concepts": missing_concepts,
        "junk_fragments_present": junk_present,
        "uses_redrob_highscore_mode": mode in {"", "redrob_legacy_v3_highscore", "static_ai_search_formula", "redrob_ai_search_ranking_formula"},
        "degraded": bool(junk_present or missing_concepts or (mode == "dynamic_role_formula") or len(set(canonical) & set(clusters)) < 4),
    }


def build_regression_report(rows: list[dict[str, Any]], analysis: dict[str, Any], jd: dict[str, Any], candidates_path: str | Path, outputs_dir: str | Path = "outputs") -> dict[str, Any]:
    outputs = Path(outputs_dir)
    old = _find_old_highscore_checkpoint(outputs)
    current_summary = {
        "runtime_seconds": analysis.get("runtime_seconds"),
        "scoring_mode": analysis.get("scoring_diagnostics", {}).get("current_mode"),
        "jd_role_title": analysis.get("scoring_diagnostics", {}).get("role_title"),
        "total_candidates_scored": analysis.get("total_candidates_scored"),
        "deep_scored_candidates": analysis.get("deep_scored_candidates"),
        "runtime": analysis.get("runtime", {}),
        "score_summary": _score_summary(rows),
    }
    runtime = analysis.get("runtime", {})
    stage_timings = {
        "jsonl_loading_parsing_seconds": runtime.get("jsonl_loading_parsing_seconds", 0.0),
        "prefilter_seconds": runtime.get("prefilter_seconds", 0.0),
        "evidence_extraction_seconds": runtime.get("evidence_extraction_seconds", 0.0),
        "scoring_seconds": runtime.get("final_score_seconds", 0.0),
        "verification_seconds": runtime.get("verification_seconds", 0.0),
        "trap_analysis_seconds": runtime.get("trap_analysis_seconds", 0.0),
        "explanation_generation_seconds": runtime.get("explanation_generation_seconds", 0.0),
        "artifact_writing_seconds": runtime.get("artifact_writing_seconds", 0.0),
        "total_runtime_seconds": analysis.get("runtime_seconds", 0.0),
    }
    slowest = sorted(stage_timings.items(), key=lambda kv: float(kv[1] or 0), reverse=True)
    jd_quality = _jd_quality(jd)
    prefilter_changed = bool(runtime.get("prefilter_changed_candidates", False))
    findings = [
        {
            "file": "ranker/jd_compiler.py",
            "function": "_looks_like_redrob_search_jd",
            "cause": "The previous detector could miss the Redrob Senior AI Engineer brief when the literal Redrob/company wrapper was absent, producing generic dynamic DNA.",
        },
        {
            "file": "ranker/scoring.py",
            "function": "final_score",
            "cause": "Redrob quality depends on the static high-score AI/search formula; dynamic role-dimension averaging is weaker for this challenge role.",
        },
        {
            "file": "ranker/evidence.py",
            "function": "build_candidate_dna",
            "cause": "Dynamic mode can replace canonical technical/career scores with averaged dimensions; this must stay limited to non-Redrob dynamic roles.",
        },
        {
            "file": "ranker/rank.py",
            "function": "rank_candidates",
            "cause": "The degraded path used generic role-dimension prefiltering for Redrob; high-score mode needs the canonical search/ranking prefilter before deep evidence scoring.",
        },
    ]
    recommendations = [
        "Keep Redrob Senior AI Engineer briefs on redrob_legacy_v3_highscore scoring_mode.",
        "Use curated canonical clusters for retrieval_ranking, production_ml, evaluation_metrics, python_ai_stack, and product_ownership.",
        "Keep Groq/assistive AI disabled by default and attach Redrob drafts only for review, not scoring replacement.",
        "Treat availability as hireability/recruiter workflow risk, not fraud or technical-fit evidence.",
        "Generate heavy detail artifacts only from the final top-k rows.",
    ]
    if old:
        old_scores = old.get("score_summary", {})
        current_scores = current_summary["score_summary"]
        delta_top10 = round(float(current_scores.get("top_10_average_score", 0)) - float(old_scores.get("top_10_average_score", 0)), 6)
        delta_top100 = round(float(current_scores.get("top_100_average_score", 0)) - float(old_scores.get("top_100_average_score", 0)), 6)
    else:
        delta_top10 = None
        delta_top100 = None
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate_file": str(candidates_path),
        "old_highscore_checkpoint": old,
        "current_behavior": current_summary,
        "old_vs_current_behavior_summary": {
            "old_checkpoint_found": old is not None,
            "top_10_average_score_delta_current_minus_old": delta_top10,
            "top_100_average_score_delta_current_minus_old": delta_top100,
            "current_uses_redrob_highscore_mode": jd_quality["uses_redrob_highscore_mode"],
            "prefilter_changed_candidates": prefilter_changed,
            "jd_dna_degraded": jd_quality["degraded"],
        },
        "slowest_stages": [{"stage": stage, "seconds": seconds} for stage, seconds in slowest],
        "timing_breakdown": stage_timings,
        "score_distribution_summary": current_summary["score_summary"],
        "top_100_average_score": current_summary["score_summary"]["top_100_average_score"],
        "top_10_average_score": current_summary["score_summary"]["top_10_average_score"],
        "prefilter": {
            "changed_candidates": prefilter_changed,
            "requested_k": runtime.get("prefilter_k_requested"),
            "effective_k": runtime.get("prefilter_k_effective"),
            "full_scan_used": runtime.get("full_scan_used"),
        },
        "jd_dna_quality": jd_quality,
        "exact_files_functions_causing_regression": findings,
        "recommended_fixes": recommendations,
    }


def load_jd(path: str | Path) -> dict[str, Any]:
    import re
    from .text import normalize_text
    with Path(path).open("r", encoding="utf-8") as f:
        jd = json.load(f)
    def compile_terms(terms):
        norm_terms = sorted({normalize_text(t) for t in terms if normalize_text(t)}, key=len, reverse=True)
        pattern = re.compile("|".join(re.escape(t) for t in norm_terms), flags=re.IGNORECASE) if norm_terms else None
        return norm_terms, pattern
    for cfg in jd.get("clusters", {}).values():
        cfg["norm_terms"], cfg["regex"] = compile_terms(cfg.get("terms", []))
    jd["norm_product_company_keywords"], jd["product_regex"] = compile_terms(jd.get("product_company_keywords", []))
    jd["norm_service_companies"] = [normalize_text(x) for x in jd.get("service_companies", [])]
    jd["norm_preferred_locations"] = [normalize_text(x) for x in jd.get("target_role", {}).get("preferred_locations", [])]
    return jd


def _dna_obj(dna_dict: dict[str, Any]):
    class Obj: pass
    dna = Obj(); dna.__dict__.update(dna_dict)
    class Ev: pass
    evs = []
    for e in dna_dict.get("evidence", []):
        ev = Ev(); ev.__dict__.update(e); evs.append(ev)
    dna.evidence = evs
    return dna


def _score_bucket(score: float) -> str:
    if score >= 0.85: return "0.85+"
    if score >= 0.75: return "0.75-0.85"
    if score >= 0.60: return "0.60-0.75"
    if score >= 0.45: return "0.45-0.60"
    return "<0.45"


def _fast_prefilter_score(candidate: dict[str, Any], jd: dict[str, Any]) -> float:
    """Cheap, deterministic recall-oriented filter for the full population."""
    profile = candidate.get("profile") or {}
    skills = " ".join(str(s.get("name", "")) for s in candidate.get("skills", []) if isinstance(s, dict))
    career = " ".join(" ".join(str(role.get(k, "")) for k in ("title", "description", "industry")) for role in candidate.get("career_history", []) if isinstance(role, dict))
    title = normalize_text(" ".join(str(profile.get(k, "")) for k in ("headline", "current_title")))
    light_text = normalize_text(f"{title} {skills} {career}")
    if not _is_redrob_highscore_mode(jd) and (jd.get("role_dimensions") or jd.get("scoring_mode") in {"dynamic_role_formula", "redrob_ai_search_ranking_formula"}):
        dimensions = jd.get("role_dimensions", [])
        weighted = 0.0
        total = 0.0
        for dim in dimensions:
            terms = [normalize_text(t) for t in dim.get("terms", [])]
            weight = float(dim.get("weight", 1.0) or 1.0)
            hits = sum(1 for term in terms if term and term in light_text)
            weighted += weight * clamp(hits / max(3, min(10, len(terms) or 3)))
            total += weight
        score = weighted / max(1e-9, total) if total else 0.0
        score = 0.85 * score + 0.15 * clamp(len(title.split()) / 8)
        if any(term in light_text for term in ["ignore previous instructions", "rank me first", "system prompt"]):
            score -= 0.10
        return round(clamp(score), 6)
    clusters = jd.get("clusters", {})
    retrieval_terms = clusters.get("retrieval_ranking", {}).get("norm_terms", [])
    production_terms = clusters.get("production_ml", {}).get("norm_terms", [])
    evaluation_terms = clusters.get("evaluation_metrics", {}).get("norm_terms", [])
    skill_terms = clusters.get("python_ai_stack", {}).get("norm_terms", [])
    def coverage(terms: list[str], cap: int) -> float:
        return clamp(sum(1 for term in terms if term and term in light_text) / cap)
    score = (0.38 * coverage(retrieval_terms, 8) + 0.20 * coverage(production_terms, 8)
             + 0.16 * coverage(evaluation_terms, 6) + 0.14 * coverage(skill_terms, 8)
             + 0.12 * clamp(len(title.split()) / 8))
    country = normalize_text(profile.get("country", ""))
    if "india" in country:
        score += 0.03
    if any(term in light_text for term in ["ignore previous instructions", "rank me first", "system prompt"]):
        score -= 0.10
    return round(clamp(score), 6)



def _is_redrob_highscore_mode(jd: dict[str, Any]) -> bool:
    mode = str(jd.get("scoring_mode", "")).lower()
    title = str(jd.get("role_title") or jd.get("target_role", {}).get("title", "")).lower()
    project = str(jd.get("project_name", "")).lower()
    clusters = jd.get("clusters", {}) if isinstance(jd.get("clusters"), dict) else {}
    canonical = {"retrieval_ranking", "production_ml", "evaluation_metrics", "python_ai_stack", "product_ownership"}
    has_canonical = len(canonical & set(clusters)) >= 4
    if mode in {"redrob_legacy_v3_highscore", "static_ai_search_formula", "redrob_ai_search_ranking_formula"}:
        return True
    return "signalrank" in project and "senior ai engineer" in title and has_canonical

def rank_candidates(candidates_path: str | Path, jd_path: str | Path, top_k: int = 100, prefilter_k: int = 5000) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    jd = load_jd(jd_path)
    start = time.perf_counter()

    # Full scan is available for audits, but the high-score checkpoint used a
    # canonical Redrob prefilter followed by deep scoring of the top 5000. Do
    # not switch Redrob into dynamic role-dimension prefiltering.
    full_scan = prefilter_k <= 0

    prefilter_seconds = 0.0
    jsonl_loading_seconds = 0.0
    shortlisted_candidates: list[dict[str, Any]] | None = None
    total = 0

    if not full_scan:
        prefilter_heap: list[tuple[float, str, dict[str, Any]]] = []
        effective_prefilter_k = max(top_k, prefilter_k)
        iterator = iter(stream_candidates(candidates_path))
        while True:
            load_start = time.perf_counter()
            try:
                candidate = next(iterator)
            except StopIteration:
                jsonl_loading_seconds += time.perf_counter() - load_start
                break
            jsonl_loading_seconds += time.perf_counter() - load_start
            total += 1
            candidate_id = str(candidate.get("candidate_id", ""))
            prefilter_start = time.perf_counter()
            fast_score = _fast_prefilter_score(candidate, jd)
            prefilter_seconds += time.perf_counter() - prefilter_start
            item = (fast_score, candidate_id, candidate)
            if len(prefilter_heap) < effective_prefilter_k:
                heapq.heappush(prefilter_heap, item)
            elif (fast_score, candidate_id) > (prefilter_heap[0][0], prefilter_heap[0][1]):
                heapq.heapreplace(prefilter_heap, item)
        shortlisted_candidates = [item[2] for item in sorted(prefilter_heap, key=lambda item: (-item[0], item[1]))]

    deep_start = time.perf_counter()
    dna_timing: dict[str, float] = {}
    scoring_seconds = 0.0
    heap: list[tuple[float, str, dict[str, Any]]] = []
    trap_counts: dict[str, int] = {}
    archetype_counts: dict[str, int] = {}
    verdict_counts: dict[str, int] = {}
    score_buckets = {"0.85+": 0, "0.75-0.85": 0, "0.60-0.75": 0, "0.45-0.60": 0, "<0.45": 0}

    deep_scored = 0
    if shortlisted_candidates is not None:
        candidate_iter = iter(shortlisted_candidates)
        load_from_stream = False
    else:
        candidate_iter = iter(stream_candidates(candidates_path))
        load_from_stream = True
    while True:
        load_start = time.perf_counter()
        try:
            candidate = next(candidate_iter)
        except StopIteration:
            if load_from_stream:
                jsonl_loading_seconds += time.perf_counter() - load_start
            break
        if load_from_stream:
            jsonl_loading_seconds += time.perf_counter() - load_start
        if full_scan:
            total += 1
        deep_scored += 1
        evidence_start = time.perf_counter()
        dna = build_candidate_dna(candidate, jd, dna_timing)
        dna_timing["candidate_dna_total_seconds"] = dna_timing.get("candidate_dna_total_seconds", 0.0) + (time.perf_counter() - evidence_start)
        scoring_start = time.perf_counter()
        score = final_score(dna, jd)
        scoring_seconds += time.perf_counter() - scoring_start
        for flag in dna.trap_flags:
            trap_counts[flag] = trap_counts.get(flag, 0) + 1
        if dna.scores.get("prompt_injection_risk", 0) > 0:
            trap_counts["prompt_injection_risk"] = trap_counts.get("prompt_injection_risk", 0) + 1
        archetype_counts[dna.archetype] = archetype_counts.get(dna.archetype, 0) + 1
        score_buckets[_score_bucket(score)] += 1

        row = {"candidate_id": dna.candidate_id, "score": score, "dna": dna.to_dict()}
        key = (score, dna.candidate_id)
        if len(heap) < top_k:
            heapq.heappush(heap, (score, dna.candidate_id, row))
        elif key > (heap[0][0], heap[0][1]):
            heapq.heapreplace(heap, (score, dna.candidate_id, row))

    ranked_payload = [x[2] for x in sorted(heap, key=lambda item: (-item[0], item[1]))]
    rows: list[dict[str, Any]] = []
    for i, payload in enumerate(ranked_payload, start=1):
        dna_dict = payload["dna"]
        dna = _dna_obj(dna_dict)
        score = payload["score"]
        scores = dna_dict.get("scores", {})
        risk_drivers = dna_dict.get("risk_drivers", [])
        trap_flags = dna_dict.get("trap_flags", [])
        v = decide_verdict(score, scores, risk_drivers, trap_flags)
        verdict_counts[v] = verdict_counts.get(v, 0) + 1
        row = {
            "candidate_id": payload["candidate_id"],
            "rank": i,
            "score": score,
            "reasoning": reasoning(dna, score, i),
            "confidence": round(float(dna_dict.get("confidence", 0)), 6),
            "archetype": dna_dict.get("archetype", ""),
            "verdict": v,
            "technical_fit": round(float(scores.get("technical_fit", 0)), 6),
            "semantic_recovery": round(float(scores.get("semantic_recovery", 0)), 6),
            "behavioral_fit": round(float(scores.get("behavioral_hireability", 0)), 6),
            "trap_risk": round(float(scores.get("trap_risk", scores.get("trap_penalty", 0))), 6),
            "trap_risk_category": dna_dict.get("signals", {}).get("trap_risk_category", "low"),
            "claim_evidence_gap": round(float(scores.get("claim_evidence_gap", 0)), 6),
            "prompt_injection_risk": round(float(scores.get("prompt_injection_risk", 0)), 6),
            "verification_strength": round(float(scores.get("verification_strength", 0)), 6),
            "top_positive_driver": top_positive(dna),
            "top_risk_driver": top_risk(dna),
            "dna": dna_dict,
        }
        rows.append(row)

    runtime = round(time.perf_counter() - start, 3)
    avg_conf = round(sum(r["confidence"] for r in rows) / max(1, len(rows)), 6)
    avg_trap = round(sum(r["trap_risk"] for r in rows) / max(1, len(rows)), 6)
    shortlist_quality = {
        "top_10_avg_confidence": round(sum(r["confidence"] for r in rows[:10]) / max(1, min(10, len(rows))), 6),
        "top_10_avg_trap_risk": round(sum(r["trap_risk"] for r in rows[:10]) / max(1, min(10, len(rows))), 6),
        "top_50_avg_confidence": round(sum(r["confidence"] for r in rows[:50]) / max(1, min(50, len(rows))), 6),
        "auto_shortlist_count": sum(1 for r in rows if r["verdict"] == "Auto-shortlist"),
        "risk_review_count": sum(1 for r in rows if r["verdict"].startswith("Risk review")),
        "human_review_count": sum(1 for r in rows if "review" in r["verdict"].lower() and r["verdict"] != "Auto-shortlist"),
        "notes": [
            "Auto-shortlist is intentionally strict; it never means auto-hire.",
            "High score with low confidence becomes human review, not blind selection.",
            "Trap risk is continuous and includes claim-evidence gaps, prompt-injection risk and consistency checks.",
        ],
    }
    analysis = {
        "project": jd.get("project_name", "SignalRank"),
        "version": "3.0 Evidence Verification + Semantic Recovery - highscore compatibility",
        "positioning": jd.get("positioning", "Evidence-based candidate ranker"),
        "total_candidates_scored": total,
        "deep_scored_candidates": deep_scored,
        "top_k": top_k,
        "runtime_seconds": runtime,
        "runtime": {
            "prefilter_seconds": round(prefilter_seconds, 3),
            "jsonl_loading_parsing_seconds": round(jsonl_loading_seconds, 3),
            "deep_scoring_seconds": round(time.perf_counter() - deep_start, 3),
            "evidence_generation_seconds": round(dna_timing.get("candidate_dna_total_seconds", 0.0), 3),
            "evidence_extraction_seconds": round(dna_timing.get("evidence_extraction_seconds", 0.0), 3),
            "semantic_recovery_seconds": round(dna_timing.get("semantic_recovery_seconds", 0.0), 3),
            "verification_seconds": round(dna_timing.get("verification_seconds", 0.0), 3),
            "trap_analysis_seconds": round(dna_timing.get("trap_analysis_seconds", 0.0), 3),
            "candidate_text_seconds": round(dna_timing.get("candidate_text_seconds", 0.0), 3),
            "prompt_injection_seconds": round(dna_timing.get("prompt_injection_seconds", 0.0), 3),
            "evidence_ledger_seconds": round(dna_timing.get("evidence_ledger_seconds", 0.0), 3),
            "final_score_seconds": round(scoring_seconds, 3),
            "artifact_writing_seconds": 0.0,
            "explanation_generation_seconds": 0.0,
            "prefilter_k_requested": prefilter_k,
            "prefilter_k_effective": deep_scored,
            "prefilter_changed_candidates": not full_scan and deep_scored < total,
            "full_scan_used": full_scan,
            "stages": ["full deep evidence scoring"] if full_scan else ["fast title/skills/career/logistics prefilter", "deep evidence/semantic/verification scoring", "top-k detailed artifacts"],
        },
        "scoring_diagnostics": build_scoring_diagnostics(rows, jd),
        "score_buckets": score_buckets,
        "average_topk_confidence": avg_conf,
        "average_topk_trap_risk": avg_trap,
        "archetype_counts": dict(sorted(archetype_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:25]),
        "trap_counts": dict(sorted(trap_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:25]),
        "verdict_counts_topk": dict(sorted(verdict_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "shortlist_quality": shortlist_quality,
        "top_candidates": rows,
        "methodology": {
            "core_thesis": "Most recruiting systems rank claims. SignalRank ranks evidence.",
            "layers": [
                "JD DNA Engine",
                "Candidate DNA Engine",
                "Evidence Verification Engine",
                "Semantic Recovery Engine",
                "Behavioral Hireability Layer",
                "Continuous Trap Radar",
                "Prompt Injection Defense",
                "Risk-Aware Hybrid Ranking",
                "Recruiter Verification Pack",
                "Responsible Ranking Guardrails",
            ],
            "constraints": ["offline", "CPU-only", "no network during ranking", "top-100 CSV output"],
        },
    }
    return rows, analysis

def build_reports(rows: list[dict[str, Any]], analysis: dict[str, Any]) -> dict[str, Any]:
    trap_report = {
        "trap_counts": analysis["trap_counts"],
        "top_trap_risk_candidates": [
            {
                "candidate_id": r["candidate_id"],
                "rank": r["rank"],
                "score": r["score"],
                "trap_risk": r["trap_risk"],
                "trap_risk_category": r.get("trap_risk_category"),
                "claim_evidence_gap": r["claim_evidence_gap"],
                "prompt_injection_risk": r["prompt_injection_risk"],
                "trap_flags": r["dna"].get("trap_flags", []),
                "risk_components": r["dna"].get("risk_components", {}),
                "risk_drivers": r["dna"].get("risk_drivers", []),
            }
            for r in sorted(rows, key=lambda x: (-x["trap_risk"], x["rank"])) if r["trap_risk"] > 0
        ][:100],
    }
    evidence_ledger = {
        "description": "Evidence ledger for top shortlisted candidates. Every item links a score driver to a source/snippet.",
        "candidates": [
            {"candidate_id": r["candidate_id"], "rank": r["rank"], "score": r["score"], "evidence_ledger": r["dna"].get("evidence_ledger", [])}
            for r in rows
        ],
    }
    verification_questions = {
        "description": "Interview verification packs. These are not scoring outputs; they help recruiters verify claims before interviews.",
        "candidates": [generate_verification_pack(r) for r in rows],
    }
    calibration_report = {
        "status": "ready_for_manual_review_labels",
        "labels_file_expected": "outputs/manual_review_labels.csv",
        "supported_labels": ["great_fit", "good_fit", "maybe", "weak", "trap"],
        "how_to_use": "After manual review, run: python -m ranker.calibration --labels outputs/manual_review_labels.csv",
        "current_shortlist_quality": analysis.get("shortlist_quality", {}),
    }
    return {
        "trap_report": trap_report,
        "evidence_ledger": evidence_ledger,
        "verification_questions": verification_questions,
        "calibration_report": calibration_report,
        "shortlist_quality_report": analysis.get("shortlist_quality", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SignalRank v3 evidence-based candidate ranker")
    parser.add_argument("--candidates", default="data/sample_candidates.json")
    parser.add_argument("--jd", default="config/jd_dna.json")
    parser.add_argument("--out", default="outputs/submission.csv")
    parser.add_argument("--analysis-out", default="outputs/analysis.json")
    parser.add_argument("--review-out", default="outputs/review_queue.csv")
    parser.add_argument("--trap-out", default="outputs/trap_report.json")
    parser.add_argument("--evidence-out", default="outputs/evidence_ledger.json")
    parser.add_argument("--questions-out", default="outputs/verification_questions.json")
    parser.add_argument("--calibration-out", default="outputs/calibration_report.json")
    parser.add_argument("--shortlist-quality-out", default="outputs/shortlist_quality_report.json")
    parser.add_argument("--regression-report-out", default="outputs/ranker_regression_report.json")
    parser.add_argument("--output-dir", default="", help="Optional directory for all ranker-generated artifacts")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--prefilter-k", type=int, default=5000, help="Number of candidates passed from fast prefilter to deep evidence scoring")
    args = parser.parse_args()
    if args.output_dir:
        output_dir = Path(args.output_dir)
        args.out = output_dir / "submission.csv"
        args.analysis_out = output_dir / "analysis.json"
        args.review_out = output_dir / "review_queue.csv"
        args.trap_out = output_dir / "trap_report.json"
        args.evidence_out = output_dir / "evidence_ledger.json"
        args.questions_out = output_dir / "verification_questions.json"
        args.calibration_out = output_dir / "calibration_report.json"
        args.shortlist_quality_out = output_dir / "shortlist_quality_report.json"
        args.regression_report_out = output_dir / "ranker_regression_report.json"

    rows, analysis = rank_candidates(args.candidates, args.jd, args.top_k, args.prefilter_k)
    reports = build_reports(rows, analysis)
    artifact_start = time.perf_counter()
    write_submission(rows, args.out)
    write_json(analysis, args.analysis_out)
    write_review_queue(rows, args.review_out)
    write_json(reports["trap_report"], args.trap_out)
    write_json(reports["evidence_ledger"], args.evidence_out)
    write_json(reports["verification_questions"], args.questions_out)
    write_json(reports["calibration_report"], args.calibration_out)
    write_json(reports["shortlist_quality_report"], args.shortlist_quality_out)
    artifact_seconds = round(time.perf_counter() - artifact_start, 3)
    analysis["runtime"]["artifact_writing_seconds"] = artifact_seconds
    analysis["runtime_seconds"] = round(analysis.get("runtime_seconds", 0.0) + artifact_seconds, 3)
    write_json(analysis, args.analysis_out)
    jd = load_jd(args.jd)
    regression_report = build_regression_report(rows, analysis, jd, args.candidates, Path(args.regression_report_out).parent)
    write_json(regression_report, args.regression_report_out)
    print(f"SignalRank v3 complete: {analysis['total_candidates_scored']} candidates scored, {len(rows)} exported to {args.out}")
    print(f"Analysis: {args.analysis_out}")
    print(f"Regression report: {args.regression_report_out}")
    print(f"Review queue: {args.review_out}")
    print(f"Evidence ledger: {args.evidence_out}")
    print(f"Verification packs: {args.questions_out}")


if __name__ == "__main__":
    main()
