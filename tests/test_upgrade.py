from __future__ import annotations

import csv
import json
from types import SimpleNamespace

from ranker.calibration import build_calibration_report, normalize_label
from ranker.compare import compare_candidates
from ranker.evidence import collect_evidence, build_evidence_ledger
from ranker.rank import load_jd
from ranker.scoring import final_score
from ranker.verdicts import decide_verdict


def test_calibration_parses_bom_spaced_headers_and_label_variants(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("\ufeffCandidate ID,Manual Label,Score,Technical Fit,Trap Risk\nA,great fit,0.9,0.9,0.02\nB,weak,0.7,0.8,0.3\nC,,0.1,0.1,0.6\n", encoding="utf-8")
    report = build_calibration_report(labels, tmp_path / "report.json", tmp_path / "recheck.csv")
    assert report["usable_labelled_rows"] == 2
    assert report["invalid_rows"] == 1
    assert report["label_counts"] == {"great_fit": 1, "weak": 1}
    assert (tmp_path / "recheck.csv").exists()


def test_label_normalization_and_numeric_fallback():
    assert normalize_label({"manual_label": "great-fit"}) == "great_fit"
    assert normalize_label({"human_label": "great fit"}) == "great_fit"
    assert normalize_label({"manual_label_score": "0"}) == "trap"
    assert normalize_label({"manual_label": "not-a-label"}) == ""


def test_calibration_can_refresh_stale_ranker_fields_from_analysis(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("candidate_id,manual_label,score\nA,good_fit,0.2\n", encoding="utf-8")
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps({"top_candidates": [{"candidate_id": "A", "rank": 7, "score": .8, "confidence": .9, "technical_fit": .8, "behavioral_fit": .7, "trap_risk": .1, "claim_evidence_gap": .1, "verification_strength": .8}]}), encoding="utf-8")
    report = build_calibration_report(labels, tmp_path / "report.json", analysis_path=analysis)
    assert report["analysis_enrichment"]["matched_current_shortlist_rows"] == 1
    assert report["average_score_by_label"]["good_fit"] == .8


def test_scoring_is_monotonic_for_risk_threshold_penalties():
    base = {"retrieval_ranking": .8, "career_evidence": .8, "production_ml": .7, "evaluation_depth": .7, "python_ai_stack": .7, "seniority_fit": .8, "semantic_recovery": .5, "behavioral_hireability": .7, "logistics_fit": .7, "confidence": .8, "technical_fit": .8, "verification_strength": .7, "claim_evidence_gap": .1}
    low = final_score(SimpleNamespace(scores={**base, "trap_risk": .10}, confidence=.8), {})
    medium = final_score(SimpleNamespace(scores={**base, "trap_risk": .25}, confidence=.8), {})
    high = final_score(SimpleNamespace(scores={**base, "trap_risk": .40}, confidence=.8), {})
    assert low > medium > high


def test_verdict_auto_shortlist_is_gated_by_verification_and_risk():
    scores = {"confidence": .9, "trap_risk": .05, "technical_fit": .9, "behavioral_hireability": .8, "claim_evidence_gap": .05, "verification_strength": .8, "prompt_injection_risk": 0}
    assert decide_verdict(.9, scores, [], []) == "Auto-shortlist"
    assert decide_verdict(.9, {**scores, "verification_strength": .2}, [], []) != "Auto-shortlist"
    assert decide_verdict(.9, {**scores, "prompt_injection_risk": .1}, [], []) == "Risk review"


def test_evidence_ledger_marks_skills_as_claim_and_career_as_proof():
    jd = load_jd("config/jd_dna.json")
    candidate = {"candidate_id": "X", "profile": {"summary": "search relevance"}, "skills": [{"name": "FAISS"}], "career_history": [{"title": "ML Engineer", "company": "A", "description": "Built FAISS retrieval and reduced latency 30%"}]}
    ledger = build_evidence_ledger(collect_evidence(candidate, jd), {}, [])
    assert any(item["source"] == "skills" and item["claim_vs_proof"] == "claim" for item in ledger)
    assert any(item["source"].startswith("career_history") and item["claim_vs_proof"] == "proof" for item in ledger)


def test_candidate_comparison_reports_metric_differences():
    rows = [{"candidate_id": "A", "score": .8, "technical_fit": .8, "semantic_recovery": .2, "confidence": .7, "behavioral_fit": .6, "trap_risk": .1, "verification_strength": .8, "claim_evidence_gap": .1, "verdict": "Strong human review", "top_positive_driver": "career proof", "top_risk_driver": "none", "dna": {"evidence_ledger": [{}, {}]}}, {"candidate_id": "B", "score": .7, "technical_fit": .7, "semantic_recovery": .1, "confidence": .6, "behavioral_fit": .5, "trap_risk": .2, "verification_strength": .6, "claim_evidence_gap": .2, "verdict": "Backup review", "top_positive_driver": "skills", "top_risk_driver": "risk", "dna": {"evidence_ledger": [{}]}}]
    result = compare_candidates("A", "B", {"top_candidates": rows})
    assert result["higher_ranked_candidate"] == "A"
    assert result["metric_differences_left_minus_right"]["score"] == .1


def test_submission_writer_keeps_official_schema(tmp_path):
    from ranker.io import write_submission
    output = tmp_path / "submission.csv"
    write_submission([{"candidate_id": "CAND_0000001", "rank": 1, "score": .5, "reasoning": "grounded"}], output)
    assert next(csv.reader(output.open())) == ["candidate_id", "rank", "score", "reasoning"]
