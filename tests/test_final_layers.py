from __future__ import annotations

import json
import sys

from ranker.evidence_graph import build_evidence_graph
from ranker.jd_compiler import compile_jd
from ranker.recruiter_explainer import generate_explanations
from scripts.clean_outputs import archive_outputs


def _artifacts():
    row = {
        "candidate_id": "C1", "rank": 1, "score": 0.9, "verdict": "Auto-shortlist", "reasoning": "Career proof supports retrieval.",
        "trap_risk": 0.1, "verification_strength": 0.8, "top_risk_driver": "Availability needs confirmation",
        "dna": {"risk_drivers": ["Availability needs confirmation"], "evidence_ledger": [{"cluster": "retrieval_ranking", "source": "career_history[0]", "snippet": "Built search", "strength": 0.9}]},
    }
    analysis = {"top_candidates": [row]}
    ledger = {"candidates": [{"candidate_id": "C1", "evidence_ledger": row["dna"]["evidence_ledger"]}]}
    questions = {"candidates": [{"candidate_id": "C1", "questions": ["Describe the evaluation metric."]}]}
    return analysis, ledger, questions, {"top_trap_risk_candidates": []}


def test_jd_compiler_extracts_role_capabilities():
    dna = compile_jd("Senior AI Engineer: build semantic search, BM25 reranking, NDCG evaluation and low-latency model serving.")
    assert dna["role_title"] == "Senior AI Engineer"
    assert "retrieval and ranking" in dna["must_have_capabilities"]
    assert "ranking evaluation" in dna["must_have_capabilities"]
    assert dna["semantic_aliases"]


def test_recruiter_explanations_are_grounded_and_score_preserving():
    analysis, ledger, questions, traps = _artifacts()
    result = generate_explanations(analysis, ledger, traps, questions)
    explanation = result["candidates"][0]
    assert explanation["candidate_id"] == "C1"
    assert explanation["strongest_evidence"][0]["snippet"] == "Built search"
    assert "auto-hire" in explanation["responsible_ai_note"].lower()
    assert analysis["top_candidates"][0]["score"] == 0.9


def test_evidence_graph_connects_candidate_to_capability_and_verdict():
    analysis, ledger, questions, traps = _artifacts()
    graph = build_evidence_graph(analysis, ledger, questions, traps)["C1"]
    assert any(node["type"] == "candidate" for node in graph["nodes"])
    assert any(node["type"] == "verdict" for node in graph["nodes"])
    assert any(edge["relationship"] == "supports" for edge in graph["edges"])


def test_output_cleanup_dry_run_does_not_mutate(tmp_path):
    (tmp_path / "submission.csv").write_text("x", encoding="utf-8")
    (tmp_path / "manual_review_labels_adjudicated.csv").write_text("x", encoding="utf-8")
    archive, files = archive_outputs(tmp_path, dry_run=True, timestamp="20260101_000000")
    assert {path.name for path in files} == {"submission.csv", "manual_review_labels_adjudicated.csv"}
    assert (tmp_path / "submission.csv").exists()
    assert not archive.exists()


def test_final_runner_writes_failure_report_when_full_flag_missing(tmp_path, monkeypatch):
    import scripts.final_run as final_run
    monkeypatch.setattr(final_run, "OUTPUTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["final_run.py"])
    try:
        final_run.main()
    except SystemExit:
        pass
    report = json.loads((tmp_path / "final_run_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert "--full" in report["notes"][0]
