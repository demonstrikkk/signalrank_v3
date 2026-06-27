from __future__ import annotations

import json
from pathlib import Path

from ranker.jd_compiler import compile_jd
from ranker.rank import rank_candidates


ROOT = Path(__file__).resolve().parents[1]


def test_redrob_jd_compiles_to_curated_highscore_mode():
    raw = (ROOT / "config" / "job_description.txt").read_text(encoding="utf-8")
    existing = json.loads((ROOT / "config" / "jd_dna.json").read_text(encoding="utf-8"))

    jd = compile_jd(raw, existing, assistive_ai=False)

    assert jd["role_title"] == "Senior AI Engineer - Founding Team"
    assert jd["scoring_mode"] in {"redrob_legacy_v3_highscore", "redrob_ai_search_ranking_formula", "static_ai_search_formula"}
    for key in ["retrieval_ranking", "production_ml", "evaluation_metrics"]:
        assert key in jd["clusters"]
    dna_text = json.dumps(jd).lower()
    for term in ["retrieval", "ranking", "vector search", "ndcg", "mrr", "production ml", "model serving"]:
        assert term in dna_text
    for junk in ["title-chasers", "researcher what you", "when search", "product means"]:
        assert junk not in dna_text


def test_redrob_ranking_validates_and_exposes_timing_breakdown(tmp_path):
    raw = (ROOT / "config" / "job_description.txt").read_text(encoding="utf-8")
    existing = json.loads((ROOT / "config" / "jd_dna.json").read_text(encoding="utf-8"))
    jd_path = tmp_path / "jd.json"
    jd_path.write_text(json.dumps(compile_jd(raw, existing), indent=2), encoding="utf-8")

    rows, analysis = rank_candidates(ROOT / "data" / "sample_candidates.json", jd_path, top_k=5, prefilter_k=10)

    assert len(rows) == 5
    assert analysis["scoring_diagnostics"]["current_mode"] in {"redrob_legacy_v3_highscore", "redrob_ai_search_ranking_formula", "static_ai_search_formula"}
    assert analysis["runtime"]["full_scan_used"] is False
    assert analysis["runtime"]["prefilter_k_effective"] == 10
    for key in [
        "jsonl_loading_parsing_seconds",
        "prefilter_seconds",
        "evidence_extraction_seconds",
        "final_score_seconds",
        "verification_seconds",
        "trap_analysis_seconds",
    ]:
        assert key in analysis["runtime"]
