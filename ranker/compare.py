"""Candidate comparison for auditable shortlist decisions."""
from __future__ import annotations

from pathlib import Path
import json
from typing import Any


METRICS = (
    "score", "technical_fit", "semantic_recovery", "confidence", "behavioral_fit",
    "trap_risk", "verification_strength", "claim_evidence_gap",
)


def _candidate(rows: list[dict[str, Any]], candidate_id: str) -> dict[str, Any]:
    for row in rows:
        if row.get("candidate_id") == candidate_id:
            return row
    raise KeyError(f"Candidate not present in shortlist: {candidate_id}")


def compare_candidates(left: str, right: str, analysis: dict[str, Any]) -> dict[str, Any]:
    """Compare two candidates without recomputing or changing their scores."""
    left_row, right_row = _candidate(analysis.get("top_candidates", []), left), _candidate(analysis.get("top_candidates", []), right)
    differences = {metric: round(float(left_row.get(metric, 0) or 0) - float(right_row.get(metric, 0) or 0), 6) for metric in METRICS}
    evidence = {
        "left_count": len(left_row.get("dna", {}).get("evidence_ledger", [])),
        "right_count": len(right_row.get("dna", {}).get("evidence_ledger", [])),
        "difference": len(left_row.get("dna", {}).get("evidence_ledger", [])) - len(right_row.get("dna", {}).get("evidence_ledger", [])),
    }
    higher = left if float(left_row.get("score", 0)) >= float(right_row.get("score", 0)) else right
    winner = left_row if higher == left else right_row
    drivers = [winner.get("top_positive_driver", "relevant evidence"), winner.get("top_risk_driver", "no major risk flagged")]
    explanation = (
        f"{higher} ranks higher because its final score is {winner.get('score', 0):.3f}; "
        f"the decision reflects technical evidence, verification/confidence, and risk rather than a single keyword. "
        f"Primary signals: {drivers[0]}; risk context: {drivers[1]}."
    )
    return {"left": left_row, "right": right_row, "score_difference_left_minus_right": differences["score"], "metric_differences_left_minus_right": differences, "evidence_difference": evidence, "verdict_difference": {"left": left_row.get("verdict"), "right": right_row.get("verdict")}, "higher_ranked_candidate": higher, "explanation": explanation}


def compare_from_file(left: str, right: str, analysis_path: str | Path = "outputs/analysis.json") -> dict[str, Any]:
    with Path(analysis_path).open(encoding="utf-8") as f:
        return compare_candidates(left, right, json.load(f))
