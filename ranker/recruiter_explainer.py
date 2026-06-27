"""Grounded recruiter explanations; this module never changes ranker scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _by_id(payload: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    return next((row for row in payload.get("candidates", []) if row.get("candidate_id") == candidate_id), {})


def explain_candidate(row: dict[str, Any], ledger: dict[str, Any], traps: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any]:
    candidate_id = str(row.get("candidate_id", ""))
    dna = row.get("dna", {})
    evidence = _by_id(ledger, candidate_id).get("evidence_ledger", dna.get("evidence_ledger", []))
    verification = _by_id(questions, candidate_id).get("questions", [])
    risks = list(dna.get("risk_drivers", [])) or ([row.get("top_risk_driver")] if row.get("top_risk_driver") else [])
    strongest = [{"cluster": item.get("cluster", "relevant evidence"), "source": item.get("source", "profile"), "snippet": item.get("snippet", ""), "strength": item.get("strength", 0)} for item in evidence[:4]]
    score, rank = float(row.get("score", 0)), row.get("rank", "?")
    action = "Prioritize for structured recruiter review and evidence-based interview verification." if row.get("verdict") == "Auto-shortlist" else "Keep in the recruiter review queue; verify the listed claims before progressing."
    if row.get("verdict", "").startswith("Risk"):
        action = "Route to risk-aware human review; distinguish claim trust concerns from availability or logistics concerns."
    why_not_higher = "No material downside recorded in the available shortlist artifacts." if not risks else f"Rank is moderated by: {'; '.join(str(x) for x in risks[:2])}."
    return {
        "candidate_id": candidate_id,
        "executive_summary": f"Rank #{rank} with a {score:.3f} evidence-based score and verdict '{row.get('verdict', 'review')}'.",
        "why_ranked_here": row.get("reasoning") or f"Ranked from grounded technical evidence, verification strength, and risk-aware review signals.",
        "strongest_evidence": strongest,
        "risk_or_uncertainty": risks,
        "what_to_verify": verification[:5],
        "why_not_higher": why_not_higher,
        "recommended_recruiter_action": action,
        "responsible_ai_note": "Decision support only. This explanation is grounded in stored evidence, does not infer protected attributes, and is not an auto-hire decision.",
    }


def generate_explanations(analysis: dict[str, Any], ledger: dict[str, Any], traps: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any]:
    return {"description": "Recruiter-ready explanations generated deterministically from existing ranking artifacts; scores are unchanged.", "candidates": [explain_candidate(row, ledger, traps, questions) for row in analysis.get("top_candidates", [])]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", default="outputs/analysis.json")
    parser.add_argument("--evidence", default="outputs/evidence_ledger.json")
    parser.add_argument("--traps", default="outputs/trap_report.json")
    parser.add_argument("--questions", default="outputs/verification_questions.json")
    parser.add_argument("--out", default="outputs/recruiter_explanations.json")
    args = parser.parse_args()
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    output = generate_explanations(load(args.analysis), load(args.evidence), load(args.traps), load(args.questions))
    Path(args.out).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Wrote recruiter explanations: {args.out}")


if __name__ == "__main__":
    main()
