"""Create a lightweight, dashboard-ready graph from top-shortlist evidence."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _id(value: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", value.lower()).strip("-") or "item"


def build_evidence_graph(analysis: dict[str, Any], ledger: dict[str, Any], questions: dict[str, Any], traps: dict[str, Any]) -> dict[str, Any]:
    ledger_by_id = {str(x.get("candidate_id")): x.get("evidence_ledger", []) for x in ledger.get("candidates", [])}
    question_by_id = {str(x.get("candidate_id")): x.get("questions", []) for x in questions.get("candidates", [])}
    result: dict[str, Any] = {}
    for row in analysis.get("top_candidates", []):
        cid = str(row.get("candidate_id")); nodes = [{"id": f"candidate:{cid}", "type": "candidate", "label": cid, "weight": float(row.get("score", 0))}]; edges = []
        candidate = nodes[0]["id"]
        for index, item in enumerate(ledger_by_id.get(cid, row.get("dna", {}).get("evidence_ledger", []))[:12]):
            cluster = _id(str(item.get("cluster", "evidence"))); capability = f"capability:{cluster}"; evidence = f"evidence:{cid}:{index}"
            if not any(n["id"] == capability for n in nodes): nodes.append({"id": capability, "type": "capability", "label": str(item.get("cluster", "relevant capability")), "weight": float(item.get("strength", 0))})
            nodes.append({"id": evidence, "type": "evidence", "label": str(item.get("source", "profile")), "weight": float(item.get("strength", 0))})
            edges += [{"source": candidate, "target": capability, "relationship": "supports", "weight": float(item.get("strength", 0))}, {"source": capability, "target": evidence, "relationship": "evidenced_by", "weight": float(item.get("strength", 0))}]
        for index, risk in enumerate(row.get("dna", {}).get("risk_drivers", [])[:4]):
            rid = f"risk:{cid}:{index}"; nodes.append({"id": rid, "type": "risk", "label": str(risk), "weight": float(row.get("trap_risk", 0))}); edges.append({"source": candidate, "target": rid, "relationship": "has_risk", "weight": float(row.get("trap_risk", 0))})
        for index, question in enumerate(question_by_id.get(cid, [])[:3]):
            qid = f"verification:{cid}:{index}"; nodes.append({"id": qid, "type": "verification", "label": str(question), "weight": float(row.get("verification_strength", 0))}); edges.append({"source": candidate, "target": qid, "relationship": "verify_with", "weight": float(row.get("verification_strength", 0))})
        verdict = f"verdict:{cid}"; nodes.append({"id": verdict, "type": "verdict", "label": str(row.get("verdict", "review")), "weight": float(row.get("score", 0))}); edges.append({"source": candidate, "target": verdict, "relationship": "receives_verdict", "weight": float(row.get("score", 0))})
        result[cid] = {"nodes": nodes, "edges": edges}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--analysis", default="outputs/analysis.json"); parser.add_argument("--evidence", default="outputs/evidence_ledger.json"); parser.add_argument("--questions", default="outputs/verification_questions.json"); parser.add_argument("--traps", default="outputs/trap_report.json"); parser.add_argument("--out", default="outputs/evidence_graph.json"); args = parser.parse_args()
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    Path(args.out).write_text(json.dumps(build_evidence_graph(load(args.analysis), load(args.evidence), load(args.questions), load(args.traps)), indent=2), encoding="utf-8")
    print(f"Wrote evidence graph: {args.out}")


if __name__ == "__main__": main()
