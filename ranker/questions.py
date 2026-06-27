"""Interview verification packs for shortlisted candidates."""
from __future__ import annotations

from typing import Any

QUESTION_BANK = {
    "retrieval_ranking": [
        "Walk through the retrieval/ranking system you built: what was retrieved, how was it ranked, and what changed after launch?",
        "Which ranking metric did you optimize: NDCG, MRR, MAP, Precision@K, Recall@K, CTR, or another metric? Why?",
        "How did you balance recall, precision, and latency in the retrieval pipeline?",
        "What failure modes did you see in search/recommendation quality and how did you debug them?",
    ],
    "production_ml": [
        "How was the model or retrieval system deployed, monitored, and rolled back if quality dropped?",
        "What latency/throughput constraints did you handle in production?",
        "How did you monitor drift, data quality, and model/retrieval quality after deployment?",
    ],
    "evaluation_metrics": [
        "Describe your offline evaluation setup and how it connected to online outcomes.",
        "How did you design an A/B test or experiment for relevance/ranking quality?",
    ],
    "python_ai_stack": [
        "Which parts of the system did you personally implement in Python?",
        "What was the hardest engineering tradeoff in your AI/ML stack?",
    ],
    "product_ownership": [
        "What product outcome did your system improve, and how was that measured?",
        "Which decision did you own end-to-end rather than just implement?",
    ],
    "trust_risk": [
        "Which claim on your profile would you be most comfortable whiteboarding deeply?",
        "Can you show concrete evidence, code, metrics, or architecture for the strongest claim in your resume?",
    ],
}


def generate_verification_pack(row: dict[str, Any]) -> dict[str, Any]:
    dna = row.get("dna", {})
    evidence = dna.get("evidence", [])
    scores = dna.get("scores", {})
    clusters = []
    for cluster in ["retrieval_ranking", "production_ml", "evaluation_metrics", "python_ai_stack", "product_ownership"]:
        if scores.get(cluster, 0.0) >= 0.25 or any(e.get("cluster") == cluster for e in evidence):
            clusters.append(cluster)
    questions: list[str] = []
    for cluster in clusters:
        questions.extend(QUESTION_BANK.get(cluster, [])[:2])
    if scores.get("claim_evidence_gap", 0.0) >= 0.22 or scores.get("trap_risk", 0.0) >= 0.18:
        questions.extend(QUESTION_BANK["trust_risk"])
    return {
        "candidate_id": row.get("candidate_id"),
        "rank": row.get("rank"),
        "score": row.get("score"),
        "verdict": row.get("verdict"),
        "verification_focus": clusters + (["trust_risk"] if scores.get("claim_evidence_gap", 0.0) >= 0.22 else []),
        "questions": questions[:8],
    }
