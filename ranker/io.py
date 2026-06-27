"""Input/output helpers for JSON/JSONL datasets and challenge artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterator


def stream_candidates(path: str | Path) -> Iterator[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Candidate file not found: {p}")
    if p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
        return
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        yield from data
    elif isinstance(data, dict) and "candidates" in data:
        yield from data["candidates"]
    else:
        raise ValueError("Expected a JSON array, JSONL file, or {'candidates': [...]} object")


def write_submission(rows: list[dict[str, Any]], out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "candidate_id": row["candidate_id"],
                "rank": int(row["rank"]),
                "score": f"{float(row['score']):.6f}",
                "reasoning": row["reasoning"][:480],
            })


def write_json(obj: Any, out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_review_queue(rows: list[dict[str, Any]], out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "candidate_id", "rank", "score", "confidence", "archetype", "verdict",
        "technical_fit", "semantic_recovery", "behavioral_fit", "trap_risk", "trap_risk_category", "claim_evidence_gap",
        "prompt_injection_risk", "verification_strength", "top_positive_driver", "top_risk_driver"
    ]
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
