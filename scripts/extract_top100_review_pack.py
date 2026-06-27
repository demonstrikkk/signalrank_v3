"""Build a recruiter-editable review pack from the ranker shortlist."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


REVIEW_COLUMNS = ["manual_label", "manual_notes", "manual_label_score", "manual_label_reason", "review_scope", "recommended_action"]


def candidate_id(record: dict[str, Any]) -> str:
    return str(record.get("candidate_id") or record.get("id") or record.get("_id") or "")


def flatten(record: dict[str, Any]) -> dict[str, Any]:
    profile, signals = record.get("profile") or {}, record.get("redrob_signals") or {}
    def describe(items: list[Any], keys: tuple[str, ...]) -> str:
        return "\n".join(" | ".join(str(item.get(key, "")) for key in keys) if isinstance(item, dict) else str(item) for item in items)
    skills = [s.get("name", "") if isinstance(s, dict) else str(s) for s in record.get("skills", []) or []]
    return {
        "candidate_id": candidate_id(record), "headline": profile.get("headline", ""), "current_title": profile.get("current_title", ""),
        "current_company": profile.get("current_company", ""), "location": profile.get("location", ""), "country": profile.get("country", ""),
        "years_experience": profile.get("years_of_experience", profile.get("years_experience", "")), "summary": profile.get("summary", ""),
        "skills_text": " | ".join(skills), "career_history_text": describe(record.get("career_history", []) or [], ("title", "company", "description")),
        "projects_text": describe(record.get("projects", []) or [], ("name", "title", "description", "tech_stack")),
        "redrob_signals_json": json.dumps(signals, ensure_ascii=False), "raw_candidate_json": json.dumps(record, ensure_ascii=False),
    }


def read_candidates(path: Path, wanted: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        if path.suffix.lower() == ".json":
            payload = json.load(handle)
            records = payload.get("candidates", []) if isinstance(payload, dict) else payload
            for record in records:
                if isinstance(record, dict) and candidate_id(record) in wanted:
                    found[candidate_id(record)] = record
        else:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if candidate_id(record) in wanted:
                    found[candidate_id(record)] = record
                    if len(found) == len(wanted):
                        break
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="data/candidates.jsonl")
    parser.add_argument("--review", default="outputs/review_queue.csv")
    parser.add_argument("--out-csv", default="outputs/top100_full_review_pack.csv")
    parser.add_argument("--out-jsonl", default="outputs/top100_raw_candidates.jsonl")
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args()
    with Path(args.review).open(encoding="utf-8-sig", newline="") as handle:
        review_rows = list(csv.DictReader(handle))[:args.top_k]
    wanted = {row.get("candidate_id", "") for row in review_rows if row.get("candidate_id")}
    records = read_candidates(Path(args.candidates), wanted)
    merged = [{**row, **(flatten(records[row["candidate_id"]]) if row.get("candidate_id") in records else {}), **{column: "" for column in REVIEW_COLUMNS}} for row in review_rows]
    output, raw_output = Path(args.out_csv), Path(args.out_jsonl)
    output.parent.mkdir(parents=True, exist_ok=True); raw_output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in merged for key in row))
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(merged)
    with raw_output.open("w", encoding="utf-8") as handle:
        for row in review_rows:
            record = records.get(row.get("candidate_id", ""))
            if record:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(merged)} review rows; found {len(records)} raw candidate records.")


if __name__ == "__main__":
    main()
