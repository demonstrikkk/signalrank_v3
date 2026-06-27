"""Apply auditable label corrections without overwriting the original review pack."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/top100_full_review_pack_labeled.csv")
    parser.add_argument("--adjudications", default="outputs/recheck_adjudications.csv")
    parser.add_argument("--out", default="outputs/top100_full_review_pack_labeled_adjudicated.csv")
    args = parser.parse_args()
    with Path(args.adjudications).open(encoding="utf-8-sig", newline="") as handle:
        decisions = {row["candidate_id"]: row for row in csv.DictReader(handle)}
    with Path(args.input).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames, rows = reader.fieldnames or [], list(reader)
    for row in rows:
        decision = decisions.get(row.get("candidate_id", ""))
        if decision:
            row["manual_label"] = decision["adjudicated_label"]
            row["manual_label_reason"] = decision["rationale"]
            row["manual_notes"] = f"{row.get('manual_notes', '').strip()} Adjudication: {decision['decision']}."
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows with {len(decisions)} adjudications to {output}")


if __name__ == "__main__":
    main()
