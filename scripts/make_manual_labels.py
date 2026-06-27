"""Extract a compact, validated manual-label file from a review pack."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
import sys

# `python scripts/make_manual_labels.py` puts scripts/ on sys.path, not the
# repository root. Keep the documented direct invocation portable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ranker.calibration import ALLOWED_LABELS, normalize_label


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/top100_full_review_pack.csv")
    parser.add_argument("--out", default="outputs/manual_review_labels.csv")
    args = parser.parse_args()
    with Path(args.input).open(encoding="utf-8-sig", newline="") as handle:
        source = list(csv.DictReader(handle))
    rows = []
    invalid = []
    for row in source:
        label = normalize_label(row)
        raw = (row.get("manual_label") or row.get("label") or "").strip()
        if raw and label not in ALLOWED_LABELS:
            invalid.append((row.get("candidate_id", ""), raw))
        rows.append({"candidate_id": row.get("candidate_id", ""), "manual_label": label, "notes": row.get("manual_notes") or row.get("notes") or ""})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["candidate_id", "manual_label", "notes"]); writer.writeheader(); writer.writerows(rows)
    print("Label distribution:", dict(Counter(row["manual_label"] or "blank" for row in rows)))
    if invalid:
        raise SystemExit(f"Invalid labels ({len(invalid)}): {invalid[:5]}; allowed: {sorted(ALLOWED_LABELS)}")


if __name__ == "__main__":
    main()
