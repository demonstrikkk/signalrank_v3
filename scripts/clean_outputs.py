"""Archive generated SignalRank artifacts without destroying labels or source data."""
from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
GENERATED_EXACT = {
    "submission.csv", "analysis.json", "review_queue.csv", "evidence_ledger.json", "verification_questions.json",
    "trap_report.json", "shortlist_quality_report.json", "calibration_report.json", "calibration_candidates_to_recheck.csv",
    "recruiter_explanations.json", "evidence_graph.json", "jd_dna_compiled.json", "top100_raw_candidates.jsonl",
    "final_run_report.json", "top100_full_review_pack.csv",
}
LABEL_MARKERS = ("manual_review_labels", "labeled", "adjudicated", "recheck")


def archive_outputs(outputs: Path = OUTPUTS, dry_run: bool = True, timestamp: str | None = None) -> tuple[Path, list[Path]]:
    """Move only generated outputs to a timestamped archive. Defaults to no mutation."""
    archive = outputs / "archive" / (timestamp or datetime.now().strftime("%Y%m%d_%H%M%S"))
    candidates = []
    for path in outputs.iterdir() if outputs.exists() else []:
        if not path.is_file():
            continue
        name = path.name.lower()
        if path.name in GENERATED_EXACT or any(marker in name for marker in LABEL_MARKERS):
            candidates.append(path)
    if not dry_run:
        archive.mkdir(parents=True, exist_ok=False)
        for path in candidates:
            shutil.move(str(path), str(archive / path.name))
    return archive, sorted(candidates)


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely archive generated outputs before a final rerun")
    mode = parser.add_mutually_exclusive_group(); mode.add_argument("--archive", action="store_true", help="Move eligible outputs into outputs/archive/<timestamp>"); mode.add_argument("--dry-run", action="store_true", help="List eligible outputs without changing files")
    args = parser.parse_args()
    archive, files = archive_outputs(dry_run=not args.archive)
    print(("Would archive" if not args.archive else "Archived") + f" {len(files)} file(s) to {archive}")
    for path in files: print(path.name)


if __name__ == "__main__": main()
