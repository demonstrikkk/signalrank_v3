"""One deterministic command for the final SignalRank artifact regeneration."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def _command(report: dict, args: list[str]) -> None:
    display = " ".join(args); report["commands_run"].append(display)
    subprocess.run(args, cwd=ROOT, check=True)


def _write(report: dict) -> None:
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "final_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the final offline SignalRank pipeline")
    parser.add_argument("--full", action="store_true", help="Use data/candidates.jsonl; required for final submissions")
    parser.add_argument("--prefilter-k", type=int, default=5000); parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--archive-old", action="store_true"); parser.add_argument("--run-tests", action="store_true")
    args = parser.parse_args(); started = time.perf_counter(); started_at = datetime.now(timezone.utc).isoformat()
    report = {"status": "failed", "started_at": started_at, "finished_at": None, "runtime_seconds": 0, "commands_run": [], "generated_files": [], "validation": {"submission_validator": "skipped", "pytest": "skipped", "frontend_build": "skipped"}, "notes": []}
    try:
        if not args.full: raise ValueError("--full is required for the final pipeline to prevent accidental sample submission generation.")
        candidate_file = ROOT / "data" / "candidates.jsonl"
        if not candidate_file.exists(): raise FileNotFoundError(f"Full candidate dataset not found: {candidate_file}")
        if args.archive_old:
            _command(report, [sys.executable, "scripts/clean_outputs.py", "--archive"])
        _command(report, [sys.executable, "-m", "ranker.jd_compiler", "--jd", "config/job_description.txt", "--out", "outputs/jd_dna_compiled.json"])
        _command(report, [sys.executable, "-m", "ranker.rank", "--candidates", "data/candidates.jsonl", "--jd", "config/jd_dna.json", "--out", "outputs/submission.csv", "--top-k", str(args.top_k), "--prefilter-k", str(args.prefilter_k)])
        _command(report, [sys.executable, "data/validate_submission.py", "outputs/submission.csv"]); report["validation"]["submission_validator"] = "passed"
        _command(report, [sys.executable, "scripts/extract_top100_review_pack.py", "--candidates", "data/candidates.jsonl", "--review", "outputs/review_queue.csv", "--top-k", str(args.top_k)])
        _command(report, [sys.executable, "-m", "ranker.recruiter_explainer"])
        _command(report, [sys.executable, "-m", "ranker.evidence_graph"])
        labels = OUTPUTS / "manual_review_labels.csv"
        if labels.exists():
            _command(report, [sys.executable, "-m", "ranker.calibration", "--labels", str(labels), "--out", "outputs/calibration_report.json", "--recheck-out", "outputs/calibration_candidates_to_recheck.csv", "--analysis", "outputs/analysis.json"])
        else:
            # ranker.rank emits a readiness stub for interactive workflows. A final
            # package must not present that stub as a fresh calibration artifact.
            (OUTPUTS / "calibration_report.json").unlink(missing_ok=True)
            (OUTPUTS / "calibration_candidates_to_recheck.csv").unlink(missing_ok=True)
            report["notes"].append("Calibration skipped: no current manual_review_labels.csv. Archived labels remain available for separate human-reviewed calibration.")
        if args.run_tests:
            _command(report, [sys.executable, "-m", "pytest", "-q"]); report["validation"]["pytest"] = "passed"
        report["generated_files"] = [str(path.relative_to(ROOT)).replace("\\", "/") for path in sorted(OUTPUTS.glob("*")) if path.is_file()]
        report["status"] = "success"
    except Exception as exc:
        report["notes"].append(f"Pipeline stopped: {type(exc).__name__}: {exc}")
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat(); report["runtime_seconds"] = round(time.perf_counter() - started, 3); _write(report)
    if report["status"] != "success":
        raise SystemExit("Final run failed; see outputs/final_run_report.json")
    print("Final run complete: outputs/final_run_report.json")


if __name__ == "__main__": main()
