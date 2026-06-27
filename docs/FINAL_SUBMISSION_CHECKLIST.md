# Final Submission Checklist

- [ ] `python scripts/clean_outputs.py --dry-run`
- [ ] `python scripts/clean_outputs.py --archive`
- [ ] `python scripts/final_run.py --full --prefilter-k 5000 --top-k 100 --run-tests`
- [ ] `python data/validate_submission.py outputs/submission.csv`
- [ ] `pytest -q`
- [ ] `cd app/frontend; npm run build`
- [ ] Confirm `outputs/final_run_report.json` reports success.
- [ ] Confirm required final outputs exist: submission, analysis, review queue, evidence ledger, questions, trap report, shortlist quality, review pack, raw top-100, JD DNA, recruiter explanations, and evidence graph.
- [ ] Archive folder exists under `outputs/archive/`; do not include raw 100K dataset in the package unless required.
- [ ] Do not claim fresh human-label metrics unless a recruiter has completed a fresh review pass.
