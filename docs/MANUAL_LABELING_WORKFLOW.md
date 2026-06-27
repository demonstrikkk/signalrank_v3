# Manual Labeling Workflow

Manual labels calibrate the ordering, not whether a person is generally good in isolation. Review the full career history, skills, evidence ledger, risk drivers, and verification questions before deciding whether SignalRank placed the candidate appropriately.

1. Run `make review-pack` after ranking.
2. Fill the review columns in `outputs/top100_full_review_pack.csv`.
3. Run `python scripts/make_manual_labels.py --input outputs/top100_full_review_pack.csv`.
4. Run `make calibrate` and review `outputs/calibration_candidates_to_recheck.csv`.

`make calibrate` refreshes score/risk fields from `outputs/analysis.json` by candidate ID. If re-ranking changed the shortlist, the report states how many labels still overlap. Create a fresh review pack before treating the result as a full before/after benchmark.

Use these labels:

- `great_fit`: unusually strong, career-backed role evidence and appropriate high placement.
- `good_fit`: credible fit that merits a strong review; may have normal gaps.
- `maybe`: promising but materially uncertain evidence, availability, or fit.
- `weak`: insufficient job-relevant evidence for the placement.
- `trap`: suspicious, materially inflated, contradictory, or manipulative evidence. This requires more than a weak profile.

Weak availability, inactive status, unknown open-to-work state, and long notice normally indicate `maybe` or an availability-uncertain verdict. They are hireability signals, not evidence of fraud. Use `trap` only when the evidence itself looks unreliable.

The calibration command reports recommendations only. It never trains a black-box model or overwrites scoring configuration.
