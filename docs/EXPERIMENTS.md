# Experiments Log

Use this file to document every weight change.

| Date | Change | Why | Result |
|---|---|---|---|
| 2026-06-23 | v3 evidence verification release | Fix over-loose auto-shortlist, low confidence clarity, all-zero trap risk, word-matching limits | Baseline generated on sample data |
| 2026-06-24 | v3.1 evidence/risk calibration | Increase career/project proof priority, add continuous availability thresholds, staged ranking, richer manual calibration | Full run completed: 100K candidates, 5K deep-scored, 100-row output validated |
| 2026-06-24 | Manual review calibration pass | 100 manually labelled candidates loaded from `top100_full_review_pack_labeled.csv`; current analysis enriched by candidate ID | 76 labels overlap current top-100; 1 weak false positive and 6 good-fit false negatives require review; no weights auto-applied |

## Recommended calibration protocol

1. Run `make full-rank`.
2. Inspect top 200 candidates manually.
3. Label candidates in `outputs/manual_review_labels.csv` with `great_fit`, `good_fit`, `maybe`, `weak`, or `trap`.
4. Run `make calibrate`.
5. Adjust `config/jd_dna.json` aliases/weights or trap thresholds.
6. Re-run and compare top-10/top-50 quality.

## v3.1 calibration observations

- Baseline labels: great_fit 6 (0.847), good_fit 31 (0.777), maybe 34 (0.703), weak 25 (0.679), trap 4 (0.676).
- Current overlap is partial (76/100 labels), because re-ranking changes the shortlist. Therefore the enriched report is diagnostic, not a complete post-tuning benchmark.
- Current enriched averages: great_fit 0.924, good_fit 0.761, maybe 0.683, weak 0.691. The weak/maybe inversion is the next calibration issue to resolve with a refreshed review pack.
- The review evidence shows that several good-fit candidates are downranked by availability signals. Keep those as availability-uncertain human review candidates unless manual review identifies an evidence-trust problem.

Commands: `make full-rank-fast`, `make review-pack`, `make calibrate`, and `pytest -q`.

## Final integration pass

- v3 baseline: evidence-first offline scoring with validator-compatible export.
- v3.1: staged prefiltering reduced expensive evidence scoring to the top candidate slice while retaining full-population traversal.
- Calibration/adjudication is diagnostic. The prior 76/100 overlap is partial, so it was not used to tune production scoring weights.
- The final pass adds JD compilation, recruiter explanations, and evidence graphs as non-scoring presentation layers. Fresh manual-label benchmarking remains pending human review.
