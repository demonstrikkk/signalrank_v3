# Upload And Run Guide

1. Create a run in the frontend.
2. In Upload, drop or select `candidates.jsonl`.
3. The backend rejects non-JSONL files, empty files, oversized files, and invalid JSONL rows.
4. The upload is stored as `outputs/runs/<run_id>/uploaded_candidates.jsonl`.
5. Continue to Role DNA, compile or upload role configuration, then save the reviewed DNA.
6. In Ranking, choose `top_k` and `prefilter_k`, then launch.
7. Polling shows run status and stage-level progress.
8. Completed artifacts remain inside the run folder.

CLI fallback remains unchanged:

```powershell
python -m ranker.rank --candidates data/candidates.jsonl --out outputs/submission.csv --top-k 100 --prefilter-k 5000
```

Validator fallback:

```powershell
python data/validate_submission.py outputs/submission.csv
```
