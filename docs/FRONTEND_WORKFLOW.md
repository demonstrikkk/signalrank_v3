# SignalRank Frontend Workflow

SignalRank now supports a run-isolated recruiter workflow:

```text
Upload Data -> Define Role DNA -> Review Role DNA -> Run Ranking -> Explore Shortlist -> Verify Evidence -> Compare Candidates -> Export Artifacts
```

Start the backend:

```powershell
make backend
```

Start the frontend:

```powershell
make frontend
```

Open the Vite URL, create a run, and upload `candidates.jsonl`. UI-created runs are stored under:

```text
outputs/runs/<run_id>/
```

Each run has its own upload, compiled JD DNA, `submission.csv`, analysis, evidence ledger, recruiter explanations, evidence graph, review pack, and final run report. The existing global `outputs/` CLI behavior remains available.

The console is decision support. Scores remain deterministic and evidence-based; optional summaries and Role DNA drafting do not silently decide hiring outcomes.
