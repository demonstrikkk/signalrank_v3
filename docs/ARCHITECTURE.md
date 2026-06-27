# Architecture

```txt
Dataset
  -> Candidate stream loader
  -> JD DNA loader
  -> Candidate DNA builder
      -> exact evidence extraction
      -> semantic concept recovery
      -> behavioral scoring
      -> prompt injection detection
      -> claim verification
      -> continuous trap radar
  -> final scorer
  -> strict verdict gate
  -> reasoning generator
  -> output artifacts
  -> FastAPI + React dashboard
```

## Separation by failure mode

- Ranker: deterministic, offline, CPU-only, no network.
- API: reads generated artifacts and serves them.
- Frontend: explains the ranker; it does not rerank candidates.
- Calibration: optional human-reviewed weight improvement.

This keeps the official submission reproducible while still enabling a polished product demo.
