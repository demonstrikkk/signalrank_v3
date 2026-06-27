# SignalRank Complete Build Plan

## 0. Objective

Build a robust Proof of Concept for the hackathon problem statement:

> Develop a system that does not just filter candidates, but intelligently ranks them for a nuanced job description using profile attributes, career metadata, and behavioral/activity signals.

The final system must generate a valid top-100 `submission.csv` and also provide a recruiter-facing app that explains the ranking decisions.

---

## 1. Product Definition

### Product name

**SignalRank**

### One-line pitch

SignalRank is an explainable AI recruiter ranker that converts a complex JD into a hiring rubric, scores 100K candidates using career evidence, skill relevance, behavioral signals, logistics, and trap-risk detection, then exports a reproducible top-100 shortlist.

### Primary user

Recruiter / hiring team / hackathon evaluator.

### Primary output

```csv
candidate_id,rank,score,reasoning
CAND_0000001,1,0.982,"..."
```

---

## 2. Build Philosophy

### What to copy from ResumeIQ

1. README as architecture documentation.
2. CSS tokens and design system.
3. Separation by failure mode.
4. Validation of all structured outputs.
5. Feature-folder frontend structure.
6. Explicit dependency boundaries.

### What not to copy

1. Do not rely on Gemini/OpenAI during final ranking.
2. Do not make OAuth or auth the center of the project.
3. Do not overbuild microservices.
4. Do not build a resume-roast or job-search tool.

---

## 3. Architecture

```txt
                ┌──────────────────────────────┐
                │ React Recruiter Dashboard     │
                └───────────────┬──────────────┘
                                │
                ┌───────────────▼──────────────┐
                │ FastAPI Demo Backend          │
                └───────────────┬──────────────┘
                                │ reads artifacts from outputs/
┌───────────────────────────────▼───────────────────────────────┐
│ Offline Ranker                                                  │
│ Python, CPU-only, no network, deterministic                     │
└───────────────────────────────┬───────────────────────────────┘
                                │
                ┌───────────────▼──────────────┐
                │ submission.csv + analysis.json│
                └──────────────────────────────┘
```

The ranker is the source of truth. The app is an explanation shell.

---

## 4. Dataset Contract

Expected full dataset file:

```txt
data/candidates.jsonl
```

Bundled support files:

```txt
data/sample_candidates.json
data/candidate_schema.json
data/sample_submission.csv
data/validate_submission.py
```

Candidate objects include:

- `candidate_id`
- `profile`
- `career_history`
- `education`
- `skills`
- `redrob_signals`

Redrob signals include:

- profile completeness
- last active date
- open-to-work flag
- recruiter response rate
- average response time
- skill assessment scores
- GitHub activity
- recruiter saves
- interview completion rate
- offer acceptance rate
- verification signals
- notice period
- relocation willingness

---

## 5. Core Ranker Pipeline

### Stage 1 — Load candidates

Support both JSON array and JSONL:

```bash
python ranker/rank.py --candidates data/candidates.jsonl --out submission.csv
```

### Stage 2 — Normalize candidate text

Build a searchable text blob from:

- headline
- summary
- current title
- current company
- current industry
- career history titles/descriptions
- skill names
- certifications

### Stage 3 — Score technical fit

Technical fit is split into:

| Component | Meaning |
|---|---|
| JD core match | Direct AI/retrieval/ranking skill match |
| Career evidence | Proof from job descriptions/projects |
| Production ML | Deployment, pipelines, inference, monitoring |
| Ranking/evaluation | NDCG, MRR, MAP, A/B testing, relevance metrics |
| Python/backend | Python, FastAPI, APIs, data infra |
| Seniority | Preferred 5–9 years, flexible 4–12 |
| Product/company fit | Product, AI, SaaS, startup, marketplace, HR-tech |

### Stage 4 — Score behavioral hireability

Behavioral score uses Redrob signals:

```txt
profile completeness
+ recent activity
+ response rate
+ open-to-work
+ interview completion
+ offer acceptance
+ recruiter saves
+ GitHub activity
+ verified contact
- long notice period
```

Technical score decides relevance; behavioral score decides hireability.

### Stage 5 — Trap detection

Detect:

- keyword stuffing
- unrelated titles with AI buzzwords
- pure research-only candidates
- consulting-only candidates without product evidence
- impossible expert profiles
- inactive but keyword-rich candidates

### Stage 6 — Final score

```txt
final_score =
  0.28 * jd_core_match
+ 0.18 * career_evidence
+ 0.14 * production_ml_depth
+ 0.12 * ranking_eval_depth
+ 0.08 * seniority_fit
+ 0.07 * product_company_fit
+ 0.07 * behavioral_hireability
+ 0.04 * logistics_fit
+ 0.02 * external_validation
- trap_penalty
```

### Stage 7 — Generate grounded reasoning

No hallucinated claims. Reasoning should mention only actual derived signals.

Example:

```txt
6.8-year ML Engineer with strong retrieval/ranking evidence, Python depth, production ML indicators, and high Redrob availability signals. Minor concern: 60-day notice period.
```

### Stage 8 — Export CSV

Rules:

- exactly top 100 rows when enough candidates exist
- ranks start at 1
- ranks are unique
- scores are numeric
- reasoning is non-empty

---

## 6. Implementation Phases

### Phase 1 — Ranker baseline

Deliver:

- `ranker/rank.py`
- `ranker/io.py`
- `ranker/features.py`
- `ranker/scoring.py`
- `ranker/reasoning.py`
- valid CSV from sample data

### Phase 2 — Strong scoring

Deliver:

- `config/jd_rubric.yaml`
- skill clusters
- seniority scoring
- behavior scoring
- trap detector

### Phase 3 — Calibration

Deliver:

- `outputs/analysis.json`
- `outputs/top_candidates_debug.csv`
- manual inspection workflow
- weight tuning notes

### Phase 4 — Demo backend

Deliver:

- FastAPI routes:
  - `/health`
  - `/ranking/summary`
  - `/ranking/top`
  - `/candidate/{candidate_id}`
  - `/export/submission`

### Phase 5 — Frontend dashboard

Deliver pages:

- landing page
- job understanding
- ranking table
- candidate deep dive
- trap analysis
- methodology
- submission export

### Phase 6 — Final packaging

Deliver:

- Dockerfile
- tests
- README
- methodology docs
- final zip

---

## 7. Frontend Feature Structure

```txt
app/frontend/src/
├── features/
│   ├── job-understanding/
│   ├── ranking-dashboard/
│   ├── candidate-detail/
│   ├── trap-analysis/
│   └── submission-export/
├── shared/
│   ├── components/
│   ├── hooks/
│   └── api/
└── design-system/
```

---

## 8. Backend Structure

```txt
app/backend/
├── main.py
├── services/
│   └── artifact_reader.py
└── routes/
    ├── ranking.py
    ├── candidates.py
    └── export.py
```

The backend should not recompute ranking in request handlers. It reads ranker artifacts from `outputs/`.

---

## 9. Testing Checklist

Required tests:

- CSV has required columns
- ranks are unique
- scores are sorted descending
- candidate IDs match expected format
- reasoning is not empty
- trap detector catches keyword stuffing
- sample ranking runs without network
- full run streams data and does not load unnecessary data twice

---

## 10. Final Hackathon Demo Script

1. Show the JD understanding page.
2. Show the candidate pool summary.
3. Show top-100 ranking dashboard.
4. Open top candidate and explain score breakdown.
5. Show trap analysis page.
6. Show methodology page.
7. Export `submission.csv` and run validator.

---

## 11. Winning Claim

SignalRank does not filter by keywords. It builds a recruiter-grade evidence model from career history, skills, behavioral signals, logistics, and risk indicators, then ranks candidates using an explainable offline scoring engine.
