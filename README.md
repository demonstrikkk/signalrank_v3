# SignalRank — Evidence-Driven Candidate Ranking System

**Project:**  Intelligent Candidate Discovery & Ranking Challenge
> **Most recruiting systems rank claims. SignalRank ranks evidence.**

SignalRank is an offline, deterministic candidate-ranking system for the Redrob Senior AI Engineer challenge. It converts a nuanced job description into **JD DNA**, converts every candidate into **Candidate DNA**, separates resume claims from evidence, recovers strong plain-language candidates, detects inflated/fake/adversarial profiles, and exports a validator-ready top-100 shortlist.
SignalRank is a CPU-only, reproducible candidate ranking system built for the Redrob hackathon. It ranks the top 100 candidates from a large `candidates.jsonl` pool for a given job description, producing a validator-compatible `submission.csv` with:

```csv
candidate_id,rank,score,reasoning
```

The core philosophy is simple:

> **SignalRank ranks evidence, not claims.**

Instead of blindly matching keywords, SignalRank converts the job description into a structured **Role DNA**, extracts candidate evidence, evaluates technical fit, behavioral hireability, verification strength, and risk signals, then produces an explainable top-100 shortlist.

---

## 1. Problem Statement

Traditional candidate matching systems often fail because they over-rely on keyword overlap. A candidate can list many AI-related skills without having shipped a real production system, while a stronger candidate may describe the same experience using different language.

The Redrob challenge requires a ranking system that can:

* understand the job description deeply
* rank candidates beyond keyword matching
* use behavioral signals such as activity, response rate, notice period, and recruiter interest
* avoid hallucinated reasoning
* detect suspicious or low-quality profiles
* run on CPU within the competition constraints
* produce exactly 100 ranked candidates in the required CSV format

SignalRank is designed to satisfy these requirements with a deterministic, inspectable, and reproducible pipeline.

---

## 2. High-Level Solution

SignalRank performs the following workflow:

```text
Job Description
   ↓
Role DNA Compiler
   ↓
Candidate Evidence Extraction
   ↓
Technical + Semantic + Behavioral Scoring
   ↓
Risk / Trap Detection
   ↓
Verification & Reasoning Generation
   ↓
Top-100 Ranked Submission CSV
```

The system outputs:

* `outputs/submission.csv`
* `outputs/analysis.json`
* `outputs/review_queue.csv`
* `outputs/evidence_ledger.json`
* `outputs/verification_questions.json`
* `outputs/trap_report.json`
* `outputs/shortlist_quality_report.json`
* optional calibration and UI artifacts

---

## 3. Key Differentiators

SignalRank differs from basic ATS or resume keyword filters in five ways:

### 3.1 Role DNA Instead of Raw Keyword Matching

The job description is compiled into structured hiring intelligence:

* must-have capabilities
* nice-to-have capabilities
* semantic aliases
* role dimensions
* verification focus areas
* risk patterns
* scoring formula

For the Redrob Senior AI Engineer role, the Role DNA focuses on:

* search / retrieval / ranking ownership
* vector or hybrid search infrastructure
* ranking evaluation metrics
* production ML deployment
* Python engineering
* startup/product ownership
* behavioral availability

### 3.2 Career Evidence Over Skill Lists

SignalRank gives higher confidence to evidence found in:

1. career history
2. projects
3. profile summaries
4. skills

A candidate who only lists `RAG`, `Pinecone`, or `LangChain` in a skills section receives much less credit than a candidate who actually built a production search, ranking, recommendation, or retrieval system.

### 3.3 Behavioral Hireability Signals

SignalRank uses Redrob behavioral signals as ranking modifiers, including:

* profile completeness
* last active date
* open-to-work flag
* recruiter response rate
* average response time
* notice period
* preferred work mode
* willingness to relocate
* GitHub activity
* recruiter search appearances
* saved-by-recruiter count
* interview completion rate
* offer acceptance rate
* verified email / phone / LinkedIn

These signals help distinguish a perfect-on-paper but unreachable candidate from a strong candidate who is actually available.

### 3.4 Risk and Trap Detection

SignalRank identifies suspicious or low-quality profiles, including:

* keyword stuffing
* unsupported AI claims
* prompt injection patterns
* domain mismatch
* pure research without production deployment
* LangChain/OpenAI-wrapper-only profiles
* impossible or inconsistent career evidence
* honeypot-like anomalies

Availability risk is treated separately from fraud/trust risk. A long notice period may reduce hireability, but it does not automatically imply a fake or suspicious profile.

### 3.5 Explainable Submission Reasoning

Every ranked row includes a concise reasoning string that connects the candidate to the JD using available evidence. Reasoning is generated from extracted candidate facts and scoring signals, not hallucinated claims.

---

## 4. Repository Structure

```text
signalrank_v3/
│
├── app/
│   ├── backend/
│   │   └── main.py                 # FastAPI backend
│   └── frontend/
│       ├── src/
│       │   ├── main.jsx            # React frontend
│       │   └── styles.css          # UI styling
│       └── package.json
│
├── config/
│   ├── jd_dna.json                 # Base / reviewed JD DNA
│   └── job_description.txt         # Optional raw JD input
│
├── data/
│   ├── candidates.jsonl            # Candidate dataset
│   └── validate_submission.py      # Official-style validator
│
├── outputs/
│   ├── submission.csv              # Final ranked submission
│   ├── analysis.json
│   ├── review_queue.csv
│   ├── evidence_ledger.json
│   ├── verification_questions.json
│   └── trap_report.json
│
├── ranker/
│   ├── rank.py                     # Main ranking entrypoint
│   ├── jd_compiler.py              # JD → Role DNA compiler
│   ├── evidence.py                 # Evidence extraction
│   ├── scoring.py                  # Score calculation
│   ├── semantic.py                 # Semantic alias recovery
│   ├── traps.py                    # Suspicious profile detection
│   ├── verification.py             # Verification questions/signals
│   ├── reasoning.py                # Submission reasoning generation
│   ├── run_manager.py              # Run/artifact management
│   └── calibration.py              # Manual label calibration diagnostics
│
├── tests/
│   └── ...                         # Regression and validation tests
│
├── requirements.txt
└── README.md
```

---

## 5. Setup Instructions

### 5.1 Create and activate virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

For macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 5.2 Install dependencies

```powershell
pip install -r requirements.txt
```

If the frontend is being used:

```powershell
cd app/frontend
npm install
cd ../..
```

---

## 6. Reproduce the Final Submission

The main ranking command is:

```powershell
python -m ranker.rank --candidates data/candidates.jsonl --out outputs/submission.csv --top-k 100 --prefilter-k 5000
```

Validate the generated CSV:

```powershell
python data\validate_submission.py outputs\submission.csv
```

Expected validator result:

```text
Submission is valid.
```

---

## 7. Runtime and Compute Environment

The ranking step is CPU-only and does not require GPU access.

On the development machine used by the team, the full 100K candidate ranking run completes in approximately:

```text
~232 seconds
```

This is below the 5-minute wall-clock limit specified by the challenge.

Approximate environment:

```text
Windows laptop
Python 3.x
CPU-only execution
No hosted LLM calls during ranking
No GPU dependency
```

SignalRank intentionally avoids per-candidate LLM calls during ranking because that would not scale to a 100K–200K candidate pool within the compute budget.

---

## 8. Important Competition Constraints

SignalRank is designed around the following constraints:

| Constraint                         | SignalRank Behavior                 |
| ---------------------------------- | ----------------------------------- |
| CPU-only ranking                   | Yes                                 |
| No GPU during ranking              | Yes                                 |
| No hosted LLM calls during ranking | Yes                                 |
| Runtime under 5 minutes            | Approximately 232s on local laptop  |
| Exactly 100 output rows            | Yes                                 |
| Required columns                   | `candidate_id,rank,score,reasoning` |
| Monotonic scores                   | Yes                                 |
| Unique candidate IDs               | Yes                                 |
| Unique ranks 1–100                 | Yes                                 |
| Deterministic ranking              | Yes                                 |

Optional AI assistance may be used for drafting Role DNA, but final ranking is deterministic and does not depend on external APIs.

---

## 9. Ranking Methodology

SignalRank combines several evidence layers into a final score.

### 9.1 Role Dimension Fit

Measures how well a candidate matches the structured Role DNA.

For the Redrob Senior AI Engineer role, high-value dimensions include:

* retrieval and ranking systems
* vector search and hybrid retrieval
* ranking evaluation metrics such as NDCG, MRR, MAP, Recall@K
* production ML deployment
* Python engineering
* startup / product ownership

### 9.2 Career Proof Fit

Gives stronger credit when evidence appears in work history or projects rather than only in skills.

Example:

* Strong evidence: “Built search ranking pipeline used by recruiters”
* Weak evidence: “Skills: AI, RAG, Pinecone, LangChain”

### 9.3 Semantic Recovery

Recovers strong candidates who use adjacent wording, such as:

* recommendation system
* matching engine
* relevance scoring
* personalization
* search relevance
* ranking pipeline

This helps avoid missing strong candidates who do not use the exact JD keywords.

### 9.4 Behavioral Hireability

Uses Redrob behavioral signals such as:

* recruiter response rate
* average response time
* recent activity
* open-to-work flag
* notice period
* interview completion rate
* offer acceptance rate
* recruiter saves/search appearances

These signals adjust recruiter priority without replacing technical relevance.

### 9.5 Logistics Fit

Includes job-relevant practical signals such as:

* location preference
* willingness to relocate
* work mode compatibility
* notice period

### 9.6 Confidence

Rewards candidates with consistent evidence across multiple sources and penalizes profiles where claims are unsupported.

### 9.7 Risk Penalty

Reduces score for:

* suspicious profiles
* prompt injection
* unsupported claims
* keyword stuffing
* wrong-domain profiles
* honeypot-like inconsistencies

---

## 10. Behavioral Signal Usage

The dataset includes 23 Redrob behavioral signals. SignalRank uses the most hiring-relevant signals directly and keeps others as supporting confidence indicators.

Important behavioral signals used include:

```text
profile_completeness_score
last_active_date
open_to_work_flag
recruiter_response_rate
avg_response_time_hours
skill_assessment_scores
notice_period_days
preferred_work_mode
willing_to_relocate
github_activity_score
search_appearance_30d
saved_by_recruiters_30d
interview_completion_rate
offer_acceptance_rate
verified_email
verified_phone
linkedin_connected
```

These are used as modifiers on top of profile evidence, not as replacements for role fit.

---

## 11. Explainability

SignalRank produces reasoning for each candidate in the final CSV.

Good reasoning should:

* mention specific candidate evidence
* connect directly to the JD
* acknowledge risks or gaps when present
* avoid unsupported claims
* vary across candidates
* match the candidate’s rank

Additional explainability artifacts include:

```text
outputs/analysis.json
outputs/review_queue.csv
outputs/evidence_ledger.json
outputs/verification_questions.json
outputs/trap_report.json
```

These help reviewers understand why a candidate was ranked highly or down-ranked.

---

## 12. Hallucination Prevention

SignalRank avoids hallucinations by design:

* final ranking is deterministic
* reasoning is generated from extracted evidence
* no hosted LLM is called during ranking
* optional AI drafting does not score candidates
* unsupported claims are penalized
* evidence ledger records why a candidate received credit

The system does not invent skills, employers, years of experience, or achievements that are absent from the candidate profile.

---

## 13. Handling Low-Quality or Suspicious Profiles

SignalRank checks for:

* impossible career timelines
* excessive unsupported skill claims
* suspicious prompt-injection text
* AI keyword stuffing
* pure research without production evidence
* demo-only LLM profiles
* wrong-domain AI experience
* weak verification signals
* low profile completeness

Suspicious candidates are not automatically removed unless the evidence is severe, but their score and confidence are reduced.

---

## 14. Frontend / Demo Application

SignalRank includes a recruiter-facing application.

The UI supports:

* creating a ranking run
* uploading candidates
* compiling Role DNA
* reviewing Role DNA
* running ranking
* viewing ranked shortlist
* opening Candidate Desk
* inspecting evidence graph
* generating optional candidate summary
* comparing candidates
* uploading manual labels for calibration
* downloading artifacts

Run backend:

```powershell
make backend
```

Or manually:

```powershell
uvicorn app.backend.main:app --reload --port 8000
```

Run frontend:

```powershell
cd app/frontend
npm run dev
```

Build frontend:

```powershell
cd app/frontend
npm run build
cd ../..
```

---

## 15. Tests

Run the test suite:

```powershell
python -m pytest -q
```

Run submission validator:

```powershell
python data\validate_submission.py outputs\submission.csv
```

Recommended final pre-submission check:

```powershell
python -m pytest -q
python -m ranker.rank --candidates data/candidates.jsonl --out outputs/submission.csv --top-k 100 --prefilter-k 5000
python data\validate_submission.py outputs\submission.csv
```

---

## 16. Output Format

The final output must be:

```text
outputs/submission.csv
```

Required columns:

```csv
candidate_id,rank,score,reasoning
```

Rules satisfied:

* exactly 100 rows
* rank starts at 1 and ends at 100
* no duplicate candidate IDs
* no duplicate ranks
* scores are non-increasing by rank
* candidate IDs are valid
* UTF-8 CSV format

---

## 17. Example Command for Organizers

A single command to reproduce the submission CSV:

```powershell
python -m ranker.rank --candidates data/candidates.jsonl --out outputs/submission.csv --top-k 100 --prefilter-k 5000
```

Then validate:

```powershell
python data\validate_submission.py outputs\submission.csv
```

---

## 18. Optional Role DNA Compilation

If the raw job description is provided separately, compile Role DNA first:

```powershell
python -m ranker.jd_compiler --jd config/job_description.txt --existing config/jd_dna.json --out outputs/jd_dna_compiled.json
```

Then run ranking with the compiled JD DNA:

```powershell
python -m ranker.rank --candidates data/candidates.jsonl --jd outputs/jd_dna_compiled.json --out outputs/submission.csv --top-k 100 --prefilter-k 5000
```

---

## 19. AI Tool Usage Declaration

AI tools were used during project development for assistance with:

* brainstorming system architecture
* drafting UI and documentation ideas
* reviewing code structure
* debugging prompts and implementation plans

The final ranking step itself:

* does not call hosted LLM APIs
* does not require network access
* does not require GPU
* is reproducible through the repository code

---

## 20. Methodology Summary

SignalRank is an evidence-first candidate ranking engine. It converts the job description into Role DNA, extracts profile and behavioral evidence from candidates, scores technical fit and hireability, applies risk checks for unsupported claims and suspicious profiles, and outputs a top-100 ranking with concise reasoning. The system prioritizes production evidence over keyword stuffing, uses Redrob behavioral signals as ranking modifiers, and remains CPU-only and reproducible within the challenge’s compute constraints.

---

## 21. Known Limitations

* Runtime is close enough to the 5-minute limit that slower machines may need optimization.
* Behavioral signals are used as modifiers, not as a fully separate learned model.
* Scoring is deterministic and heuristic-based rather than trained on hidden labels.
* Optional AI assistance is limited to Role DNA drafting and is not required for the final ranking step.
* Full calibration depends on available manual labels.

---

## 22. Why This Approach Is Defensible

SignalRank is designed for real-world hiring constraints:

* scalable to large candidate pools
* explainable to recruiters
* reproducible by organizers
* robust against keyword stuffing
* aware of behavioral availability
* compatible with manual review
* deterministic under CPU-only constraints

The system does not try to be a black-box AI judge. It is a recruiter decision-support engine that surfaces the strongest evidence-backed candidates first.

---

## 23. Final Submission Checklist

Before submitting, run:

```powershell
python -m pytest -q
python -m ranker.rank --candidates data/candidates.jsonl --out outputs/submission.csv --top-k 100 --prefilter-k 5000
python data\validate_submission.py outputs\submission.csv
```

Confirm:

```text
[ ] outputs/submission.csv exists
[ ] exactly 100 rows
[ ] columns are candidate_id,rank,score,reasoning
[ ] ranks are 1 through 100
[ ] no duplicate candidate IDs
[ ] scores are non-increasing
[ ] validator passes
[ ] runtime is under 5 minutes
[ ] no network calls are required during ranking
[ ] GitHub repo contains full reproducible code
[ ] sandbox/demo link is working
```

---
## Architecture and innovation

The pipeline is intentionally lightweight: streaming prefilter → deterministic Candidate DNA/evidence extraction → risk-aware scoring → top-100 artifacts → FastAPI dashboard. The data innovation is evidence provenance: a skill list is a claim, while a career or project snippet is proof with a source and strength. The AI innovation is offline, explainable role interpretation and semantic recovery, supplemented by verification prompts and a prompt-injection defense rather than opaque LLM scoring.

## Limitations

SignalRank does not replace recruiter judgment or verify identity. It can flag inconsistency and weak evidence but does not call a profile fraudulent based on weak response or long notice periods. Calibration reports are diagnostic and require valid human labels; archived labels are preserved for audit but are not treated as fresh review data. The final ranker has no network or remote-LLM dependency.


