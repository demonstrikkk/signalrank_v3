# SignalRank v3 Methodology

## Thesis

Most systems rank claims. SignalRank ranks evidence.

A candidate is not strong because they list `FAISS`, `RAG`, `LLM`, or `ranking`. They are strong when those claims are supported by career/project evidence, production context, evaluation metrics, behavioral availability, and internal consistency.

## Scoring layers

1. **JD DNA** — converts the role into capabilities, positive signals, negative signals, and verification topics.
2. **Candidate DNA** — extracts structured profile, skills, career history, behavior, logistics, trust, and archetype.
3. **Evidence Verification** — assigns stronger trust to career/project proof than raw skill claims.
4. **Semantic Recovery** — uses deterministic concept maps to recover strong candidates who do not use exact JD words.
5. **Behavioral Hireability** — measures open-to-work, response rate, notice period, recency, interview completion, offer acceptance, verification, GitHub activity.
6. **Trap Radar** — continuous risk for claim-evidence gaps, keyword stuffing, fake seniority, wrong-domain AI claims, research-only risk, prompt injection, missing verification.
7. **Hybrid Ranking** — combines technical evidence, semantic recovery, production depth, evaluation depth, hireability, logistics, and risk penalties.
8. **Verdict Gates** — Auto-shortlist is intentionally strict. Risky or uncertain candidates go to human review.
9. **Verification Pack** — generates recruiter questions to validate the strongest claims.

## Why no black-box model as the core?

The challenge does not provide true labels. A black-box trained on pseudo-labels alone would mostly learn our assumptions. v3 keeps the core transparent and reproducible. A future model can be added as a calibration layer after human review labels exist.

## Confidence meaning

Confidence is not candidate quality. Confidence means reliability of the assessment.

High score + low confidence = strong-looking but uncertain candidate.
Low score + high confidence = reliably weak/mid candidate.

## Auto-shortlist meaning

Auto-shortlist never means auto-hire. It means the candidate should be reviewed first by a recruiter.
