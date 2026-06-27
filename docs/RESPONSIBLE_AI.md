# Responsible AI and Governance

SignalRank is recruiter decision support, not an automated hiring system. A verdict such as `Auto-shortlist` means prompt human review, never an offer or automatic rejection.

The ranker uses job-relevant evidence: career and project history, implementation detail, measurable impact, verification strength, and job-relevant logistics. It must not use protected attributes such as gender, religion, caste, race, disability, marital status, or political identity.

Resumes are untrusted input. Prompt-injection text is treated as data, flagged for review, and never executed as an instruction. Claim-evidence gaps, contradictions, and weak verification lower confidence and can trigger risk review. Availability concerns are reported as hireability risks and are not presented as fraud.

Every top candidate has an evidence ledger, risk components, verification questions, and a deterministic reasoning record. Human reviewers remain responsible for validating claims, considering context not in the dataset, and making all hiring decisions.

Limitations: deterministic text evidence can miss non-standard phrasing and cannot establish truth. Manual calibration may expose systematic blind spots but does not itself prove fairness or quality. Reviewers should recheck disagreements and document material scoring changes in `docs/EXPERIMENTS.md`.
