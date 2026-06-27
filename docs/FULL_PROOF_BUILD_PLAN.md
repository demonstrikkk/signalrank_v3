# Full-Proof Build Plan

## v3 implemented in this zip

- Semantic recovery through concept maps.
- Claim verification and claim-evidence gap.
- Continuous trap/risk scoring.
- Prompt-injection detection.
- Confidence recalibration.
- Strict verdict gating.
- Evidence ledger.
- Verification question packs.
- Shortlist quality report.
- Calibration hook.
- Backend API endpoints for all artifacts.
- React dashboard upgrades.

## v4 recommended next

- Manual inspection of top 200 full-dataset candidates.
- Add missing semantic aliases discovered during inspection.
- Tune risk weights from false positives/false negatives.
- Add candidate side-by-side comparison UI.
- Add a responsible-ranking page with screenshots.
- Add final presentation deck/screenshots.

## v5 recommended later

- Manual review labels: `great_fit`, `good_fit`, `maybe`, `weak`, `trap`.
- Transparent calibration script that suggests weight changes.
- Optional pseudo-label ranker as a secondary score, never the primary decision engine.
- Recruiter preference profiles.
- Similar-candidate finder.

## Non-goals

- No fully autonomous hiring.
- No protected-attribute scoring.
- No network calls during official ranking.
- No LLM deciding final rank.
- No self-modifying black-box model.
