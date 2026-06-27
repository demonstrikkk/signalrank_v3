"""Manual-review calibration helper.

This does not silently train a black-box model. It reads recruiter/manual labels
and suggests transparent calibration actions for a future run.

Supported label file formats:

1. Simple format:
   candidate_id,manual_label,notes

2. Rich review format:
   candidate_id,rank,score,manual_label,manual_notes,
   manual_label_score,manual_label_reason,review_scope,recommended_action

The script is intentionally conservative:
- It does not overwrite production weights.
- It does not auto-train a model.
- It produces an audit/calibration report only.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


LABEL_TO_SCORE = {
    "great_fit": 1.0,
    "good_fit": 0.8,
    "maybe": 0.55,
    "weak": 0.25,
    "trap": 0.0,
}

SCORE_TO_LABEL = {
    "4": "great_fit",
    "3": "good_fit",
    "2": "maybe",
    "1": "weak",
    "0": "trap",
}

ALLOWED_LABELS = set(LABEL_TO_SCORE.keys())


def safe_float(value, default=None):
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


# def normalize_label(row: dict) -> str:
#     """Read labels from multiple possible columns."""

#     # Preferred column
#     for key in ["manual_label", "label", "human_label", "relevance_label"]:
#         label = (row.get(key) or "").strip().lower()
#         if label in ALLOWED_LABELS:
#             return label

#     # Sometimes files use recommended_action as label-like field
#     action = (row.get("recommended_action") or "").strip().lower()
#     if action in ALLOWED_LABELS:
#         return action

#     # Numeric graded relevance fallback
#     score = (row.get("manual_label_score") or "").strip()
#     if score in SCORE_TO_LABEL:
#         return SCORE_TO_LABEL[score]

#     return ""
def normalize_label(row: dict) -> str:
    """Read labels from multiple possible columns."""

    def clean_label(value: str) -> str:
        value = (value or "").strip().lower()
        value = value.replace(" ", "_").replace("-", "_")
        return value

    for key in ["manual_label", "label", "human_label", "relevance_label"]:
        label = clean_label(row.get(key) or "")
        if label in ALLOWED_LABELS:
            return label

    action = clean_label(row.get("recommended_action") or "")
    if action in ALLOWED_LABELS:
        return action

    score = (row.get("manual_label_score") or "").strip()
    if score in SCORE_TO_LABEL:
        return SCORE_TO_LABEL[score]

    return ""


def _canonical_key(key: object) -> str:
    """Accept review exports with spaces, hyphens, BOMs, or mixed case."""
    return re.sub(r"[^a-z0-9]+", "_", str(key or "").replace("\ufeff", "").strip().lower()).strip("_")


# def _canonical_row(row: dict) -> dict:
#     return {_canonical_key(key): (value or "").strip() for key, value in row.items()}

def _cell_to_text(value: object) -> str:
    """Convert CSV cell values safely.

    csv.DictReader may put overflow columns into a list under restkey
    when a row contains more fields than the header. That can happen with
    wide exported review packs or malformed rows. Calibration should not
    crash on that; normal fields are kept, overflow fields are ignored by
    _canonical_row when their key canonicalizes to an empty string.
    """
    if value is None:
        return ""
    if isinstance(value, list):
        return " | ".join(str(item).strip() for item in value if item is not None).strip()
    if isinstance(value, (dict, tuple, set)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _canonical_row(row: dict) -> dict:
    cleaned: dict[str, str] = {}
    for key, value in row.items():
        canonical = _canonical_key(key)
        if not canonical or canonical in {"extra", "extra_fields", "restkey", "none"}:
            # Ignore overflow fields produced by csv.DictReader restkey handling.
            continue
        cleaned[canonical] = _cell_to_text(value)
    return cleaned


def clean_row(row: dict) -> dict:
    label = normalize_label(row)
    label_score = LABEL_TO_SCORE.get(label)

    rank = safe_float(row.get("rank"))
    score = safe_float(row.get("score"))
    confidence = safe_float(row.get("confidence"))
    technical_fit = safe_float(row.get("technical_fit"))
    behavioral_fit = safe_float(row.get("behavioral_fit"))
    trap_risk = safe_float(row.get("trap_risk"))
    claim_evidence_gap = safe_float(row.get("claim_evidence_gap"))
    verification_strength = safe_float(row.get("verification_strength"))

    return {
        "candidate_id": (row.get("candidate_id") or "").strip(),
        "rank": rank,
        "score": score,
        "confidence": confidence,
        "technical_fit": technical_fit,
        "behavioral_fit": behavioral_fit,
        "trap_risk": trap_risk,
        "claim_evidence_gap": claim_evidence_gap,
        "verification_strength": verification_strength,
        "manual_label": label,
        "manual_label_score": label_score,
        "manual_notes": (
            row.get("manual_notes")
            or row.get("manual_label_reason")
            or row.get("notes")
            or ""
        ).strip(),
        "top_risk_driver": (row.get("top_risk_driver") or "").strip(),
        "top_positive_driver": (row.get("top_positive_driver") or "").strip(),
        "archetype": (row.get("archetype") or "").strip(),
    }


def bucket_average(rows: list[dict], key: str) -> dict:
    grouped = defaultdict(list)

    for r in rows:
        label = r["manual_label"]
        value = r.get(key)
        if label and value is not None:
            grouped[label].append(value)

    return {
        label: round(mean(values), 6)
        for label, values in grouped.items()
        if values
    }


def find_false_positive_candidates(rows: list[dict]) -> list[dict]:
    """Candidates ranked/scored high but manually labelled weak/trap."""

    flagged = []

    for r in rows:
        label = r["manual_label"]
        score = r.get("score")

        if label in {"weak", "trap"} and score is not None and score >= 0.70:
            flagged.append({
                "candidate_id": r["candidate_id"],
                "rank": r["rank"],
                "score": r["score"],
                "manual_label": label,
                "trap_risk": r["trap_risk"],
                "claim_evidence_gap": r["claim_evidence_gap"],
                "verification_strength": r["verification_strength"],
                "top_risk_driver": r["top_risk_driver"],
                "manual_notes": r["manual_notes"],
                "why_flagged": "High rank/score but manually labelled weak/trap.",
            })

    return sorted(flagged, key=lambda x: (x["rank"] or 999999))[:25]


def find_false_negative_candidates(rows: list[dict]) -> list[dict]:
    """Candidates ranked lower or scored lower but manually labelled great/good."""

    flagged = []

    for r in rows:
        label = r["manual_label"]
        rank = r.get("rank")
        score = r.get("score")

        if label in {"great_fit", "good_fit"}:
            if (rank is not None and rank > 50) or (score is not None and score < 0.72):
                flagged.append({
                    "candidate_id": r["candidate_id"],
                    "rank": r["rank"],
                    "score": r["score"],
                    "manual_label": label,
                    "technical_fit": r["technical_fit"],
                    "confidence": r["confidence"],
                    "verification_strength": r["verification_strength"],
                    "top_positive_driver": r["top_positive_driver"],
                    "manual_notes": r["manual_notes"],
                    "why_flagged": "Manually strong but rank/score suggests it may be under-ranked.",
                })

    return sorted(flagged, key=lambda x: (x["rank"] or 999999))[:25]


def candidate_recheck_recommendations(rows: list[dict]) -> list[dict]:
    """Return auditable row-level disagreements, not a model-generated label."""
    recommendations: list[dict] = []
    for row in rows:
        label, score = row["manual_label"], row.get("score")
        flags: list[str] = []
        if label in {"weak", "trap"} and score is not None and score >= 0.70:
            flags.append("high_score_but_weak_or_trap_label")
        if label in {"great_fit", "good_fit"} and score is not None and score < 0.72:
            flags.append("low_score_but_great_or_good_label")
        if label == "weak" and (row.get("technical_fit") or 0) >= 0.72:
            flags.append("high_technical_fit_but_weak_label")
        if label == "trap" and (row.get("verification_strength") or 0) >= 0.65:
            flags.append("high_verification_but_trap_label")
        if label == "trap" and (row.get("trap_risk") or 0) < 0.25:
            flags.append("low_trap_risk_but_trap_label")
        if label in {"great_fit", "good_fit"} and (row.get("trap_risk") or 0) >= 0.35:
            flags.append("high_trap_risk_but_good_or_great_label")
        if flags:
            recommendations.append({
                "candidate_id": row["candidate_id"], "rank": row.get("rank"), "score": row.get("score"),
                "manual_label": label, "technical_fit": row.get("technical_fit"),
                "trap_risk": row.get("trap_risk"), "verification_strength": row.get("verification_strength"),
                "top_positive_driver": row.get("top_positive_driver", ""), "top_risk_driver": row.get("top_risk_driver", ""),
                "manual_notes": row.get("manual_notes", ""), "recheck_reasons": "; ".join(flags),
            })
    return sorted(recommendations, key=lambda r: (r.get("rank") is None, r.get("rank") or 999999, r["candidate_id"]))


def _label_separation(rows: list[dict]) -> dict:
    averages = bucket_average(rows, "score")
    ordered = [label for label in ["great_fit", "good_fit", "maybe", "weak", "trap"] if label in averages]
    gaps = {f"{ordered[i]}_minus_{ordered[i + 1]}": round(averages[ordered[i]] - averages[ordered[i + 1]], 6) for i in range(len(ordered) - 1)}
    return {"average_score_by_label": averages, "adjacent_score_gaps": gaps, "target": "Scores should generally decrease from great_fit to trap; weak should remain below maybe."}


def _risk_diagnostics(rows: list[dict]) -> dict:
    trap_avg = bucket_average(rows, "trap_risk")
    gap_avg = bucket_average(rows, "claim_evidence_gap")
    notes = []
    if trap_avg.get("trap", 1.0) < 0.25:
        notes.append("Trap-labelled candidates have low measured trap risk; inspect flags and claim verification coverage.")
    if trap_avg.get("good_fit", 0.0) >= 0.30:
        notes.append("Good-fit candidates carry elevated risk; check whether availability risk is being confused with profile-trust risk.")
    return {"average_trap_risk_by_label": trap_avg, "average_claim_evidence_gap_by_label": gap_avg, "notes": notes}


def build_weight_recommendations(rows: list[dict]) -> list[str]:
    recommendations = []

    false_positives = find_false_positive_candidates(rows)
    false_negatives = find_false_negative_candidates(rows)

    trap_rows = [r for r in rows if r["manual_label"] == "trap"]
    weak_rows = [r for r in rows if r["manual_label"] == "weak"]
    great_rows = [r for r in rows if r["manual_label"] == "great_fit"]

    avg_trap_risk_for_traps = mean(
        [r["trap_risk"] for r in trap_rows if r["trap_risk"] is not None]
    ) if any(r["trap_risk"] is not None for r in trap_rows) else None

    avg_score_for_weak = mean(
        [r["score"] for r in weak_rows if r["score"] is not None]
    ) if any(r["score"] is not None for r in weak_rows) else None

    avg_conf_for_great = mean(
        [r["confidence"] for r in great_rows if r["confidence"] is not None]
    ) if any(r["confidence"] is not None for r in great_rows) else None

    if false_positives:
        recommendations.append(
            "Inspect false positives: candidates labelled weak/trap but still scored high. "
            "Increase penalties for the matching risk drivers, especially claim_evidence_gap, "
            "missing_verification_risk, behavioral_risk, and keyword_stuffing."
        )

    if false_negatives:
        recommendations.append(
            "Inspect false negatives: candidates labelled great_fit/good_fit but ranked too low. "
            "Add missing semantic aliases and evidence phrases to jd_dna.json, especially for "
            "plain-language retrieval, matching, recommendation, and production AI wording."
        )

    if avg_trap_risk_for_traps is not None and avg_trap_risk_for_traps < 0.30:
        recommendations.append(
            "Trap-labelled candidates have low average trap_risk. Strengthen trap detection "
            "or recheck whether some trap labels should be weak/maybe instead."
        )

    if avg_score_for_weak is not None and avg_score_for_weak > 0.70:
        recommendations.append(
            "Weak-labelled candidates still have high average score. Reduce score contribution "
            "from unsupported technical claims or increase risk penalties."
        )

    if avg_conf_for_great is not None and avg_conf_for_great < 0.85:
        recommendations.append(
            "Great-fit candidates have lower confidence than expected. Improve confidence formula "
            "to reward career-backed evidence, source diversity, and verification strength."
        )

    if not recommendations:
        recommendations.append(
            "Label distribution and score ordering look reasonable. Make small, logged changes only."
        )

    recommendations.append(
        "Do not overwrite production weights automatically. Record every change in docs/EXPERIMENTS.md."
    )

    return recommendations


def _current_ranker_rows(analysis_path: str | Path | None) -> dict[str, dict]:
    if not analysis_path:
        return {}
    path = Path(analysis_path)
    if not path.exists():
        raise FileNotFoundError(f"Analysis file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(row.get("candidate_id")): row for row in payload.get("top_candidates", []) if row.get("candidate_id")}


def build_calibration_report(labels_path: str | Path, out_path: str | Path, recheck_out: str | Path | None = None, analysis_path: str | Path | None = None) -> dict:
    labels_path = Path(labels_path)
    out_path = Path(out_path)

    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    with labels_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        raw_rows = []
        for row in reader:
            raw_rows.append(_canonical_row(row))

    current_rows = _current_ranker_rows(analysis_path)
    merged_rows = []
    matched_current = 0
    # Manual fields remain authoritative. Current analysis fields replace stale
    # score/risk fields from an older labelled export when candidate IDs match.
    for row in raw_rows:
        current = current_rows.get(row.get("candidate_id", ""))
        if current:
            matched_current += 1
            row = {**row, **{key: str(current.get(key, "")) for key in [
                "rank", "score", "confidence", "archetype", "verdict", "technical_fit",
                "behavioral_fit", "trap_risk", "claim_evidence_gap", "verification_strength",
                "top_positive_driver", "top_risk_driver",
            ]}}
        merged_rows.append(row)
    rows = [clean_row(r) for r in merged_rows]

    label_counts = dict(Counter(r["manual_label"] for r in rows if r["manual_label"]))
    invalid_rows = [r for r in rows if not r["manual_label"]]

    usable_rows = [r for r in rows if r["manual_label"] in ALLOWED_LABELS]

    report = {
        "rows_read": len(rows),
        "analysis_enrichment": {
            "analysis_path": str(analysis_path) if analysis_path else None,
            "matched_current_shortlist_rows": matched_current,
            "unmatched_labelled_rows": len(rows) - matched_current if analysis_path else 0,
            "note": "Current analysis values replace stale ranker fields for matched candidate IDs; manual labels and notes are preserved.",
        },
        "usable_labelled_rows": len(usable_rows),
        "invalid_rows": len(invalid_rows),
        "unlabelled_or_invalid_rows": len(invalid_rows),
        "label_counts": label_counts,
        "label_to_score": LABEL_TO_SCORE,
        "average_rank_by_label": bucket_average(usable_rows, "rank"),
        "average_score_by_label": bucket_average(usable_rows, "score"),
        "average_confidence_by_label": bucket_average(usable_rows, "confidence"),
        "average_technical_fit_by_label": bucket_average(usable_rows, "technical_fit"),
        "average_behavioral_fit_by_label": bucket_average(usable_rows, "behavioral_fit"),
        "average_trap_risk_by_label": bucket_average(usable_rows, "trap_risk"),
        "average_claim_evidence_gap_by_label": bucket_average(usable_rows, "claim_evidence_gap"),
        "average_verification_strength_by_label": bucket_average(usable_rows, "verification_strength"),
        "possible_false_positives": find_false_positive_candidates(usable_rows),
        "possible_false_negatives": find_false_negative_candidates(usable_rows),
        "label_separation_diagnostics": _label_separation(usable_rows),
        "score_gap_diagnostics": _label_separation(usable_rows).get("adjacent_score_gaps", {}),
        "risk_calibration_diagnostics": _risk_diagnostics(usable_rows),
        "candidate_specific_recommendations": candidate_recheck_recommendations(usable_rows),
        "recommended_tuning_actions": build_weight_recommendations(usable_rows),
        "suggested_config_scoring_changes": [
            "Review jd_dna.json aliases for recurring false negatives before changing weights.",
            "Where weak/trap false positives share availability risk, tune availability verdict confidence before applying broad technical penalties.",
            "Do not auto-apply any recommendation; document accepted changes in docs/EXPERIMENTS.md.",
        ],
        "weight_recommendations": build_weight_recommendations(usable_rows),
        "recommendation": (
            "Use this report to tune config/jd_dna.json and scoring/risk weights manually. "
            "Do not overwrite production weights automatically."
        ),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if recheck_out:
        recheck_path = Path(recheck_out)
        recheck_path.parent.mkdir(parents=True, exist_ok=True)
        rechecks = report["candidate_specific_recommendations"]
        fieldnames = ["candidate_id", "rank", "score", "manual_label", "technical_fit", "trap_risk", "verification_strength", "top_positive_driver", "top_risk_driver", "manual_notes", "recheck_reasons"]
        with recheck_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rechecks)

    return report


# def main() -> None:
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--labels", default="outputs/manual_review_labels.csv")
#     parser.add_argument("--out", default="outputs/calibration_report.json")
#     parser.add_argument("--recheck-out", default="outputs/calibration_candidates_to_recheck.csv")
#     parser.add_argument("--analysis", default=None, help="Optional current outputs/analysis.json to refresh score/risk fields by candidate ID")
#     args = parser.parse_args()

#     report = build_calibration_report(args.labels, args.out, args.recheck_out, args.analysis)
#     print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run manual-review calibration for the current SignalRank v3.1 labelled pack. "
            "Defaults are wired to the new v31 manual labelled file."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--labels",
        default="outputs/manual_review_labels_v31.csv",
        help="Path to the new manual labelled file.",
    )
    parser.add_argument(
        "--out",
        default="outputs/calibration_report_v31.json",
        help="Where to write the calibration report JSON.",
    )
    parser.add_argument(
        "--recheck-out",
        default="outputs/calibration_candidates_to_recheck_v31.csv",
        help="Where to write row-level candidates that need recheck.",
    )
    parser.add_argument(
        "--analysis",
        default="outputs/analysis.json",
        help=(
            "Current ranker analysis file used to refresh rank/score/risk fields "
            "by candidate_id while preserving manual labels."
        ),
    )
    args = parser.parse_args()

    report = build_calibration_report(args.labels, args.out, args.recheck_out, args.analysis)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()


