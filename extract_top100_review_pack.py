import csv
import json
import argparse
from pathlib import Path


def load_review_queue(path: Path):
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def candidate_id_from_record(record: dict):
    # Supports common possible key names.
    for key in ["candidate_id", "id", "_id"]:
        if key in record and record[key]:
            return str(record[key])
    return None


def flatten_candidate_for_csv(candidate: dict) -> dict:
    """
    Keeps raw JSON separately, but also extracts useful readable fields.
    This is intentionally defensive because candidate schema may vary.
    """

    profile = candidate.get("profile", {}) or {}
    redrob_signals = candidate.get("redrob_signals", {}) or {}
    career_history = candidate.get("career_history", []) or []
    skills = candidate.get("skills", []) or []
    education = candidate.get("education", []) or []
    projects = candidate.get("projects", []) or []

    def skill_to_text(skill):
        if isinstance(skill, str):
            return skill
        if isinstance(skill, dict):
            name = skill.get("name") or skill.get("skill") or ""
            proficiency = skill.get("proficiency") or ""
            duration = skill.get("duration_months") or ""
            return f"{name} {proficiency} {duration}".strip()
        return str(skill)

    def career_to_text(job):
        if not isinstance(job, dict):
            return str(job)

        title = job.get("title") or job.get("role") or ""
        company = job.get("company") or ""
        duration = job.get("duration") or job.get("duration_months") or ""
        description = job.get("description") or job.get("summary") or ""

        return f"{title} @ {company} ({duration}) — {description}".strip()

    def project_to_text(project):
        if not isinstance(project, dict):
            return str(project)

        name = project.get("name") or project.get("title") or ""
        description = project.get("description") or project.get("summary") or ""
        tech = project.get("tech_stack") or project.get("technologies") or ""

        return f"{name} — {description} — {tech}".strip()

    candidate_id = candidate_id_from_record(candidate)

    return {
        "candidate_id": candidate_id,
        "headline": profile.get("headline") or candidate.get("headline") or "",
        "current_title": profile.get("current_title") or candidate.get("current_title") or "",
        "current_company": profile.get("current_company") or candidate.get("current_company") or "",
        "location": profile.get("location") or candidate.get("location") or "",
        "country": profile.get("country") or candidate.get("country") or "",
        "years_experience": profile.get("years_experience") or candidate.get("years_experience") or "",
        "summary": profile.get("summary") or candidate.get("summary") or "",
        "skills_text": " | ".join(skill_to_text(s) for s in skills),
        "career_history_text": "\n".join(career_to_text(j) for j in career_history),
        "projects_text": "\n".join(project_to_text(p) for p in projects),
        "education_text": json.dumps(education, ensure_ascii=False),
        "redrob_signals_json": json.dumps(redrob_signals, ensure_ascii=False),
        "raw_candidate_json": json.dumps(candidate, ensure_ascii=False),
    }


def extract_candidates_jsonl(candidates_path: Path, wanted_ids: set[str]):
    found = {}

    with candidates_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON line {line_num}")
                continue

            cid = candidate_id_from_record(record)
            if cid in wanted_ids:
                found[cid] = flatten_candidate_for_csv(record)

            if len(found) == len(wanted_ids):
                break

    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="data/candidates.jsonl")
    parser.add_argument("--review", default="outputs/review_queue.csv")
    parser.add_argument("--out-csv", default="outputs/top100_full_review_pack.csv")
    parser.add_argument("--out-jsonl", default="outputs/top100_raw_candidates.jsonl")
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args()

    candidates_path = Path(args.candidates)
    review_path = Path(args.review)
    out_csv_path = Path(args.out_csv)
    out_jsonl_path = Path(args.out_jsonl)

    if not candidates_path.exists():
        raise FileNotFoundError(f"Candidates file not found: {candidates_path}")

    if not review_path.exists():
        raise FileNotFoundError(f"Review queue file not found: {review_path}")

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    review_rows = load_review_queue(review_path)
    review_rows = review_rows[: args.top_k]

    wanted_ids = {row["candidate_id"] for row in review_rows if row.get("candidate_id")}

    print(f"Need {len(wanted_ids)} candidates from {candidates_path}")

    full_candidates = extract_candidates_jsonl(candidates_path, wanted_ids)

    missing = wanted_ids - set(full_candidates.keys())
    if missing:
        print(f"WARNING: Missing {len(missing)} candidates:")
        for cid in sorted(missing):
            print(f"  - {cid}")

    merged_rows = []

    for review_row in review_rows:
        cid = review_row.get("candidate_id")
        candidate_data = full_candidates.get(cid, {})

        merged = {
            **review_row,
            **candidate_data,
            "manual_label": "",
            "manual_notes": "",
        }

        merged_rows.append(merged)

    # Write CSV review pack
    fieldnames = []
    for row in merged_rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with out_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)

    # Write raw candidates JSONL
    with out_jsonl_path.open("w", encoding="utf-8") as f:
        for row in review_rows:
            cid = row.get("candidate_id")
            raw_json = full_candidates.get(cid, {}).get("raw_candidate_json")
            if raw_json:
                f.write(raw_json + "\n")

    print(f"Saved merged review CSV: {out_csv_path}")
    print(f"Saved raw candidates JSONL: {out_jsonl_path}")
    print("Now label the manual_label column in the CSV.")


if __name__ == "__main__":
    main()