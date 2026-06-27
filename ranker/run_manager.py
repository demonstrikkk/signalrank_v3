"""Run/workspace management for UI-driven SignalRank workflows."""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
RUNS_DIR = OUTPUTS / "runs"
INDEX_PATH = RUNS_DIR / "index.json"
MAX_UPLOAD_BYTES = int(os.getenv("SIGNALRANK_MAX_UPLOAD_MB", "1000")) * 1024 * 1024   *4
JSONL_SAMPLE_LINES = 50

RUN_STATUSES = {"created", "uploaded", "dna_ready", "running", "completed", "failed"}
ARTIFACTS = {
    "submission.csv",
    "analysis.json",
    "review_queue.csv",
    "evidence_ledger.json",
    "verification_questions.json",
    "trap_report.json",
    "shortlist_quality_report.json",
    "top100_full_review_pack.csv",
    "top100_raw_candidates.jsonl",
    "recruiter_explanations.json",
    "evidence_graph.json",
    "calibration_report.json",
    "calibration_candidates_to_recheck.csv",
    "final_run_report.json",
}


class RunManagerError(ValueError):
    """Clean, user-facing run manager error."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"run_{stamp}_{uuid4().hex[:8]}"


def _ensure_runs() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if not INDEX_PATH.exists():
        INDEX_PATH.write_text(json.dumps({"runs": []}, indent=2), encoding="utf-8")


def _load_index() -> dict[str, Any]:
    _ensure_runs()
    try:
        payload = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        payload = {"runs": []}
    payload.setdefault("runs", [])
    return payload


def _write_index(payload: dict[str, Any]) -> None:
    _ensure_runs()
    INDEX_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def safe_run_id(run_id: str) -> str:
    if not re.fullmatch(r"run_[0-9]{8}_[0-9]{6}_[a-f0-9]{8}", run_id or ""):
        raise RunManagerError("Invalid run id.")
    return run_id


def run_dir(run_id: str) -> Path:
    safe = safe_run_id(run_id)
    base = RUNS_DIR.resolve()
    path = (RUNS_DIR / safe).resolve()
    if base != path and base not in path.parents:
        raise RunManagerError("Run path escapes the run workspace.")
    return path


def metadata_path(run_id: str) -> Path:
    return run_dir(run_id) / "metadata.json"


def default_metadata(run_id: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": utc_now(),
        "status": "created",
        "stage": "created",
        "progress": 0.0,
        "message": "Run workspace created.",
        "candidate_file": "",
        "candidate_count": 0,
        "top_k": 100,
        "prefilter_k": 5000,
        "runtime_seconds": 0,
        "error": "",
        "generated_files": [],
    }


def create_run() -> dict[str, Any]:
    run_id = create_run_id()
    path = run_dir(run_id)
    path.mkdir(parents=True, exist_ok=False)
    meta = default_metadata(run_id)
    save_metadata(run_id, meta)
    index = _load_index()
    index["runs"] = [r for r in index["runs"] if r.get("run_id") != run_id]
    index["runs"].insert(0, {"run_id": run_id, "created_at": meta["created_at"], "status": meta["status"]})
    _write_index(index)
    return meta


def load_metadata(run_id: str) -> dict[str, Any]:
    path = metadata_path(run_id)
    if not path.exists():
        raise FileNotFoundError("Run not found.")
    return json.loads(path.read_text(encoding="utf-8"))


def save_metadata(run_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
    status = metadata.get("status", "created")
    if status not in RUN_STATUSES:
        raise RunManagerError(f"Invalid run status: {status}")
    path = run_dir(run_id)
    path.mkdir(parents=True, exist_ok=True)
    metadata_path(run_id).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    index = _load_index()
    found = False
    for row in index["runs"]:
        if row.get("run_id") == run_id:
            row.update({"created_at": metadata.get("created_at"), "status": status})
            found = True
            break
    if not found:
        index["runs"].insert(0, {"run_id": run_id, "created_at": metadata.get("created_at"), "status": status})
    _write_index(index)
    return metadata


def update_metadata(run_id: str, **updates: Any) -> dict[str, Any]:
    meta = load_metadata(run_id)
    meta.update(updates)
    return save_metadata(run_id, meta)


def list_runs() -> list[dict[str, Any]]:
    index = _load_index()
    runs = []
    for row in index.get("runs", []):
        try:
            runs.append(load_metadata(str(row.get("run_id"))))
        except (FileNotFoundError, RunManagerError, json.JSONDecodeError):
            continue
    return runs


def artifact_path(run_id: str, artifact_name: str) -> Path:
    if artifact_name not in ARTIFACTS:
        raise RunManagerError("Unsupported artifact.")
    path = (run_dir(run_id) / artifact_name).resolve()
    base = run_dir(run_id).resolve()
    if base != path and base not in path.parents:
        raise RunManagerError("Artifact path escapes the run workspace.")
    return path


def generated_artifacts(run_id: str) -> list[str]:
    path = run_dir(run_id)
    return sorted(name for name in ARTIFACTS if (path / name).exists())


def read_json_artifact(run_id: str, artifact_name: str) -> Any:
    path = artifact_path(run_id, artifact_name)
    if not path.exists():
        raise FileNotFoundError(f"{artifact_name} not found for this run.")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_artifact(run_id: str, artifact_name: str, payload: Any) -> Path:
    path = artifact_path(run_id, artifact_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _candidate_id(record: dict[str, Any]) -> str:
    return str(record.get("candidate_id") or record.get("id") or record.get("_id") or "")


def _schema_warnings(sample: list[dict[str, Any]]) -> list[str]:
    if not sample:
        return ["No candidate rows were found."]
    warnings: list[str] = []
    keys = set().union(*(row.keys() for row in sample))
    if "candidate_id" not in keys and "id" not in keys and "_id" not in keys:
        warnings.append("No candidate_id/id/_id field found in sampled rows.")
    if "profile" not in keys:
        warnings.append("No profile object found in sampled rows.")
    if "skills" not in keys:
        warnings.append("No skills array found in sampled rows.")
    if "career_history" not in keys:
        warnings.append("No career_history array found in sampled rows.")
    duplicate_blank_ids = sum(1 for row in sample if not _candidate_id(row))
    if duplicate_blank_ids:
        warnings.append(f"{duplicate_blank_ids} sampled row(s) do not expose a candidate id.")
    return warnings


def validate_jsonl(path: Path, sample_limit: int = JSONL_SAMPLE_LINES) -> dict[str, Any]:
    count = 0
    sample: list[dict[str, Any]] = []
    sample_keys: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RunManagerError(f"Invalid JSONL at line {line_no}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise RunManagerError(f"Invalid JSONL at line {line_no}: expected an object.")
            count += 1
            if len(sample) < sample_limit:
                sample.append(record)
                for key in record.keys():
                    if key not in sample_keys:
                        sample_keys.append(key)
    if count == 0:
        raise RunManagerError("Uploaded JSONL file is empty.")
    return {
        "candidate_count": count,
        "sample_keys": sample_keys,
        "schema_hints": {
            "candidate_id_fields": [field for field in ("candidate_id", "id", "_id") if any(field in row for row in sample)],
            "has_profile": any("profile" in row for row in sample),
            "has_skills": any("skills" in row for row in sample),
            "has_career_history": any("career_history" in row for row in sample),
        },
        "warnings": _schema_warnings(sample),
    }


async def save_upload_file(upload_file: Any, destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    total = 0
    try:
        with tmp.open("wb") as handle:
            while True:
                chunk = await upload_file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise RunManagerError(f"Upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
                handle.write(chunk)
        if total == 0:
            raise RunManagerError("Uploaded file is empty.")
        shutil.move(str(tmp), str(destination))
    finally:
        if tmp.exists():
            tmp.unlink()
        close = getattr(upload_file, "close", None)
        if close:
            maybe = close()
            if hasattr(maybe, "__await__"):
                await maybe
    return total


async def save_candidate_upload(run_id: str, upload_file: Any) -> dict[str, Any]:
    filename = Path(getattr(upload_file, "filename", "") or "").name
    if not filename.lower().endswith(".jsonl"):
        raise RunManagerError("Candidate upload must be a .jsonl file.")
    destination = run_dir(run_id) / "uploaded_candidates.jsonl"
    bytes_written = await save_upload_file(upload_file, destination)
    validation = validate_jsonl(destination)
    meta = update_metadata(
        run_id,
        status="uploaded",
        stage="uploaded",
        progress=0.2,
        message="Candidate universe uploaded and validated.",
        candidate_file="uploaded_candidates.jsonl",
        candidate_count=validation["candidate_count"],
        generated_files=generated_artifacts(run_id),
    )
    return {
        "run_id": run_id,
        "status": meta["status"],
        "candidate_count": validation["candidate_count"],
        "sample_keys": validation["sample_keys"],
        "schema_hints": validation["schema_hints"],
        "warnings": validation["warnings"],
        "file_name": filename,
        "file_size_bytes": bytes_written,
        "next_step": "define_role_dna",
    }


def mark_running(run_id: str, stage: str, progress: float, message: str) -> None:
    meta = load_metadata(run_id)
    started_at = meta.get("started_at") or utc_now()
    update_metadata(
        run_id,
        status="running",
        stage=stage,
        progress=max(0.0, min(1.0, progress)),
        message=message,
        started_at=started_at,
        runtime_seconds=round(time.perf_counter() - float(meta.get("_runtime_start", time.perf_counter())), 3)
        if meta.get("_runtime_start")
        else meta.get("runtime_seconds", 0),
        error="",
    )


def status_payload(run_id: str) -> dict[str, Any]:
    meta = load_metadata(run_id)
    return {
        "run_id": run_id,
        "status": meta.get("status"),
        "stage": meta.get("stage", meta.get("status")),
        "progress": meta.get("progress", 0.0),
        "message": meta.get("message", ""),
        "runtime_seconds": meta.get("runtime_seconds", 0),
        "error": meta.get("error", ""),
        "candidate_count": meta.get("candidate_count", 0),
        "top_k": meta.get("top_k", 100),
        "prefilter_k": meta.get("prefilter_k", 5000),
        "generated_files": meta.get("generated_files", []),
    }
