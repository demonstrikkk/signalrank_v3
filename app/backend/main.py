from __future__ import annotations

import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv; load_dotenv()
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from ranker.calibration import build_calibration_report
from ranker.compare import compare_candidates
from ranker.evidence_graph import build_evidence_graph
from ranker.groq_client import groq_configured
from ranker.io import write_json, write_review_queue, write_submission
from ranker.jd_compiler import compile_jd
from ranker.rank import build_reports, rank_candidates
from ranker.recruiter_explainer import generate_explanations
from ranker.run_manager import (
    ARTIFACTS,
    RunManagerError,
    artifact_path,
    create_run,
    generated_artifacts,
    list_runs,
    load_metadata,
    read_json_artifact,
    run_dir,
    save_candidate_upload,
    save_metadata,
    save_upload_file,
    status_payload,
    update_metadata,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
ANALYSIS_PATH = OUTPUTS / "analysis.json"
TRAP_PATH = OUTPUTS / "trap_report.json"
EVIDENCE_PATH = OUTPUTS / "evidence_ledger.json"
QUESTIONS_PATH = OUTPUTS / "verification_questions.json"
QUALITY_PATH = OUTPUTS / "shortlist_quality_report.json"
CALIBRATION_PATH = OUTPUTS / "calibration_report.json"
GRAPH_PATH = OUTPUTS / "evidence_graph.json"
EXPLANATIONS_PATH = OUTPUTS / "recruiter_explanations.json"
JD_DNA_PATH = OUTPUTS / "jd_dna_compiled.json"
FINAL_RUN_PATH = OUTPUTS / "final_run_report.json"
RECHECK_PATH = OUTPUTS / "calibration_candidates_to_recheck.csv"
SUMMARY_CACHE = "candidate_summaries.json"

executor = ThreadPoolExecutor(max_workers=2)

app = FastAPI(title="SignalRank API", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else json.dumps(exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"error": True, "message": message, "detail": exc.detail})


def load_json(path: Path, missing: str) -> Any:
    if not path.exists():
        raise HTTPException(status_code=404, detail=missing)
    return json.loads(path.read_text(encoding="utf-8"))


def load_analysis() -> dict[str, Any]:
    return load_json(ANALYSIS_PATH, "analysis.json not found. Run `make sample-rank` or `make full-rank` first.")


def api_error(exc: Exception, status_code: int = 400) -> HTTPException:
    return HTTPException(status_code=status_code, detail=str(exc))


def load_run_json(run_id: str, artifact_name: str, missing: str | None = None) -> Any:
    try:
        return read_json_artifact(run_id, artifact_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=missing or str(exc)) from exc
    except (RunManagerError, json.JSONDecodeError) as exc:
        raise api_error(exc) from exc


def _candidate_rows_from_run(run_id: str) -> list[dict[str, Any]]:
    return load_run_json(run_id, "analysis.json", "analysis.json not found for this run. Run ranking first.").get("top_candidates", [])


def _run_candidate(run_id: str, candidate_id: str) -> dict[str, Any]:
    for row in _candidate_rows_from_run(run_id):
        if row.get("candidate_id") == candidate_id:
            return row
    raise HTTPException(status_code=404, detail="Candidate not present in this run shortlist.")


def _candidate_id(record: dict[str, Any]) -> str:
    return str(record.get("candidate_id") or record.get("id") or record.get("_id") or "")


def _raw_candidate_record(run_id: str, candidate_id: str) -> dict[str, Any]:
    path = artifact_path(run_id, "top100_raw_candidates.jsonl")
    if not path.exists():
        raise FileNotFoundError("Raw candidate pack has not been generated for this run.")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if isinstance(record, dict) and _candidate_id(record) == candidate_id:
                return record
    raise KeyError("Candidate raw record not found for this run.")


def _write_review_pack(run_id: str, candidates_path: Path, rows: list[dict[str, Any]], top_k: int) -> None:
    import csv
    from scripts.extract_top100_review_pack import REVIEW_COLUMNS, flatten, read_candidates

    review_rows = rows[:top_k]
    wanted = {row.get("candidate_id", "") for row in review_rows if row.get("candidate_id")}
    records = read_candidates(candidates_path, wanted)
    merged = [
        {
            **{k: row.get(k, "") for k in row.keys() if k != "dna"},
            **(flatten(records[row["candidate_id"]]) if row.get("candidate_id") in records else {}),
            **{column: "" for column in REVIEW_COLUMNS},
        }
        for row in review_rows
    ]
    out_csv = artifact_path(run_id, "top100_full_review_pack.csv")
    out_jsonl = artifact_path(run_id, "top100_raw_candidates.jsonl")
    fields = list(dict.fromkeys(key for row in merged for key in row))
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged)
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for row in review_rows:
            record = records.get(row.get("candidate_id", ""))
            if record:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _run_rank_job(run_id: str, top_k: int, prefilter_k: int, use_compiled_jd_dna: bool) -> None:
    started = time.perf_counter()
    timings: dict[str, float] = {}
    meta = load_metadata(run_id)
    try:
        candidates = run_dir(run_id) / "uploaded_candidates.jsonl"
        if not candidates.exists():
            raise FileNotFoundError("Upload candidates before starting ranking.")
        jd_compiled = run_dir(run_id) / "jd_dna_compiled.json"
        jd_input = run_dir(run_id) / "jd_dna_input.json"
        jd_path = jd_compiled if use_compiled_jd_dna and jd_compiled.exists() else jd_input if jd_input.exists() else ROOT / "config" / "jd_dna.json"
        if not jd_path.exists():
            raise FileNotFoundError("No JD DNA found for this run.")

        meta.update({"status": "running", "stage": "deep_scoring", "progress": 0.35, "message": "Applying reviewed Role DNA formula and scoring evidence.", "top_k": top_k, "prefilter_k": prefilter_k, "error": ""})
        save_metadata(run_id, meta)
        rank_start = time.perf_counter()
        rows, analysis = rank_candidates(candidates, jd_path, top_k=top_k, prefilter_k=prefilter_k)
        timings["rank_candidates_seconds"] = round(time.perf_counter() - rank_start, 3)

        meta.update({"stage": "artifact_generation", "progress": 0.78, "message": "Writing ranking artifacts."})
        save_metadata(run_id, meta)
        report_start = time.perf_counter()
        reports = build_reports(rows, analysis)
        timings["report_build_seconds"] = round(time.perf_counter() - report_start, 3)
        write_start = time.perf_counter()
        write_submission(rows, artifact_path(run_id, "submission.csv"))
        write_json(analysis, artifact_path(run_id, "analysis.json"))
        write_review_queue(rows, artifact_path(run_id, "review_queue.csv"))
        write_json(reports["trap_report"], artifact_path(run_id, "trap_report.json"))
        write_json(reports["evidence_ledger"], artifact_path(run_id, "evidence_ledger.json"))
        write_json(reports["verification_questions"], artifact_path(run_id, "verification_questions.json"))
        write_json(reports["shortlist_quality_report"], artifact_path(run_id, "shortlist_quality_report.json"))
        timings["core_artifact_writing_seconds"] = round(time.perf_counter() - write_start, 3)

        explanation_start = time.perf_counter()
        explanations = generate_explanations(analysis, reports["evidence_ledger"], reports["trap_report"], reports["verification_questions"])
        timings["explanation_generation_seconds"] = round(time.perf_counter() - explanation_start, 3)
        graph_start = time.perf_counter()
        graph = build_evidence_graph(analysis, reports["evidence_ledger"], reports["verification_questions"], reports["trap_report"])
        timings["evidence_graph_generation_seconds"] = round(time.perf_counter() - graph_start, 3)
        detail_write_start = time.perf_counter()
        write_json(explanations, artifact_path(run_id, "recruiter_explanations.json"))
        write_json(graph, artifact_path(run_id, "evidence_graph.json"))
        timings["detail_artifact_writing_seconds"] = round(time.perf_counter() - detail_write_start, 3)
        review_pack_start = time.perf_counter()
        _write_review_pack(run_id, candidates, rows, top_k)
        timings["review_pack_generation_seconds"] = round(time.perf_counter() - review_pack_start, 3)

        runtime = round(time.perf_counter() - started, 3)
        final_report = {
            "status": "success",
            "run_id": run_id,
            "candidate_file": "uploaded_candidates.jsonl",
            "jd_dna_file": jd_path.name,
            "top_k": top_k,
            "prefilter_k": prefilter_k,
            "runtime_seconds": runtime,
            "timings": {
                "candidate_count": analysis.get("total_candidates_scored", 0),
                "prefilter_seconds": analysis.get("runtime", {}).get("prefilter_seconds"),
                "deep_scoring_seconds": analysis.get("runtime", {}).get("deep_scoring_seconds"),
                "evidence_generation_seconds": analysis.get("runtime", {}).get("evidence_generation_seconds"),
                "explanation_generation_seconds": timings.get("explanation_generation_seconds"),
                "evidence_graph_generation_seconds": timings.get("evidence_graph_generation_seconds"),
                "artifact_writing_seconds": round(
                    timings.get("core_artifact_writing_seconds", 0) + timings.get("detail_artifact_writing_seconds", 0),
                    3,
                ),
                "review_pack_generation_seconds": timings.get("review_pack_generation_seconds"),
                "total_runtime_seconds": runtime,
                "raw": timings,
            },
            "scoring_diagnostics": analysis.get("scoring_diagnostics", {}),
            "generated_files": generated_artifacts(run_id),
            "validation": {
                "submission_validator": "not_run_in_backend",
                "pytest": "not_run_in_backend",
                "frontend_build": "not_run_in_backend",
            },
            "notes": [
                "UI ranking used deterministic SignalRank scoring.",
                "Recruiter summaries and explanations do not alter candidate scores.",
            ],
        }
        write_json(final_report, artifact_path(run_id, "final_run_report.json"))
        meta.update({
            "status": "completed",
            "stage": "completed",
            "progress": 1.0,
            "message": "Ranking complete.",
            "runtime_seconds": runtime,
            "generated_files": generated_artifacts(run_id),
            "error": "",
        })
        save_metadata(run_id, meta)
    except Exception as exc:
        meta.update({
            "status": "failed",
            "stage": "failed",
            "progress": 1.0,
            "message": "Ranking failed.",
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
            "generated_files": generated_artifacts(run_id),
        })
        save_metadata(run_id, meta)


def _summary_from_artifacts(run_id: str, candidate_id: str) -> dict[str, Any]:
    row = _run_candidate(run_id, candidate_id)
    explanations = load_run_json(run_id, "recruiter_explanations.json", "Recruiter explanations are not available for this run.")
    questions = load_run_json(run_id, "verification_questions.json", "Verification questions are not available for this run.")
    ledger = load_run_json(run_id, "evidence_ledger.json", "Evidence ledger is not available for this run.")
    explanation = next((item for item in explanations.get("candidates", []) if item.get("candidate_id") == candidate_id), {})
    verification = next((item for item in questions.get("candidates", []) if item.get("candidate_id") == candidate_id), {})
    evidence = next((item for item in ledger.get("candidates", []) if item.get("candidate_id") == candidate_id), {})
    strengths = [item.get("snippet") or item.get("cluster") for item in (explanation.get("strongest_evidence") or evidence.get("evidence_ledger", []))[:4]]
    concerns = list(explanation.get("risk_or_uncertainty") or row.get("dna", {}).get("risk_drivers", []))[:4]
    recommended_action = explanation.get("recommended_recruiter_action") or "Review the evidence ledger and verify strongest claims before progressing."
    return {
        "candidate_id": candidate_id,
        "summary": explanation.get("executive_summary") or f"Rank #{row.get('rank')} with score {float(row.get('score', 0)):.3f}.",
        "strengths": [str(x) for x in strengths if x],
        "concerns": [str(x) for x in concerns if x],
        "verification_questions": verification.get("questions", [])[:5],
        "recommended_action": recommended_action,
        "grounding_sources": ["analysis.json", "recruiter_explanations.json", "evidence_ledger.json", "verification_questions.json"],
        "score_impact": "none",
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "SignalRank API", "version": "3.0"}


@app.get("/api/capabilities")
def capabilities() -> dict[str, bool]:
    return {
        "uploads": True,
        "role_dna_compile": True,
        "groq_assist": groq_configured(),
        "ranking": True,
        "candidate_summary": True,
        "candidate_compare": True,
        "evidence_graph": True,
        "calibration_upload": True,
        "downloads": True,
        "outreach": False,
        "saved_views": False,
        "notifications": False,
        "candidate_profile_export": False,
    }


@app.post("/api/runs")
def create_run_endpoint() -> dict[str, Any]:
    try:
        meta = create_run()
        return {**meta, "next_step": "upload_candidates"}
    except RunManagerError as exc:
        raise api_error(exc) from exc


@app.get("/api/runs")
def list_runs_endpoint() -> list[dict[str, Any]]:
    return list_runs()


@app.get("/api/runs/{run_id}")
def get_run_endpoint(run_id: str) -> dict[str, Any]:
    try:
        meta = load_metadata(run_id)
        meta["generated_files"] = generated_artifacts(run_id)
        return meta
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    except RunManagerError as exc:
        raise api_error(exc) from exc


@app.post("/api/runs/{run_id}/upload-candidates")
async def upload_candidates_endpoint(run_id: str, file: UploadFile) -> dict[str, Any]:
    try:
        load_metadata(run_id)
        return await save_candidate_upload(run_id, file)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    except RunManagerError as exc:
        raise api_error(exc) from exc


@app.post("/api/runs/{run_id}/upload-jd-dna")
async def upload_jd_dna_endpoint(run_id: str, file: UploadFile) -> dict[str, Any]:
    try:
        load_metadata(run_id)
        filename = Path(file.filename or "").name
        if not filename.lower().endswith(".json"):
            raise RunManagerError("JD DNA upload must be a .json file.")
        destination = run_dir(run_id) / "jd_dna_input.json"
        await save_upload_file(file, destination)
        payload = json.loads(destination.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise RunManagerError("JD DNA must be a JSON object.")
        artifact_path(run_id, "final_run_report.json").unlink(missing_ok=True)
        (run_dir(run_id) / "jd_dna_compiled.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        meta = update_metadata(run_id, status="dna_ready", stage="dna_ready", progress=0.35, message="Structured JD DNA uploaded and ready for review.")
        return {"run_id": run_id, "status": meta["status"], "jd_dna": payload, "next_step": "review_role_dna"}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JD DNA JSON: {exc.msg}") from exc
    except RunManagerError as exc:
        raise api_error(exc) from exc


@app.post("/api/runs/{run_id}/compile-jd-dna")
def compile_jd_dna_endpoint(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        load_metadata(run_id)
        brief = str(payload.get("hiring_needs") or payload.get("brief") or "").strip()
        if not brief:
            raise RunManagerError("Hiring needs text is required.")
        assistive = bool(payload.get("assistive_ai_mode", False))
        existing_path = run_dir(run_id) / "jd_dna_input.json"
        existing = json.loads(existing_path.read_text(encoding="utf-8")) if existing_path.exists() else json.loads((ROOT / "config" / "jd_dna.json").read_text(encoding="utf-8"))
        compiled = compile_jd(brief, existing, assistive_ai=assistive)
        if not assistive and "assistive_ai_mode" not in compiled:
            compiled["assistive_ai_mode"] = "disabled_offline_default"
        (run_dir(run_id) / "job_description.txt").write_text(brief + "\n", encoding="utf-8")
        (run_dir(run_id) / "jd_dna_compiled.json").write_text(json.dumps(compiled, indent=2, ensure_ascii=False), encoding="utf-8")
        meta = update_metadata(run_id, status="dna_ready", stage="dna_ready", progress=0.45, message="Role DNA compiled. Review and edit before ranking.", role_title=compiled.get("role_title", ""))
        return {"run_id": run_id, "status": meta["status"], "jd_dna": compiled, "next_step": "review_role_dna"}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    except (RunManagerError, json.JSONDecodeError) as exc:
        raise api_error(exc) from exc


@app.post("/api/runs/{run_id}/upload-labels")
async def upload_labels_endpoint(run_id: str, file: UploadFile) -> dict[str, Any]:
    try:
        load_metadata(run_id)
        filename = Path(file.filename or "").name
        if not filename.lower().endswith(".csv"):
            raise RunManagerError("Manual labels upload must be a .csv file.")
        destination = run_dir(run_id) / "manual_review_labels.csv"
        await save_upload_file(file, destination)
        analysis_path = artifact_path(run_id, "analysis.json")
        if not analysis_path.exists():
            raise RunManagerError("Run ranking before uploading calibration labels.")
        report = build_calibration_report(
            destination,
            artifact_path(run_id, "calibration_report.json"),
            artifact_path(run_id, "calibration_candidates_to_recheck.csv"),
            analysis_path,
        )
        meta = load_metadata(run_id)
        meta["generated_files"] = generated_artifacts(run_id)
        meta["message"] = "Manual labels uploaded; calibration diagnostics generated."
        save_metadata(run_id, meta)
        return {"run_id": run_id, "status": meta["status"], "calibration": report, "generated_files": meta["generated_files"]}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    except RunManagerError as exc:
        raise api_error(exc) from exc


@app.put("/api/runs/{run_id}/jd-dna")
def save_jd_dna_endpoint(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        load_metadata(run_id)
        if not isinstance(payload, dict):
            raise RunManagerError("JD DNA must be a JSON object.")
        if "clusters" not in payload:
            base = json.loads((ROOT / "config" / "jd_dna.json").read_text(encoding="utf-8"))
            base.update(payload)
            payload = base
        (run_dir(run_id) / "jd_dna_compiled.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        meta = update_metadata(run_id, status="dna_ready", stage="dna_ready", progress=0.5, message="Role DNA saved and ready for ranking.", role_title=payload.get("role_title", ""))
        return {"run_id": run_id, "status": meta["status"], "jd_dna": payload, "next_step": "run_ranking"}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    except RunManagerError as exc:
        raise api_error(exc) from exc


@app.post("/api/runs/{run_id}/rank")
def rank_run_endpoint(run_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        meta = load_metadata(run_id)
        if meta.get("status") == "running":
            return status_payload(run_id)
        payload = payload or {}
        top_k = int(payload.get("top_k", 100))
        prefilter_k = int(payload.get("prefilter_k", 5000))
        if top_k < 1 or top_k > 500:
            raise RunManagerError("top_k must be between 1 and 500.")
        if prefilter_k < top_k:
            prefilter_k = top_k
        use_compiled = bool(payload.get("use_compiled_jd_dna", True))
        update_metadata(run_id, status="running", stage="queued", progress=0.1, message="Ranking job queued.", top_k=top_k, prefilter_k=prefilter_k, error="")
        executor.submit(_run_rank_job, run_id, top_k, prefilter_k, use_compiled)
        return status_payload(run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    except (RunManagerError, ValueError) as exc:
        raise api_error(exc) from exc


@app.get("/api/runs/{run_id}/status")
def run_status_endpoint(run_id: str) -> dict[str, Any]:
    try:
        return status_payload(run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    except RunManagerError as exc:
        raise api_error(exc) from exc


@app.get("/api/runs/{run_id}/rankings")
def run_rankings_endpoint(run_id: str, limit: int = 100) -> list[dict[str, Any]]:
    rows = _candidate_rows_from_run(run_id)[: max(1, min(limit, 500))]
    return [
        {
            "candidate_id": r["candidate_id"],
            "rank": r["rank"],
            "score": r["score"],
            "confidence": r.get("confidence"),
            "archetype": r.get("archetype"),
            "verdict": r.get("verdict"),
            "technical_fit": r.get("technical_fit"),
            "semantic_recovery": r.get("semantic_recovery"),
            "behavioral_fit": r.get("behavioral_fit"),
            "trap_risk": r.get("trap_risk"),
            "trap_risk_category": r.get("trap_risk_category"),
            "claim_evidence_gap": r.get("claim_evidence_gap"),
            "prompt_injection_risk": r.get("prompt_injection_risk"),
            "verification_strength": r.get("verification_strength"),
            "top_positive_driver": r.get("top_positive_driver"),
            "top_risk_driver": r.get("top_risk_driver"),
            "reasoning": r.get("reasoning"),
        }
        for r in rows
    ]


@app.get("/api/runs/{run_id}/rankings/{candidate_id}")
def run_candidate_detail_endpoint(run_id: str, candidate_id: str) -> dict[str, Any]:
    return _run_candidate(run_id, candidate_id)


@app.get("/api/runs/{run_id}/candidate-record/{candidate_id}")
def run_candidate_record_endpoint(run_id: str, candidate_id: str) -> dict[str, Any]:
    try:
        return _raw_candidate_record(run_id, candidate_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Raw candidate pack has not been generated for this run.") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Candidate raw record not found for this run.") from exc
    except (RunManagerError, json.JSONDecodeError) as exc:
        raise api_error(exc) from exc


@app.get("/api/runs/{run_id}/evidence/{candidate_id}")
def run_evidence_endpoint(run_id: str, candidate_id: str) -> dict[str, Any]:
    data = load_run_json(run_id, "evidence_ledger.json", "evidence_ledger.json not found for this run.")
    for row in data.get("candidates", []):
        if row.get("candidate_id") == candidate_id:
            return row
    raise HTTPException(status_code=404, detail="Evidence ledger not found for candidate.")


@app.get("/api/runs/{run_id}/evidence-graph/{candidate_id}")
def run_evidence_graph_endpoint(run_id: str, candidate_id: str) -> dict[str, Any]:
    data = load_run_json(run_id, "evidence_graph.json", "evidence_graph.json not found for this run.")
    if candidate_id not in data:
        raise HTTPException(status_code=404, detail="Evidence graph not found for candidate.")
    return data[candidate_id]


@app.get("/api/runs/{run_id}/recruiter-explanation/{candidate_id}")
def run_recruiter_explanation_endpoint(run_id: str, candidate_id: str) -> dict[str, Any]:
    data = load_run_json(run_id, "recruiter_explanations.json", "recruiter_explanations.json not found for this run.")
    for row in data.get("candidates", []):
        if row.get("candidate_id") == candidate_id:
            return row
    raise HTTPException(status_code=404, detail="Recruiter explanation not found for candidate.")


@app.post("/api/runs/{run_id}/candidates/{candidate_id}/summarize")
def summarize_candidate_endpoint(run_id: str, candidate_id: str) -> dict[str, Any]:
    try:
        cache_path = run_dir(run_id) / SUMMARY_CACHE
        cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        if candidate_id not in cache:
            cache[candidate_id] = _summary_from_artifacts(run_id, candidate_id)
            cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
        return cache[candidate_id]
    except (RunManagerError, json.JSONDecodeError) as exc:
        raise api_error(exc) from exc


@app.get("/api/runs/{run_id}/verification/{candidate_id}")
def run_verification_endpoint(run_id: str, candidate_id: str) -> dict[str, Any]:
    data = load_run_json(run_id, "verification_questions.json", "verification_questions.json not found for this run.")
    for row in data.get("candidates", []):
        if row.get("candidate_id") == candidate_id:
            return row
    raise HTTPException(status_code=404, detail="Verification pack not found for candidate.")


@app.get("/api/runs/{run_id}/traps")
def run_traps_endpoint(run_id: str) -> dict[str, Any]:
    return load_run_json(run_id, "trap_report.json", "trap_report.json not found for this run.")


@app.get("/api/runs/{run_id}/shortlist-quality")
def run_shortlist_quality_endpoint(run_id: str) -> dict[str, Any]:
    return load_run_json(run_id, "shortlist_quality_report.json", "shortlist_quality_report.json not found for this run.")


@app.get("/api/runs/{run_id}/performance")
def run_performance_endpoint(run_id: str) -> dict[str, Any]:
    try:
        report_path = artifact_path(run_id, "final_run_report.json")
        analysis_path = artifact_path(run_id, "analysis.json")
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            return {
                "status": "available",
                "timings": report.get("timings", {}),
                "scoring_diagnostics": report.get("scoring_diagnostics", {}),
                "runtime_seconds": report.get("runtime_seconds"),
            }
        if analysis_path.exists():
            analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
            return {
                "status": "partial",
                "timings": {
                    "candidate_count": analysis.get("total_candidates_scored"),
                    "prefilter_seconds": analysis.get("runtime", {}).get("prefilter_seconds"),
                    "deep_scoring_seconds": analysis.get("runtime", {}).get("deep_scoring_seconds"),
                    "evidence_generation_seconds": analysis.get("runtime", {}).get("evidence_generation_seconds"),
                    "total_runtime_seconds": analysis.get("runtime_seconds"),
                },
                "scoring_diagnostics": analysis.get("scoring_diagnostics", {}),
                "runtime_seconds": analysis.get("runtime_seconds"),
            }
        raise HTTPException(status_code=404, detail="Run ranking to generate performance timings.")
    except RunManagerError as exc:
        raise api_error(exc) from exc


@app.get("/api/runs/{run_id}/calibration")
def run_calibration_endpoint(run_id: str) -> dict[str, Any]:
    path = run_dir(run_id) / "calibration_report.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "status": "unavailable",
        "message": "This calibration is diagnostic only because labelled candidates do not fully overlap the current shortlist.",
        "labels_file_expected": "outputs/manual_review_labels.csv",
    }


@app.get("/api/runs/{run_id}/compare")
def run_compare_endpoint(run_id: str, left: str, right: str) -> dict[str, Any]:
    if not left or not right:
        raise HTTPException(status_code=422, detail="Both left and right candidate IDs are required.")
    try:
        return compare_candidates(left, right, load_run_json(run_id, "analysis.json"))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/runs/{run_id}/download/{artifact_name}")
def download_artifact_endpoint(run_id: str, artifact_name: str) -> FileResponse:
    try:
        path = artifact_path(run_id, artifact_name)
        if not path.exists():
            raise HTTPException(status_code=404, detail="Artifact not found for this run.")
        return FileResponse(path, filename=artifact_name)
    except RunManagerError as exc:
        raise api_error(exc) from exc


@app.get("/api/runs/{run_id}/download-all")
def download_all_endpoint(run_id: str) -> FileResponse:
    try:
        path = run_dir(run_id) / "artifacts.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(ARTIFACTS):
                item = artifact_path(run_id, name)
                if item.exists():
                    archive.write(item, arcname=name)
        if not path.exists():
            raise HTTPException(status_code=404, detail="No artifacts available for this run.")
        return FileResponse(path, filename=f"{run_id}_artifacts.zip")
    except RunManagerError as exc:
        raise api_error(exc) from exc


@app.get("/api/summary")
def summary() -> dict[str, Any]:
    data = load_analysis()
    return {
        "project": data.get("project"),
        "version": data.get("version"),
        "positioning": data.get("positioning"),
        "total_candidates_scored": data.get("total_candidates_scored"),
        "deep_scored_candidates": data.get("deep_scored_candidates"),
        "top_k": data.get("top_k"),
        "runtime_seconds": data.get("runtime_seconds"),
        "score_buckets": data.get("score_buckets"),
        "average_topk_confidence": data.get("average_topk_confidence"),
        "average_topk_trap_risk": data.get("average_topk_trap_risk"),
        "archetype_counts": data.get("archetype_counts"),
        "trap_counts": data.get("trap_counts"),
        "verdict_counts_topk": data.get("verdict_counts_topk"),
        "shortlist_quality": data.get("shortlist_quality"),
        "methodology": data.get("methodology"),
    }


@app.get("/api/rankings")
def rankings(limit: int = 100) -> list[dict[str, Any]]:
    data = load_analysis()
    rows = data.get("top_candidates", [])[: max(1, min(limit, 100))]
    return [
        {
            "candidate_id": r["candidate_id"],
            "rank": r["rank"],
            "score": r["score"],
            "confidence": r.get("confidence"),
            "archetype": r.get("archetype"),
            "verdict": r.get("verdict"),
            "technical_fit": r.get("technical_fit"),
            "semantic_recovery": r.get("semantic_recovery"),
            "behavioral_fit": r.get("behavioral_fit"),
            "trap_risk": r.get("trap_risk"),
            "trap_risk_category": r.get("trap_risk_category"),
            "claim_evidence_gap": r.get("claim_evidence_gap"),
            "prompt_injection_risk": r.get("prompt_injection_risk"),
            "verification_strength": r.get("verification_strength"),
            "top_positive_driver": r.get("top_positive_driver"),
            "top_risk_driver": r.get("top_risk_driver"),
            "reasoning": r.get("reasoning"),
        }
        for r in rows
    ]


@app.get("/api/rankings/{candidate_id}")
def candidate_detail(candidate_id: str) -> dict[str, Any]:
    data = load_analysis()
    for r in data.get("top_candidates", []):
        if r.get("candidate_id") == candidate_id:
            return r
    raise HTTPException(status_code=404, detail="Candidate not present in top shortlist artifact")


@app.get("/api/traps")
def traps() -> dict[str, Any]:
    return load_json(TRAP_PATH, "trap_report.json not found. Run the ranker first.")


@app.get("/api/evidence/{candidate_id}")
def evidence(candidate_id: str) -> dict[str, Any]:
    data = load_json(EVIDENCE_PATH, "evidence_ledger.json not found. Run the ranker first.")
    for row in data.get("candidates", []):
        if row.get("candidate_id") == candidate_id:
            return row
    raise HTTPException(status_code=404, detail="Evidence ledger not found for candidate")


@app.get("/api/verification/{candidate_id}")
def verification(candidate_id: str) -> dict[str, Any]:
    data = load_json(QUESTIONS_PATH, "verification_questions.json not found. Run the ranker first.")
    for row in data.get("candidates", []):
        if row.get("candidate_id") == candidate_id:
            return row
    raise HTTPException(status_code=404, detail="Verification pack not found for candidate")


@app.get("/api/shortlist-quality")
def shortlist_quality() -> dict[str, Any]:
    return load_json(QUALITY_PATH, "shortlist_quality_report.json not found. Run the ranker first.")


@app.get("/api/calibration")
def calibration() -> dict[str, Any]:
    return load_json(CALIBRATION_PATH, "calibration_report.json not found. Run the ranker first.")


@app.get("/api/evidence-graph/{candidate_id}")
def evidence_graph(candidate_id: str) -> dict[str, Any]:
    data = load_json(GRAPH_PATH, "evidence_graph.json not found. Run the final pipeline first.")
    if candidate_id not in data:
        raise HTTPException(status_code=404, detail="Evidence graph not found for candidate")
    return data[candidate_id]


@app.get("/api/recruiter-explanation/{candidate_id}")
def recruiter_explanation(candidate_id: str) -> dict[str, Any]:
    data = load_json(EXPLANATIONS_PATH, "recruiter_explanations.json not found. Run the final pipeline first.")
    for row in data.get("candidates", []):
        if row.get("candidate_id") == candidate_id:
            return row
    raise HTTPException(status_code=404, detail="Recruiter explanation not found for candidate")


@app.get("/api/recheck-queue")
def recheck_queue() -> dict[str, Any]:
    if not RECHECK_PATH.exists():
        raise HTTPException(status_code=404, detail="calibration_candidates_to_recheck.csv not found. Calibration may be unavailable.")
    import csv
    with RECHECK_PATH.open(encoding="utf-8-sig", newline="") as handle:
        return {"candidates": list(csv.DictReader(handle))}


@app.get("/api/jd-dna")
def jd_dna() -> dict[str, Any]:
    return load_json(JD_DNA_PATH, "jd_dna_compiled.json not found. Run the final pipeline first.")


@app.get("/api/final-run-report")
def final_run_report() -> dict[str, Any]:
    return load_json(FINAL_RUN_PATH, "final_run_report.json not found. Run the final pipeline first.")


@app.get("/api/compare")
def compare(left: str, right: str) -> dict[str, Any]:
    if not left or not right:
        raise HTTPException(status_code=422, detail="Both left and right candidate IDs are required.")
    try:
        return compare_candidates(left, right, load_analysis())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/methodology")
def methodology() -> dict[str, Any]:
    return load_analysis().get("methodology", {})
