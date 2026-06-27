from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.backend.main import app
from ranker.run_manager import RunManagerError, artifact_path


client = TestClient(app)
ROOT = Path(__file__).resolve().parents[1]


def create_run_id() -> str:
    response = client.post("/api/runs", json={})
    assert response.status_code == 200
    return response.json()["run_id"]


def test_run_creation_and_status():
    run_id = create_run_id()
    response = client.get(f"/api/runs/{run_id}/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["run_id"] == run_id
    assert payload["status"] == "created"


def test_capabilities_endpoint_reports_supported_features():
    response = client.get("/api/capabilities")
    assert response.status_code == 200
    payload = response.json()
    assert payload["uploads"] is True
    assert payload["role_dna_compile"] is True
    assert payload["ranking"] is True
    assert payload["candidate_summary"] is True
    assert payload["candidate_compare"] is True
    assert payload["evidence_graph"] is True
    assert payload["calibration_upload"] is True
    assert payload["downloads"] is True
    assert payload["outreach"] is False
    assert payload["saved_views"] is False


def test_upload_rejects_non_jsonl_file():
    run_id = create_run_id()
    response = client.post(
        f"/api/runs/{run_id}/upload-candidates",
        files={"file": ("candidates.json", b"{}", "application/json")},
    )
    assert response.status_code == 400
    assert ".jsonl" in response.json()["detail"]


def test_upload_rejects_invalid_jsonl():
    run_id = create_run_id()
    response = client.post(
        f"/api/runs/{run_id}/upload-candidates",
        files={"file": ("candidates.jsonl", b'{"candidate_id":"A"}\nnot-json\n', "application/jsonl")},
    )
    assert response.status_code == 400
    assert "Invalid JSONL" in response.json()["detail"]


def test_artifact_path_rejects_traversal_name():
    run_id = create_run_id()
    with pytest.raises(RunManagerError):
        artifact_path(run_id, "../submission.csv")


def test_missing_artifact_returns_404():
    run_id = create_run_id()
    response = client.get(f"/api/runs/{run_id}/download/submission.csv")
    assert response.status_code == 404
    assert response.json()["error"] is True
    assert "Artifact not found" in response.json()["message"]


def test_candidate_record_missing_before_ranking_is_clean_404():
    run_id = create_run_id()
    response = client.get(f"/api/runs/{run_id}/candidate-record/CAND_X")
    assert response.status_code == 404
    assert response.json()["error"] is True
    assert "Raw candidate pack" in response.json()["message"]


def test_run_artifact_endpoints_after_small_ranking():
    run_id = create_run_id()
    sample = (ROOT / "outputs" / "top100_raw_candidates.jsonl").read_bytes()
    upload = client.post(
        f"/api/runs/{run_id}/upload-candidates",
        files={"file": ("candidates.jsonl", sample, "application/jsonl")},
    )
    assert upload.status_code == 200
    compile_response = client.post(
        f"/api/runs/{run_id}/compile-jd-dna",
        json={"hiring_needs": "Senior AI engineer for retrieval, ranking, evaluation, production ML and product ownership."},
    )
    assert compile_response.status_code == 200
    rank_response = client.post(f"/api/runs/{run_id}/rank", json={"top_k": 3, "prefilter_k": 10})
    assert rank_response.status_code == 200
    for _ in range(40):
        status = client.get(f"/api/runs/{run_id}/status").json()
        if status["status"] in {"completed", "failed"}:
            break
        time.sleep(0.25)
    assert status["status"] == "completed"
    rows = client.get(f"/api/runs/{run_id}/rankings?limit=3").json()
    assert len(rows) == 3
    left, right = rows[0]["candidate_id"], rows[1]["candidate_id"]
    assert client.get(f"/api/runs/{run_id}/candidate-record/{left}").status_code == 200
    assert client.get(f"/api/runs/{run_id}/evidence-graph/{left}").status_code == 200
    assert client.post(f"/api/runs/{run_id}/candidates/{left}/summarize", json={}).status_code == 200
    assert client.get(f"/api/runs/{run_id}/compare?left={left}&right={right}").status_code == 200
    assert client.get(f"/api/runs/{run_id}/performance").json()["status"] == "available"
    labels = f"candidate_id,manual_label\n{left},good_fit\n".encode()
    calibration = client.post(
        f"/api/runs/{run_id}/upload-labels",
        files={"file": ("labels.csv", labels, "text/csv")},
    )
    assert calibration.status_code == 200
    assert calibration.json()["calibration"]["usable_labelled_rows"] == 1
