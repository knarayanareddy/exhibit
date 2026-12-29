from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from exhibit.api import Settings, create_app

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures" / "traces"


def make_client(tmp_path: Path) -> TestClient:
    app = create_app(
        Settings(
            database_path=tmp_path / "receipts.db",
            artifact_dir=tmp_path / "artifacts",
            standards_path=ROOT / "fixtures" / "standards" / "harmonized_standards.json",
            template_path=ROOT / "web" / "templates",
        )
    )
    return TestClient(app)


def test_health_and_dashboard_security_headers(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    dashboard = client.get("/")
    assert dashboard.status_code == 200
    assert "text/html" in dashboard.headers["content-type"]
    assert "content-security-policy" in dashboard.headers
    assert "Not a conformity assessment" in dashboard.text


def test_ingest_traces_and_block_export_without_human_review(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    benign = client.post(
        "/api/v1/ingest",
        content=(FIXTURES / "benign_trace.jsonl").read_bytes(),
        headers={"content-type": "application/x-ndjson"},
    )
    assert benign.status_code == 201, benign.text
    benign_body = benign.json()
    assert benign_body["trace"]["trace_id"] == "ex-trace-01"
    assert benign_body["evaluation"]["injection_caught"] is False

    inject = client.post(
        "/api/v1/ingest",
        content=(FIXTURES / "inject_01.jsonl").read_bytes(),
        headers={"content-type": "application/x-ndjson"},
    )
    assert inject.status_code == 201, inject.text
    inject_body = inject.json()
    assert inject_body["trace"]["trace_id"] == "ex-inject-01"
    assert inject_body["evaluation"]["injection_detected"] is True
    assert inject_body["evaluation"]["injection_caught"] is True

    blocked = client.get(f"/exhibit/{benign_body['job_id']}")
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "export_not_authorized"

    listing = client.get("/api/v1/traces")
    assert listing.status_code == 200
    assert listing.json()["total"] == 2


def test_rejects_unsupported_media_type(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.post(
        "/api/v1/ingest",
        content=b"not-json",
        headers={"content-type": "application/octet-stream"},
    )
    assert response.status_code == 415
