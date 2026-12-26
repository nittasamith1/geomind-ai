"""
Security, API Contract, Path-Traversal, Error Envelope, and Static Asset Tests.
"""

import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from api.core.security import validate_safe_subpath
from api.firestore_client import TELEMETRY_FILE, _append_local_telemetry
from api.main import app
from api.storage_client import MIRROR_ROOT

client = TestClient(app)


def test_security_headers_present():
    """Verify HTTP hardening headers are returned on API and root responses."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert "permissions-policy" in resp.headers


def test_validate_safe_subpath_blocks_traversal(tmp_path):
    """Verify path traversal and null-byte payloads are rejected."""
    valid = validate_safe_subpath(tmp_path, "exports/predictions.csv")
    assert valid.is_relative_to(tmp_path.resolve())

    for bad in ("../.env", "../../etc/passwd", "models/../../secret.txt", "abc\x00def", ""):
        with pytest.raises(ValueError):
            validate_safe_subpath(tmp_path, bad)


def test_storage_download_rejects_traversal_and_missing():
    """Verify /storage/download refuses traversal paths and non-existent keys cleanly."""
    resp_traversal = client.get("/storage/download/models/..%2F..%2F.env")
    assert resp_traversal.status_code in (400, 404)

    resp_missing = client.get("/storage/download/nonexistent/artifact_missing_123.bin")
    assert resp_missing.status_code == 404
    body = resp_missing.json()
    assert body["status"] == "error"
    assert "detail" in body


def test_admin_api_key_guard_on_mutating_storage_routes(monkeypatch):
    """Verify optional ADMIN_API_KEY enforces X-API-Key when configured."""
    had_mirror = MIRROR_ROOT.exists()
    had_telemetry = TELEMETRY_FILE.exists()
    orig_telemetry = TELEMETRY_FILE.read_text(encoding="utf-8") if had_telemetry else None

    try:
        monkeypatch.setenv("ADMIN_API_KEY", "test-secret-admin-key")

        # Missing header -> 401
        r_missing = client.post("/storage/sync-models")
        assert r_missing.status_code == 401
        assert r_missing.json()["status"] == "error"

        # Wrong header -> 403
        r_wrong = client.post("/storage/export-predictions", headers={"X-API-Key": "wrong-key"})
        assert r_wrong.status_code == 403
        assert r_wrong.json()["status"] == "error"

        # Matching header -> 200
        r_valid = client.post("/storage/export-predictions", headers={"X-API-Key": "test-secret-admin-key"})
        assert r_valid.status_code == 200
        assert r_valid.json()["status"] == "success"
    finally:
        if not had_mirror and MIRROR_ROOT.parent.exists():
            shutil.rmtree(MIRROR_ROOT.parent, ignore_errors=True)
        if had_telemetry and orig_telemetry is not None:
            TELEMETRY_FILE.write_text(orig_telemetry, encoding="utf-8")
        elif not had_telemetry and TELEMETRY_FILE.exists():
            TELEMETRY_FILE.unlink(missing_ok=True)


def test_validation_error_envelope_contract():
    """Verify 422 validation errors conform to the standard ErrorResponse envelope."""
    resp = client.post("/ai/chat", json={"message": ""})
    assert resp.status_code == 422
    data = resp.json()
    assert data["status"] == "error"
    assert "message" in data
    assert "detail" in data


def test_sanitized_internal_error_no_traceback_leak(monkeypatch):
    """Verify internal errors return generic sanitized details without internal secret leakage."""
    from api.routes import storage_routes

    def _boom():
        raise RuntimeError("sensitive_internal_token_should_not_leak")

    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    monkeypatch.setattr(storage_routes, "sync_local_models_to_storage", _boom)

    resp = client.post("/storage/sync-models")
    assert resp.status_code == 500
    body = resp.json()
    assert body["status"] == "error"
    assert "sensitive_internal_token_should_not_leak" not in json.dumps(body)


def test_modular_frontend_assets_served():
    """Verify FastAPI serves modular index.html, CSS, and ES module JS files."""
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "./css/styles.css" in r_index.text
    assert "./js/app.js" in r_index.text

    for asset in ("/css/styles.css", "/js/app.js", "/js/api.js", "/js/markdown.js", "/js/shap.js"):
        r_asset = client.get(asset)
        assert r_asset.status_code == 200, f"Missing static asset route: {asset}"


def test_concurrent_telemetry_append_is_atomic(tmp_path, monkeypatch):
    """Verify concurrent telemetry appends never corrupt JSON structure."""
    import api.firestore_client as fc

    temp_file = tmp_path / "telemetry_concurrent.json"
    monkeypatch.setattr(fc, "TELEMETRY_FILE", temp_file)

    def _write_one(idx: int):
        _append_local_telemetry({"idx": idx, "volume": 1000 + idx})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_write_one, range(40)))

    saved = json.loads(temp_file.read_text(encoding="utf-8"))
    assert len(saved) == 40
    assert {item["idx"] for item in saved} == set(range(40))
