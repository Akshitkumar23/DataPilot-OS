"""
DataPilot OS — Phase 8.2 Verifiable Execution Receipt API & Studio Integration Suite.
Empirical, adversarial integration tests covering:
1. End-to-end studio receipt emission (Clean, Transform, EDA, SQL, ML, Reports)
2. Cryptographic receipt querying (latest, by ID, dataset filtering)
3. Signature verification and adversarial tamper detection
4. Artifact export (.receipt.json and offline HTML audit badge)
5. Adversarial input validation, 404/422 status checks, and cross-dataset isolation
"""
import copy
import hashlib
import json
import uuid
from typing import Dict, Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.core.dataset_registry import dataset_registry, DatasetEntry
from backend.ds_engine.dataset_profiler import DatasetProfiler
from backend.ds_engine.execution_receipt import receipt_repo, ExecutionReceipt


@pytest.fixture(autouse=True)
def clean_receipt_repo():
    """Ensure clean receipt repository before and after each test."""
    receipt_repo.clear()
    yield
    receipt_repo.clear()


@pytest.fixture
def client():
    """FastAPI TestClient fixture."""
    return TestClient(app)


def create_and_register_dataset(name: str = "telemetry.csv", rows: int = 40) -> DatasetEntry:
    """Creates a real deterministic DataFrame and registers it into dataset_registry."""
    np.random.seed(42)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=rows, freq="h"),
        "sensor_id": [f"S_{i % 4}" for i in range(rows)],
        "revenue": [10.0 + i * 1.5 if i % 7 != 0 else np.nan for i in range(rows)],
        "units": [float(i * 2 + 5) for i in range(rows)],
        "target_class": [int(i % 2) for i in range(rows)],
    })

    ds_id = f"ds_{uuid.uuid4().hex[:8]}"
    prof = DatasetProfiler.profile(df, dataset_name=name)
    entry = DatasetEntry(
        dataset_id=ds_id,
        name=name,
        file_path=f"/tmp/{name}",
        format="csv",
        row_count=len(df),
        column_count=len(df.columns),
        knowledge_model=prof.model_dump(),
        loaded_at="2026-10-01T00:00:00",
        file_hash=prof.dataset_hash,
    )
    dataset_registry.register(ds_id, entry)
    dataset_registry._dataframes_cache[ds_id] = df.copy(deep=True)
    dataset_registry.set_active(ds_id)
    return entry


# -----------------------------------------------------------------------------
# 1. Studio Emission Tests
# -----------------------------------------------------------------------------

def test_clean_operation_emits_receipt(client: TestClient):
    """Applying a governed clean operation emits a verifiable receipt into the repo."""
    entry = create_and_register_dataset("clean_target.csv", rows=30)

    resp = client.post("/api/operations/apply", json={
        "dataset_id": entry.dataset_id,
        "operation": "fill_mean",
        "column": "revenue"
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "SUCCEEDED"
    assert "receipt_id" in data
    assert "receipt" in data
    receipt_id = data["receipt_id"]

    # Verify latest receipt query
    latest_resp = client.get(f"/api/receipts/latest?dataset_id={entry.dataset_id}")
    assert latest_resp.status_code == 200
    latest_data = latest_resp.json()
    assert latest_data["receipt_id"] == receipt_id
    assert latest_data["capability"] == "DATA_CLEAN"
    assert latest_data["task_name"] == "fill_mean"
    assert len(latest_data["inputs"]) >= 1
    assert len(latest_data["inputs"][0]["sha256_hash"]) == 64
    assert len(latest_data["outputs"]) >= 1
    assert latest_data["verification_checks"]["bessel_ddof_checked"] is True


def test_eda_operation_emits_receipt_with_bessel_check(client: TestClient):
    """Descriptive statistics EDA operation automatically emits a signed receipt."""
    entry = create_and_register_dataset("eda_target.csv", rows=35)

    resp = client.post("/api/eda/descriptive", json={
        "dataset_id": entry.dataset_id,
        "columns": ["units"]
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "SUCCEEDED"
    assert "receipt_id" in data
    receipt_id = data["receipt_id"]

    # Query receipt by receipt_id
    rcpt_resp = client.get(f"/api/receipts/{receipt_id}")
    assert rcpt_resp.status_code == 200
    rcpt = rcpt_resp.json()
    assert rcpt["capability"] == "EDA"
    assert rcpt["verification_checks"]["bessel_ddof_checked"] is True
    assert rcpt["verification_checks"]["tukey_fences_applied"] is True
    assert rcpt["verification_checks"]["leak_guard_validated"] is True


def test_sql_operation_emits_receipt_with_query_hash(client: TestClient):
    """Executing governed DuckDB SQL automatically records query AST and emits receipt."""
    entry = create_and_register_dataset("sql_target.csv", rows=25)
    query = "SELECT sensor_id, AVG(units) AS mean_units FROM df GROUP BY sensor_id"

    resp = client.post("/api/sql/execute", json={
        "dataset_id": entry.dataset_id,
        "sql": query
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "SUCCEEDED"
    assert "receipt_id" in data
    assert data["receipt_id"] is not None

    receipt_resp = client.get(f"/api/receipts/{data['receipt_id']}")
    assert receipt_resp.status_code == 200
    rcpt = receipt_resp.json()
    assert rcpt["capability"] == "SQL"
    assert rcpt["code_record"]["execution_type"] == "SQL"
    assert rcpt["code_record"]["raw_code"] == query
    assert len(rcpt["code_record"]["ast_hash"]) == 64


def test_ml_operation_emits_receipt_with_model_tracking(client: TestClient):
    """ML model training emits signed receipt capturing model artifact and leak guard."""
    entry = create_and_register_dataset("ml_target.csv", rows=60)

    resp = client.post("/api/ml/train", json={
        "dataset_id": entry.dataset_id,
        "target": "target_class",
        "features": ["units"],
        "task": "classification",
        "algorithm": "decision_tree"
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "SUCCEEDED"
    assert "receipt_id" in data

    receipt_resp = client.get(f"/api/receipts/{data['receipt_id']}")
    assert receipt_resp.status_code == 200
    rcpt = receipt_resp.json()
    assert rcpt["capability"] == "ML"
    assert rcpt["verification_checks"]["leak_guard_validated"] is True
    assert any(o["artifact_type"] == "MODEL" for o in rcpt["outputs"])


def test_report_generation_emits_receipt_and_harvests_provenance(client: TestClient):
    """Generating an analytical report harvests prior receipts and emits report receipt."""
    entry = create_and_register_dataset("report_target.csv", rows=30)

    # First perform an operation to ensure a prior receipt exists
    client.post("/api/eda/descriptive", json={
        "dataset_id": entry.dataset_id,
        "columns": ["units"]
    })

    # Harvest evidence package
    ev_resp = client.get(f"/api/reports/evidence?dataset_id={entry.dataset_id}")
    assert ev_resp.status_code == 200
    evidence = ev_resp.json()
    assert any(item["capability"] == "PROVENANCE_RECEIPT" for item in evidence["evidence_items"])

    # Generate analytical report
    rep_resp = client.post("/api/reports/generate", json={
        "dataset_id": entry.dataset_id,
        "title": "Sovereign Analytical Audit Report"
    })
    assert rep_resp.status_code == 200

    # Verify latest receipt is of capability REPORTS
    latest_rcpt = client.get(f"/api/receipts/latest?dataset_id={entry.dataset_id}").json()
    assert latest_rcpt["capability"] == "REPORTS"


# -----------------------------------------------------------------------------
# 2. Verification Endpoint Tests
# -----------------------------------------------------------------------------

def test_verify_authentic_receipt_by_payload_and_id(client: TestClient):
    """Genuine receipt passes HMAC-SHA256 signature verification."""
    entry = create_and_register_dataset("auth_verify.csv", rows=20)
    res = client.post("/api/eda/descriptive", json={
        "dataset_id": entry.dataset_id,
        "columns": ["units"]
    }).json()

    receipt_id = res["receipt_id"]
    receipt_data = res["receipt"]

    # 1. Verify via inline dictionary
    v1 = client.post("/api/receipts/verify", json={"receipt": receipt_data})
    assert v1.status_code == 200
    r1 = v1.json()
    assert r1["valid"] is True
    assert r1["tampered"] is False
    assert r1["checks_passed"]["signature_match"] is True
    assert r1["checks_passed"]["payload_hash_match"] is True

    # 2. Verify via receipt_id lookup
    v2 = client.post("/api/receipts/verify", json={"receipt_id": receipt_id})
    assert v2.status_code == 200
    r2 = v2.json()
    assert r2["valid"] is True
    assert r2["tampered"] is False


def test_verify_tampered_receipt_fails(client: TestClient):
    """Adversarially mutated receipts are immediately detected and flagged as tampered."""
    entry = create_and_register_dataset("tamper_target.csv", rows=20)
    res = client.post("/api/eda/descriptive", json={
        "dataset_id": entry.dataset_id,
        "columns": ["units"]
    }).json()
    original_rcpt = res["receipt"]

    # Attack 1: Mutate input row count
    tampered_1 = copy.deepcopy(original_rcpt)
    tampered_1["inputs"][0]["row_count"] = 999999
    v1 = client.post("/api/receipts/verify", json={"receipt": tampered_1})
    assert v1.status_code == 200
    r1 = v1.json()
    assert r1["valid"] is False
    assert r1["tampered"] is True
    assert "mismatch" in r1["reason"].lower()

    # Attack 2: Mutate executed code
    tampered_2 = copy.deepcopy(original_rcpt)
    tampered_2["code_record"]["raw_code"] += "\n# Malicious backdoor injected"
    v2 = client.post("/api/receipts/verify", json={"receipt": tampered_2})
    assert v2.status_code == 200
    r2 = v2.json()
    assert r2["valid"] is False
    assert r2["tampered"] is True

    # Attack 3: Forge digital signature
    tampered_3 = copy.deepcopy(original_rcpt)
    tampered_3["signature"] = "0" * 64
    v3 = client.post("/api/receipts/verify", json={"receipt": tampered_3})
    assert v3.status_code == 200
    r3 = v3.json()
    assert r3["valid"] is False
    assert r3["tampered"] is True


# -----------------------------------------------------------------------------
# 3. Export Endpoint Tests
# -----------------------------------------------------------------------------

def test_export_receipt_json(client: TestClient):
    """Exports canonical .receipt.json artifact with proper headers."""
    entry = create_and_register_dataset("export_json.csv", rows=20)
    res = client.post("/api/eda/descriptive", json={
        "dataset_id": entry.dataset_id,
        "columns": ["units"]
    }).json()
    receipt_id = res["receipt_id"]

    resp = client.post("/api/receipts/export", json={
        "receipt_id": receipt_id,
        "format": "json"
    })
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/json"
    assert f'{receipt_id}.receipt.json' in resp.headers["content-disposition"]
    data = json.loads(resp.text)
    assert data["receipt_id"] == receipt_id
    assert len(data["signature"]) == 64


def test_export_receipt_html(client: TestClient):
    """Exports offline-compliant, dark workstation-styled HTML audit badge."""
    entry = create_and_register_dataset("export_html.csv", rows=20)
    res = client.post("/api/eda/descriptive", json={
        "dataset_id": entry.dataset_id,
        "columns": ["units"]
    }).json()
    receipt_id = res["receipt_id"]

    resp = client.post("/api/receipts/export", json={
        "receipt_id": receipt_id,
        "format": "html"
    })
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert f'{receipt_id}.html' in resp.headers["content-disposition"]
    html_text = resp.text
    assert "<title>DataPilot OS — Verified Execution Receipt" in html_text
    assert "<svg" in html_text
    assert "CRYPTOGRAPHICALLY VERIFIED" in html_text
    assert receipt_id[:13] in html_text


# -----------------------------------------------------------------------------
# 4. History Filtering & Adversarial Error Tests
# -----------------------------------------------------------------------------

def test_receipt_history_filtering_across_datasets(client: TestClient):
    """GET /api/receipts?dataset_id=... isolates history by dataset ID."""
    entry_a = create_and_register_dataset("dataset_A.csv", rows=20)
    entry_b = create_and_register_dataset("dataset_B.csv", rows=20)

    client.post("/api/eda/descriptive", json={"dataset_id": entry_a.dataset_id, "columns": ["units"]})
    client.post("/api/eda/descriptive", json={"dataset_id": entry_a.dataset_id, "columns": ["units"]})
    client.post("/api/eda/descriptive", json={"dataset_id": entry_b.dataset_id, "columns": ["units"]})

    # Filter by dataset A
    resp_a = client.get(f"/api/receipts?dataset_id={entry_a.dataset_id}")
    assert resp_a.status_code == 200
    items_a = resp_a.json()
    assert len(items_a) == 2
    for r in items_a:
        assert any(inp["dataset_id"] == entry_a.dataset_id for inp in r["inputs"])

    # Filter by dataset B
    resp_b = client.get(f"/api/receipts?dataset_id={entry_b.dataset_id}")
    assert resp_b.status_code == 200
    items_b = resp_b.json()
    assert len(items_b) == 1
    for r in items_b:
        assert any(inp["dataset_id"] == entry_b.dataset_id for inp in r["inputs"])

    # Unfiltered total
    resp_all = client.get("/api/receipts")
    assert resp_all.status_code == 200
    assert len(resp_all.json()) >= 3


def test_verify_nonexistent_receipt_id_returns_404(client: TestClient):
    """Querying an unknown receipt ID for verification returns 404."""
    resp = client.post("/api/receipts/verify", json={"receipt_id": "nonexistent-uuid-99999"})
    assert resp.status_code == 404


def test_export_nonexistent_receipt_returns_404(client: TestClient):
    """Exporting an unknown receipt ID returns 404."""
    resp = client.post("/api/receipts/export", json={"receipt_id": "nonexistent-uuid-99999", "format": "json"})
    assert resp.status_code == 404


def test_export_invalid_format_returns_422(client: TestClient):
    """Unsupported export format returns 422 Unprocessable Entity."""
    entry = create_and_register_dataset("invalid_export.csv", rows=20)
    res = client.post("/api/eda/descriptive", json={
        "dataset_id": entry.dataset_id,
        "columns": ["units"]
    }).json()

    resp = client.post("/api/receipts/export", json={"receipt_id": res["receipt_id"], "format": "unsupported_fmt"})
    assert resp.status_code == 422


def test_empty_verify_request_returns_422(client: TestClient):
    """Providing neither receipt nor receipt_id to /verify returns 422."""
    resp = client.post("/api/receipts/verify", json={})
    assert resp.status_code == 422


def test_malformed_receipt_payload_returns_422(client: TestClient):
    """Malformed receipt dictionary payload returns 422."""
    resp = client.post("/api/receipts/verify", json={"receipt": {"invalid_schema": 12345}})
    assert resp.status_code == 422
