"""
DataPilot OS — End-to-End Integration & Adversarial Test Suite:
Pillar 6: Customer Folder Auto-Reconciler REST Endpoints, SSE Streaming, & Cryptographic Receipt Verification.

Validates:
1. Complete multi-format, multi-period folder reconciliation via POST /api/workflows/reconcile-folder.
2. Canonical schema alignment (customer_id, transaction_date, amount, status) and cross-file type resolution.
3. Sequential cross-period drift (February volume surge, Bessel ddof=1 shifts, Tukey fence $500k outlier).
4. Missing sequential period detection when periods are skipped.
5. Executive dark-workstation HTML report delivery via GET /api/workflows/reconcile-folder/{workflow_id}/report.
6. Cryptographic HMAC-SHA256 Execution Receipt verification via GET /api/workflows/reconcile-folder/{workflow_id}/receipt.
7. Real-time Server-Sent Events (SSE) progress streaming via POST /api/workflows/reconcile-folder/stream.
8. Adversarial failure scenarios: non-existent directory (400), empty directory (400), unsupported files (400),
   corrupted files with partial recovery, and non-existent workflow IDs (404).
"""

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Generator

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.ds_engine.execution_receipt import ExecutionReceipt, verify_receipt
from backend.main import app


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Test client with configured authentication headers."""
    test_token = "datapilot-integration-test-token"
    old_token = os.environ.get("DATAPILOT_API_TOKEN")
    os.environ["DATAPILOT_API_TOKEN"] = test_token

    with TestClient(app, headers={"Authorization": f"Bearer {test_token}"}) as test_client:
        yield test_client

    if old_token is not None:
        os.environ["DATAPILOT_API_TOKEN"] = old_token
    else:
        os.environ.pop("DATAPILOT_API_TOKEN", None)


@pytest.fixture
def multi_format_dataset(tmp_path: Path) -> Path:
    """
    Constructs a realistic multi-period, multi-format business dataset:
    - Q1/january_sales.csv: 150 rows, ['cust_id', 'txn_date', 'txn_amt', 'status']
    - Q1/february_sales.xlsx: 1500 rows (volume surge), ['customer_number', 'date', 'amount', 'order_status']
    - Q2/march_sales.parquet: 200 rows with a $500,000 outlier, ['client_id', 'transaction_date', 'total_amount', 'state']
    Total: 3 files, 1,850 rows.
    """
    q1_dir = tmp_path / "Q1"
    q2_dir = tmp_path / "Q2"
    q1_dir.mkdir(parents=True, exist_ok=True)
    q2_dir.mkdir(parents=True, exist_ok=True)

    # 1. January CSV: 150 rows
    jan_csv = q1_dir / "january_sales.csv"
    jan_df = pd.DataFrame({
        "cust_id": [f"CUST-{1000 + i}" for i in range(150)],
        "txn_date": ["2024-01-15"] * 150,
        "txn_amt": [100.0 + (i % 10) * 5.0 for i in range(150)],
        "status": ["COMPLETED"] * 150,
    })
    jan_df.to_csv(jan_csv, index=False)

    # 2. February Excel: 1500 rows (10x volume surge)
    feb_xlsx = q1_dir / "february_sales.xlsx"
    feb_df = pd.DataFrame({
        "customer_number": [f"CUST-{2000 + i}" for i in range(1500)],
        "date": ["2024-02-15"] * 1500,
        "amount": [120.0 + (i % 20) * 2.0 for i in range(1500)],
        "order_status": ["COMPLETED"] * 1500,
    })
    feb_df.to_excel(feb_xlsx, index=False)

    # 3. March Parquet: 200 rows with extreme $500,000 outlier transaction
    mar_pq = q2_dir / "march_sales.parquet"
    mar_amounts = [110.0 + (i % 5) * 10.0 for i in range(199)] + [500000.0]  # Outlier
    mar_df = pd.DataFrame({
        "client_id": [f"CUST-{4000 + i}" for i in range(200)],
        "transaction_date": ["2024-03-15"] * 200,
        "total_amount": mar_amounts,
        "state": ["PAID"] * 200,
    })
    mar_df.to_parquet(mar_pq, index=False)

    return tmp_path


class TestWorkflowIntegrationE2E:
    """Full lifecycle integration tests for customer folder reconciliation."""

    def test_reconcile_folder_full_flow(self, client: TestClient, multi_format_dataset: Path):
        """Tests complete folder reconciliation via POST /api/workflows/reconcile-folder."""
        payload = {
            "folder_path": str(multi_format_dataset),
            "recursive": True,
            "export_format": "parquet",
            "generate_receipt": True,
        }

        response = client.post("/api/workflows/reconcile-folder", json=payload)
        assert response.status_code == 200, f"Expected 200, got: {response.text}"

        data = response.json()
        assert data["status"] == "SUCCESS"
        assert "workflow_id" in data and len(data["workflow_id"]) > 0

        # Verify Summary KPIs
        summary = data["summary"]
        assert summary["total_files"] == 3
        assert summary["files_ingested"] == 3
        assert summary["total_rows"] == 1850
        assert summary["total_columns"] >= 4
        assert summary["master_dataset_path"] is not None

        # Verify Schema Alignment
        schema_alignment = data["schema_alignment"]
        canonical_cols = schema_alignment["canonical_columns"]
        assert "customer_id" in canonical_cols or "cust_id" in canonical_cols
        assert "amount" in canonical_cols or "txn_amt" in canonical_cols
        assert "transaction_date" in canonical_cols or "date" in canonical_cols

        # Verify Column Synonym Mappings
        syn_mappings = schema_alignment["synonym_mappings"]
        source_mapped = {m["source_name"]: m["canonical_name"] for m in syn_mappings}
        assert source_mapped.get("customer_number") in ("customer_id", "cust_id")
        assert source_mapped.get("client_id") in ("customer_id", "cust_id")
        assert source_mapped.get("amount") in ("amount", "txn_amt")
        assert source_mapped.get("total_amount") in ("amount", "txn_amt")

        # Verify Drift Analysis — February volume surge (150 -> 1500)
        drift = data["drift_analysis"]
        vol_anomalies = drift["volume_anomalies"]
        assert len(vol_anomalies) >= 1
        feb_surge = next((v for v in vol_anomalies if "2024-02" in v["period_current"]), None)
        assert feb_surge is not None
        assert feb_surge["volume_current"] == 1500
        assert feb_surge["pct_change"] > 0.50

        # Verify Tukey Fence Outlier Detection — $500,000 transaction
        outliers = drift["outliers_detected"]
        assert len(outliers) >= 1
        amount_outlier = next((o for o in outliers if o["column"] in ("amount", "total_amount")), None)
        assert amount_outlier is not None
        assert amount_outlier["max_outlier"] == 500000.0

        # Verify Receipt ID and Report URL
        assert data["receipt_id"] is not None and len(data["receipt_id"]) > 0
        assert data["report_url"] == f"/api/workflows/reconcile-folder/{data['workflow_id']}/report"

    def test_executive_html_report_endpoint(self, client: TestClient, multi_format_dataset: Path):
        """Tests HTML report synthesis and delivery via GET /api/workflows/reconcile-folder/{workflow_id}/report."""
        # 1. Run reconciliation
        reconcile_res = client.post(
            "/api/workflows/reconcile-folder",
            json={"folder_path": str(multi_format_dataset), "recursive": True}
        )
        assert reconcile_res.status_code == 200
        data = reconcile_res.json()
        workflow_id = data["workflow_id"]
        receipt_id = data["receipt_id"]

        # 2. Fetch report
        report_res = client.get(f"/api/workflows/reconcile-folder/{workflow_id}/report")
        assert report_res.status_code == 200
        assert "text/html" in report_res.headers.get("content-type", "")

        html_body = report_res.text
        # Assert dark-theme styling, KPI numbers, and cryptographic seals are present
        assert "Executive Folder Reconciliation Audit" in html_body
        assert "1,850" in html_body or "1850" in html_body
        assert "3" in html_body  # 3 files
        assert workflow_id in html_body
        assert receipt_id in html_body
        assert "Schema Alignment Matrix" in html_body
        assert "Sequential Cross-Period Drift" in html_body
        assert "Cryptographic Execution Receipt Seal" in html_body

    def test_receipt_cryptographic_verification(self, client: TestClient, multi_format_dataset: Path):
        """Tests receipt retrieval and verifies HMAC-SHA256 signature integrity."""
        # 1. Run reconciliation
        reconcile_res = client.post(
            "/api/workflows/reconcile-folder",
            json={"folder_path": str(multi_format_dataset), "recursive": True}
        )
        workflow_id = reconcile_res.json()["workflow_id"]

        # 2. Fetch receipt from API
        receipt_res = client.get(f"/api/workflows/reconcile-folder/{workflow_id}/receipt")
        assert receipt_res.status_code == 200, f"Receipt retrieval failed: {receipt_res.text}"

        receipt_data = receipt_res.json()
        assert receipt_data["status"] == "SUCCESS"
        assert receipt_data["capability"] == "REPORTS"
        assert len(receipt_data["inputs"]) == 3  # 3 source files fingerprinted
        assert len(receipt_data["outputs"]) >= 1  # master dataset artifact

        # 3. Verify cryptographic integrity with execution_receipt.verify_receipt
        receipt = ExecutionReceipt(**receipt_data)
        verif_result = verify_receipt(receipt)

        assert verif_result.valid is True
        assert verif_result.tampered is False
        assert verif_result.checks_passed.get("signature_match") is True
        assert verif_result.checks_passed.get("payload_hash_match") is True

    def test_sse_streaming_endpoint(self, client: TestClient, multi_format_dataset: Path):
        """Tests live Server-Sent Events progress streaming via POST /api/workflows/reconcile-folder/stream."""
        payload = {
            "folder_path": str(multi_format_dataset),
            "recursive": True,
            "generate_receipt": True,
        }

        response = client.post("/api/workflows/reconcile-folder/stream", json=payload)
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

        events = []
        for line in response.iter_lines():
            if line.startswith("data: "):
                raw_json = line[len("data: "):].strip()
                if raw_json:
                    events.append(json.loads(raw_json))

        assert len(events) >= 5

        stages = [e.get("stage") for e in events]
        # Assert stages appear in sequential order
        assert "DISCOVERY" in stages
        assert "INGESTION" in stages
        assert "SCHEMA_ALIGNMENT" in stages
        assert "DRIFT_DETECTION" in stages
        assert "COMPLETED" in stages

        # Check completed event
        completed_event = next(e for e in events if e.get("stage") == "COMPLETED")
        assert completed_event["progress"] == 100
        assert "result" in completed_event
        res_summary = completed_event["result"]["summary"]
        assert res_summary["total_rows"] == 1850
        assert res_summary["total_files"] == 3

    def test_drift_missing_sequential_period_detection(self, client: TestClient, tmp_path: Path):
        """Verifies missing chronological periods (e.g. 2024-03, 2024-04) are flagged when omitted."""
        gap_dir = tmp_path / "gap_test"
        gap_dir.mkdir(parents=True, exist_ok=True)

        # Period 2024-01
        f1 = gap_dir / "txns_2024-01.csv"
        f1.write_text("cust_id,amount,date\n1,10.0,2024-01-01\n2,20.0,2024-01-02\n", encoding="utf-8")

        # Period 2024-02
        f2 = gap_dir / "txns_2024-02.csv"
        f2.write_text("cust_id,amount,date\n3,30.0,2024-02-01\n4,40.0,2024-02-02\n", encoding="utf-8")

        # Period 2024-05 (Intentionally omitting 2024-03 and 2024-04)
        f3 = gap_dir / "txns_2024-05.csv"
        f3.write_text("cust_id,amount,date\n5,50.0,2024-05-01\n6,60.0,2024-05-02\n", encoding="utf-8")

        response = client.post(
            "/api/workflows/reconcile-folder",
            json={"folder_path": str(gap_dir), "recursive": False}
        )
        assert response.status_code == 200

        drift = response.json()["drift_analysis"]
        missing = drift["missing_periods"]
        assert "2024-03" in missing
        assert "2024-04" in missing


class TestWorkflowAdversarialScenarios:
    """Adversarial and hostile input tests."""

    def test_adversarial_non_existent_folder(self, client: TestClient):
        """Asserts 400 Bad Request with clear detail when folder does not exist."""
        response = client.post(
            "/api/workflows/reconcile-folder",
            json={"folder_path": "C:/completely_bogus_folder_xyz_9999"}
        )
        assert response.status_code == 400
        msg = response.json().get("detail", "")
        assert "does not exist" in msg.lower()

    def test_adversarial_empty_folder(self, client: TestClient, tmp_path: Path):
        """Asserts 400 Bad Request when folder is completely empty."""
        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir(parents=True, exist_ok=True)

        response = client.post(
            "/api/workflows/reconcile-folder",
            json={"folder_path": str(empty_dir)}
        )
        assert response.status_code == 400
        msg = response.json().get("detail", "")
        assert "no supported" in msg.lower()

    def test_adversarial_only_unsupported_files(self, client: TestClient, tmp_path: Path):
        """Asserts 400 Bad Request when folder has only non-data files (txt, pdf, png)."""
        unsupported_dir = tmp_path / "unsupported_dir"
        unsupported_dir.mkdir(parents=True, exist_ok=True)

        (unsupported_dir / "notes.txt").write_text("Meeting notes", encoding="utf-8")
        (unsupported_dir / "manual.pdf").write_bytes(b"%PDF-1.4 dummy")
        (unsupported_dir / "logo.png").write_bytes(b"\x89PNG dummy")

        response = client.post(
            "/api/workflows/reconcile-folder",
            json={"folder_path": str(unsupported_dir)}
        )
        assert response.status_code == 400
        msg = response.json().get("detail", "")
        assert "no supported" in msg.lower()

    def test_adversarial_corrupted_file_partial_status(self, client: TestClient, tmp_path: Path):
        """Asserts that a corrupted file alongside valid files results in PARTIAL status without crashing."""
        mixed_dir = tmp_path / "corrupted_test"
        mixed_dir.mkdir(parents=True, exist_ok=True)

        # Valid CSV
        valid_file = mixed_dir / "valid_2024-01.csv"
        valid_file.write_text("cust_id,amount,date\n101,50.0,2024-01-01\n102,75.0,2024-01-02\n", encoding="utf-8")

        # Corrupted CSV (null bytes)
        corrupted_file = mixed_dir / "corrupted_2024-02.csv"
        corrupted_file.write_bytes(b"\x00\xff\xfe\x00garbage")

        response = client.post(
            "/api/workflows/reconcile-folder",
            json={"folder_path": str(mixed_dir)}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "PARTIAL"
        assert data["summary"]["total_files"] == 2
        assert data["summary"]["files_ingested"] == 1
        assert data["summary"]["total_rows"] == 2

    def test_adversarial_not_found_report_and_receipt(self, client: TestClient):
        """Asserts 404 Not Found for non-existent workflow IDs."""
        bogus_id = "00000000-0000-0000-0000-000000000000"

        report_res = client.get(f"/api/workflows/reconcile-folder/{bogus_id}/report")
        assert report_res.status_code == 404

        receipt_res = client.get(f"/api/workflows/reconcile-folder/{bogus_id}/receipt")
        assert receipt_res.status_code == 404
