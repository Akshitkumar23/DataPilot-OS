"""
DataPilot OS — Adversarial Integration & In-Place Dataset Verification Suite.
Validates:
1. Zero-copy in-place dataset connection via POST /api/datasets/connect without copying to uploads/.
2. In-place query via POST /api/chat with local file path execution returning 200 OK and CanonicalQueryResponse.
3. Folder reconciliation via POST /api/chat with folder path returning 200 OK, registering master dataset and execution receipts.
4. Health check probe GET /health returning status 'online' and intent_planner_ready=True.
5. PII protection, security boundaries, and path traversal resistance failing safely with typed HTTP error codes (400, 404, 422), never uncaught 500.
"""

import os
import shutil
import tempfile
import pytest
import pandas as pd
from pathlib import Path
from fastapi.testclient import TestClient

from backend.main import app
from backend.core.dataset_registry import dataset_registry, DatasetEntry
from backend.api.datasets import UPLOAD_DIR, connect_local_dataset
from backend.intelligence.ollama_service import ollama_service, OllamaResponse
from modules.models.execution_result import CanonicalQueryResponse
from backend.ds_engine.execution_receipt import receipt_repo, verify_receipt


def extract_error_code(res_data: dict) -> str:
    """Extracts typed error code from CanonicalQueryResponse, FastAPI detail, or error dict."""
    if not isinstance(res_data, dict):
        return ""
    if isinstance(res_data.get("error_code"), str):
        return res_data["error_code"]
    err = res_data.get("error")
    if isinstance(err, dict):
        return err.get("code") or err.get("error_code") or ""
    detail = res_data.get("detail")
    if isinstance(detail, dict):
        if isinstance(detail.get("error_code"), str):
            return detail["error_code"]
        err_d = detail.get("error")
        if isinstance(err_d, dict):
            return err_d.get("code") or err_d.get("error_code") or ""
        return detail.get("code") or ""
    msg = res_data.get("message")
    if isinstance(msg, dict):
        err_m = msg.get("error")
        if isinstance(err_m, dict):
            return err_m.get("code") or err_m.get("error_code") or ""
    return ""


@pytest.fixture(autouse=True)
def clean_registry():
    """Ensure a pristine dataset registry before and after every test."""
    dataset_registry.clear()
    yield
    dataset_registry.clear()


@pytest.fixture
def auth_client():
    """TestClient configured with authentic Authorization headers."""
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return TestClient(app, headers=headers)


@pytest.fixture
def multi_file_folder(tmp_path: Path):
    """Generates a temporary multi-file directory for folder reconciliation testing."""
    folder = tmp_path / "customer_batch"
    folder.mkdir(parents=True, exist_ok=True)

    # 1. Monthly sales CSV
    df1 = pd.DataFrame({
        "customer_id": [f"C-{100 + i}" for i in range(25)],
        "transaction_date": ["2026-01-15"] * 25,
        "amount": [150.0 + (i * 10.0) for i in range(25)],
        "status": ["COMPLETED"] * 25,
    })
    df1.to_csv(folder / "january_sales.csv", index=False)

    # 2. Monthly sales Parquet (with column synonym 'cust_id' and 'total_amount')
    df2 = pd.DataFrame({
        "cust_id": [f"C-{200 + i}" for i in range(30)],
        "transaction_date": ["2026-02-15"] * 30,
        "total_amount": [200.0 + (i * 5.0) for i in range(30)],
        "status": ["COMPLETED"] * 30,
    })
    df2.to_parquet(folder / "february_sales.parquet", index=False)

    return str(folder)


# ==============================================================================
# Pillar 1: Zero-Copy In-Place Dataset Connection (POST /api/datasets/connect)
# ==============================================================================

class TestZeroCopyInPlaceConnection:
    """Verifies that datasets connected via path are zero-copy and never copied to uploads/."""

    def test_connect_bank_marketing_zero_copy(self, auth_client: TestClient):
        """Connecting sample_datasets/bank_marketing.csv registers dataset with 0 bytes written to uploads/."""
        target_path = os.path.normpath("sample_datasets/bank_marketing.csv")
        assert os.path.exists(target_path), f"Required benchmark dataset missing: {target_path}"

        uploads_before = set(os.listdir(UPLOAD_DIR)) if os.path.exists(UPLOAD_DIR) else set()

        payload = {
            "source_type": "local_file",
            "file_path": target_path,
            "source_authorization": auth_client.post(
                "/api/datasets/authorize-source", json={"file_path": target_path}
            ).json()["source_authorization"],
        }
        res = auth_client.post("/api/datasets/connect", json=payload)
        assert res.status_code == 200, f"Connect failed: {res.text}"

        data = res.json()
        assert data.get("is_source_native") is True
        assert data.get("source_storage") == "source_native"
        assert data.get("row_count") > 0
        assert data.get("column_count") > 0

        # Assert no file leakage into uploads/
        uploads_after = set(os.listdir(UPLOAD_DIR)) if os.path.exists(UPLOAD_DIR) else set()
        leaked = uploads_after - uploads_before
        assert len(leaked) == 0, f"In-place connection leaked files into uploads/: {leaked}"

        # Assert dataset is registered and active
        active = dataset_registry.get_active()
        assert active is not None
        assert active.dataset_id == data.get("dataset_id")
        assert active.is_source_native is True
        assert "duration" in active.knowledge_model.get("columns", {}) or any(
            c.get("name") == "duration" for c in data.get("profile_summary", {}).get("columns", [])
        )

    def test_connect_ecommerce_enterprise_zero_copy(self, auth_client: TestClient):
        """Connecting uploads/ecommerce_enterprise_250k.csv operates in-place without file replication."""
        target_path = os.path.normpath("uploads/ecommerce_enterprise_250k.csv")
        if not os.path.exists(target_path):
            pytest.skip(f"Ecommerce dataset not present at {target_path}")

        uploads_before = set(os.listdir(UPLOAD_DIR))

        payload = {
            "source_type": "local_file",
            "file_path": target_path,
            "source_authorization": auth_client.post(
                "/api/datasets/authorize-source", json={"file_path": target_path}
            ).json()["source_authorization"],
        }
        res = auth_client.post("/api/datasets/connect", json=payload)
        assert res.status_code == 200, f"Connect failed: {res.text}"

        data = res.json()
        assert data.get("row_count") == 250000
        assert data.get("column_count") >= 8

        uploads_after = set(os.listdir(UPLOAD_DIR))
        assert uploads_after == uploads_before, "Connecting existing dataset altered uploads directory"

    def test_connect_adversarial_paths_fail_safely(self, auth_client: TestClient):
        """Hostile paths fail closed with typed error codes, never uncaught 500."""
        # 1. Null byte injection
        res1 = auth_client.post("/api/datasets/connect", json={
            "source_type": "local_file",
            "file_path": "sample_datasets/bank_marketing.csv\x00.exe"
        })
        assert res1.status_code == 400
        assert extract_error_code(res1.json()) == "NULL_BYTE_DETECTED"

        # 2. Sensitive system escape
        res2 = auth_client.post("/api/datasets/connect", json={
            "source_type": "local_file",
            "file_path": "../../etc/passwd"
        })
        assert res2.status_code == 400
        assert extract_error_code(res2.json()) == "ACCESS_DENIED"

        # 3. Non-existent path
        res3 = auth_client.post("/api/datasets/connect", json={
            "source_type": "local_file",
            "file_path": "sample_datasets/phantom_file_9999.csv"
        })
        assert res3.status_code == 404
        assert extract_error_code(res3.json()) == "DATASET_NOT_FOUND"

        # 4. Empty path
        res4 = auth_client.post("/api/datasets/connect", json={
            "source_type": "local_file",
            "file_path": "   "
        })
        assert res4.status_code == 400
        assert extract_error_code(res4.json()) == "INVALID_PATH"


# ==============================================================================
# Pillar 2: In-Place Query via /api/chat with Local File Path
# ==============================================================================

class TestInPlaceChatQuery:
    """Verifies that /api/chat dynamically connects datasets from prompts and executes queries."""

    def test_chat_with_dataset_path_and_analytical_plan(self, auth_client: TestClient):
        """Prompt containing file path connects dataset and executes analytical intent returning 200 OK."""
        target_csv = os.path.normpath("sample_datasets/bank_marketing.csv")
        assert os.path.exists(target_csv), f"Required file missing: {target_csv}"

        uploads_before = set(os.listdir(UPLOAD_DIR)) if os.path.exists(UPLOAD_DIR) else set()

        # Deterministic structured EDA plan for duration and campaign
        orig_req = ollama_service.structured_request
        ollama_service.structured_request = lambda req: OllamaResponse(
            success=True,
            content='{"tool": "eda_data", "arguments": {"columns": ["duration", "campaign"]}}',
            parsed_json={"tool": "eda_data", "arguments": {"columns": ["duration", "campaign"]}}
        )

        try:
            source_authorization = auth_client.post(
                "/api/datasets/authorize-source", json={"file_path": target_csv}
            ).json()["source_authorization"]
            payload = {
                "query": f"{target_csv} summarize duration and campaign",
                "source_authorization": source_authorization,
            }
            res = auth_client.post("/api/chat", json=payload)
        finally:
            ollama_service.structured_request = orig_req

        assert res.status_code == 200, f"Chat query failed: {res.text}"
        data = res.json()

        # Assert CanonicalQueryResponse schema
        assert data["status"] == "SUCCEEDED"
        assert data["phase"] == "SUCCEEDED"
        assert data["result"] is not None
        assert data["request_id"] is not None

        # Assert dataset connected in-place and made active
        active = dataset_registry.get_active()
        assert active is not None
        assert os.path.realpath(active.file_path) == os.path.realpath(target_csv)
        assert active.is_source_native is True

        # Assert zero-copy: no files added to uploads/
        uploads_after = set(os.listdir(UPLOAD_DIR)) if os.path.exists(UPLOAD_DIR) else set()
        assert len(uploads_after - uploads_before) == 0

    def test_chat_direct_path_connection_only(self, auth_client: TestClient):
        """Submitting bare dataset path connects dataset and returns typed response with 200 OK."""
        target_csv = os.path.normpath("sample_datasets/bank_marketing.csv")
        source_authorization = auth_client.post(
            "/api/datasets/authorize-source", json={"file_path": target_csv}
        ).json()["source_authorization"]
        res = auth_client.post(
            "/api/chat",
            json={"query": target_csv, "source_authorization": source_authorization},
        )
        assert res.status_code == 200, f"Connect query failed: {res.text}"

        data = res.json()
        assert data["status"] == "SUCCEEDED"
        assert data["plan"]["primary_intent"] == "CONNECT_DATASET"
        assert data["result"]["is_source_native"] is True
        assert data["result"]["row_count"] > 0
        assert data["result"]["column_count"] > 0

    def test_chat_quoted_path_with_spaces_and_query(self, auth_client: TestClient, tmp_path: Path):
        """Quoted path containing whitespace in directory and filename connects and executes safely."""
        sub_dir = tmp_path / "enterprise analytics data"
        sub_dir.mkdir(parents=True, exist_ok=True)
        csv_path = sub_dir / "financial ledger 2026.csv"
        csv_path.write_text("revenue,expenses,quarter\n50000,30000,Q1\n75000,40000,Q2\n", encoding="utf-8")

        orig_req = ollama_service.structured_request
        ollama_service.structured_request = lambda req: OllamaResponse(
            success=True,
            content='{"tool": "filter_data", "arguments": {"column": "revenue", "condition": ">", "value": 60000}}',
            parsed_json={"tool": "filter_data", "arguments": {"column": "revenue", "condition": ">", "value": 60000}}
        )

        try:
            prompt = f'"{csv_path}" filter revenue > 60000'
            source_authorization = auth_client.post(
                "/api/datasets/authorize-source", json={"file_path": str(csv_path)}
            ).json()["source_authorization"]
            res = auth_client.post(
                "/api/chat",
                json={"query": prompt, "source_authorization": source_authorization},
            )
        finally:
            ollama_service.structured_request = orig_req

        assert res.status_code == 200, f"Quoted path chat query failed: {res.text}"
        data = res.json()
        assert data["status"] == "SUCCEEDED"
        active = dataset_registry.get_active()
        assert active is not None
        assert os.path.normpath(active.file_path) == os.path.normpath(str(csv_path))


# ==============================================================================
# Pillar 3: Folder Reconciliation via /api/chat
# ==============================================================================

class TestFolderReconciliationViaChat:
    """Verifies customer folder auto-reconciliation directly through /api/chat."""

    def test_chat_reconcile_folder_executes_and_returns_200(self, auth_client: TestClient, multi_file_folder: str):
        """'reconcile folder <path>' triggers tabular reconciliation and returns CanonicalQueryResponse 200 OK."""
        prompt = f"reconcile folder {multi_file_folder}"
        res = auth_client.post("/api/chat", json={"query": prompt})
        assert res.status_code == 200, f"Folder reconciliation failed: {res.text}"

        data = res.json()
        assert data["status"] == "SUCCEEDED"
        assert data["phase"] == "SUCCEEDED"
        assert data["plan"]["primary_intent"] == "RECONCILE_FOLDER"

        result = data["result"]
        assert result["summary"]["total_files"] == 2
        assert result["summary"]["files_ingested"] == 2
        assert result["summary"]["total_rows"] == 55  # 25 + 30
        assert result["receipt_id"] is not None

        # Verify master dataset was registered in dataset_registry and made active
        master_id = result["master_dataset_id"]
        active = dataset_registry.get_active()
        assert active is not None
        assert active.dataset_id == master_id
        assert active.row_count == 55

        # Verify cryptographic execution receipt
        receipt = receipt_repo.get_receipt(result["receipt_id"])
        assert receipt is not None
        assert verify_receipt(receipt).valid is True

    def test_chat_reconcile_folder_quoted_path(self, auth_client: TestClient, multi_file_folder: str):
        """'reconcile folder "<path>"' with quotes executes properly."""
        prompt = f'reconcile folder "{multi_file_folder}"'
        res = auth_client.post("/api/chat", json={"query": prompt})
        assert res.status_code == 200
        assert res.json()["status"] == "SUCCEEDED"

    def test_chat_reconcile_folder_adversarial_paths(self, auth_client: TestClient, tmp_path: Path):
        """Adversarial folder paths fail safely with typed error codes, never 500."""
        # 1. Non-existent folder -> 404 FOLDER_NOT_FOUND
        res1 = auth_client.post("/api/chat", json={
            "query": "reconcile folder C:/non_existent_folder_alpha_9999"
        })
        assert res1.status_code == 404
        assert extract_error_code(res1.json()) == "FOLDER_NOT_FOUND"

        # 2. Sensitive directory injection -> 400 ACCESS_DENIED
        res2 = auth_client.post("/api/chat", json={
            "query": "reconcile folder /etc/passwd"
        })
        assert res2.status_code == 400
        assert extract_error_code(res2.json()) == "ACCESS_DENIED"

        # 3. Null byte injection -> 400 NULL_BYTE_DETECTED
        res3 = auth_client.post("/api/chat", json={
            "query": "reconcile folder test_dir\x00bad"
        })
        assert res3.status_code == 400
        assert extract_error_code(res3.json()) == "NULL_BYTE_DETECTED"

        # 4. Folder with no tabular data files -> 400 NO_TABULAR_FILES
        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir(parents=True, exist_ok=True)
        (empty_dir / "readme.txt").write_text("no tabular data here", encoding="utf-8")

        res4 = auth_client.post("/api/chat", json={
            "query": f"reconcile folder {empty_dir}"
        })
        assert res4.status_code == 400
        assert extract_error_code(res4.json()) == "NO_TABULAR_FILES"


# ==============================================================================
# Pillar 4: Health Check Probe (GET /health)
# ==============================================================================

class TestHealthCheckProbe:
    """Verifies liveness and readiness contracts on GET /health."""

    def test_health_check_returns_online_and_planner_ready(self, auth_client: TestClient):
        """GET /health must return status 'online' and intent_planner_ready=True."""
        res = auth_client.get("/health")
        assert res.status_code == 200, f"Health check failed: {res.text}"

        data = res.json()
        assert data["status"] == "online"
        assert data["intent_planner_ready"] is True
        assert data["toolspec_ready"] is True
        assert data["toolspec_count"] >= 12
        assert data["backend"] == "DataPilot OS"
        assert data["version"] == "2.0"

    def test_v2_health_alias_parity(self, auth_client: TestClient):
        """GET /api/v2/health returns identical readiness payload."""
        res = auth_client.get("/api/v2/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "online"
        assert data["intent_planner_ready"] is True


# ==============================================================================
# Pillar 5: PII Protection & Security Boundary Guardrails
# ==============================================================================

class TestSecurityAndPIIBoundaries:
    """Verifies PII sanitization and adversarial injection containment."""

    def test_chat_pii_prompt_sanitization(self, auth_client: TestClient):
        """Submitting sensitive PII in query undergoes automated tokenization before LLM dispatch."""
        target_csv = os.path.normpath("sample_datasets/bank_marketing.csv")

        captured_requests = []
        orig_req = ollama_service.structured_request

        def intercept_req(req):
            captured_requests.append(req.prompt)
            return OllamaResponse(
                success=True,
                content='{"tool": "filter_data", "arguments": {"column": "duration", "condition": ">", "value": 100}}',
                parsed_json={"tool": "filter_data", "arguments": {"column": "duration", "condition": ">", "value": 100}}
            )

        ollama_service.structured_request = intercept_req

        try:
            # Query containing duration and sensitive PII (valid RFC email and valid Luhn Visa card)
            pii_query = f"{target_csv} filter duration > 100 for client email 'ceo@enterprise.com' and card '4532-0151-1283-0366'"
            source_authorization = auth_client.post(
                "/api/datasets/authorize-source", json={"file_path": target_csv}
            ).json()["source_authorization"]
            res = auth_client.post(
                "/api/chat",
                json={"query": pii_query, "source_authorization": source_authorization},
            )
        finally:
            ollama_service.structured_request = orig_req

        assert res.status_code == 200
        assert len(captured_requests) > 0

        # Assert raw PII was tokenized out of prompt sent to LLM
        prompt_sent = captured_requests[0]
        assert "ceo@enterprise.com" not in prompt_sent, "Raw email leaked into LLM prompt!"
        assert "4532-0151-1283-0366" not in prompt_sent, "Raw credit card leaked into LLM prompt!"
        assert "4532015112830366" not in prompt_sent, "Normalized credit card leaked into LLM prompt!"

    def test_chat_adversarial_injections_fail_safely(self, auth_client: TestClient):
        """Hostile SQL, script injection, and extreme inputs fail safely with typed errors, never 500."""
        # 1. SQL Injection attempt in dataset path
        res1 = auth_client.post("/api/chat", json={
            "query": "'; DROP TABLE datasets; -- filter balance > 100"
        })
        # Explicit typed error status code (400, 404, or 422), never 500
        assert res1.status_code in (400, 404, 422)
        assert res1.status_code != 500
        err_code = extract_error_code(res1.json())
        assert err_code in ("DATASET_NOT_FOUND", "DATASET_NOT_AVAILABLE", "DATASET_INVALID", "INVALID_QUERY", "AMBIGUOUS_INTENT", "INTENT_PLAN_INVALID", "CLARIFICATION_REQUIRED")

        # 2. Path traversal in dataset path
        res2 = auth_client.post("/api/chat", json={
            "query": "../../../../etc/passwd summarize duration"
        })
        assert res2.status_code in (400, 404, 422)
        assert res2.status_code != 500

        # 3. Empty query payload
        res3 = auth_client.post("/api/chat", json={"query": ""})
        assert res3.status_code == 400
        assert extract_error_code(res3.json()) == "INVALID_QUERY"
