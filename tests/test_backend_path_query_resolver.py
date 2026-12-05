import os
import re
import pytest
import pandas as pd
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from server import app
from backend.main import health_check
from backend.core.dataset_registry import dataset_registry
from backend.api.datasets import connect_local_dataset
from modules.models.execution_result import CanonicalQueryResponse
from backend.intelligence.ollama_service import ollama_service, OllamaResponse, OllamaReadinessStatus
from backend.intelligence.model_gateway import ProviderHealthStatus


@pytest.fixture(autouse=True)
def clean_registry():
    dataset_registry.clear()
    yield
    dataset_registry.clear()


@pytest.fixture
def sample_csv(tmp_path):
    csv_file = tmp_path / "sales.csv"
    csv_file.write_text("sales,region,profit\n100,North,20\n200,North,45\n600,South,120\n800,South,210\n", encoding="utf-8")
    return str(csv_file)


@pytest.fixture
def sample_folder(tmp_path):
    folder = tmp_path / "batch_customer_files"
    folder.mkdir(parents=True, exist_ok=True)
    f1 = folder / "2024_01_sales.csv"
    f1.write_text("date,customer_id,revenue\n2024-01-01,C101,500\n2024-01-02,C102,750\n", encoding="utf-8")
    f2 = folder / "2024_02_sales.csv"
    f2.write_text("date,customer_id,revenue\n2024-02-01,C103,900\n2024-02-02,C104,1100\n", encoding="utf-8")
    return str(folder)


# -------------------------------------------------------------------------
# 1. Health check verification: checks ollama_service AND model_gateway
# -------------------------------------------------------------------------
def test_health_check_ollama_online():
    """If ollama_service is ready, health_check returns status='online' and intent_planner_ready=True."""
    with patch("backend.main.ollama_service") as mock_ollama, \
         patch("backend.intelligence.model_gateway.model_gateway") as mock_gw:
        mock_ollama.verify_ready.return_value = OllamaReadinessStatus(
            ready=True,
            model_available=True,
            model="test-model"
        )
        mock_adapter = MagicMock()
        mock_adapter.check_health.return_value = ProviderHealthStatus(
            is_available=False,
            provider_type="ollama",
            endpoint_url="http://localhost:11434",
            latency_ms=0.0
        )
        mock_gw.get_active_adapter.return_value = mock_adapter
        mock_gw.config.active_provider.value = "ollama"
        mock_gw.config.active_model = "test-model"

        res = health_check()
        assert res["status"] == "online"
        assert res["intent_planner_ready"] is True


def test_health_check_model_gateway_online_when_ollama_offline():
    """If ollama is offline but model_gateway is available, status='online' and intent_planner_ready=True."""
    with patch("backend.main.ollama_service") as mock_ollama, \
         patch("backend.intelligence.model_gateway.model_gateway") as mock_gw:
        mock_ollama.verify_ready.return_value = OllamaReadinessStatus(
            ready=False,
            error_code="OLLAMA_UNAVAILABLE",
            error_message="Ollama daemon is down"
        )
        mock_adapter = MagicMock()
        mock_adapter.check_health.return_value = ProviderHealthStatus(
            is_available=True,
            provider_type="llamacpp",
            endpoint_url="http://localhost:8080/v1",
            latency_ms=12.5
        )
        mock_gw.get_active_adapter.return_value = mock_adapter
        mock_gw.config.active_provider.value = "llamacpp"
        mock_gw.config.active_model = "mistral-7b"

        res = health_check()
        assert res["status"] == "online"
        assert res["intent_planner_ready"] is True
        assert res["model_gateway_status"]["is_available"] is True


def test_health_check_both_offline():
    """If both ollama and model_gateway are down, status='unavailable' and intent_planner_ready=False."""
    with patch("backend.main.ollama_service") as mock_ollama, \
         patch("backend.intelligence.model_gateway.model_gateway") as mock_gw:
        mock_ollama.verify_ready.return_value = OllamaReadinessStatus(
            ready=False,
            error_code="OLLAMA_UNAVAILABLE"
        )
        mock_adapter = MagicMock()
        mock_adapter.check_health.return_value = ProviderHealthStatus(
            is_available=False,
            provider_type="ollama",
            endpoint_url="http://localhost:11434",
            latency_ms=0.0
        )
        mock_gw.get_active_adapter.return_value = mock_adapter
        mock_gw.config.active_provider.value = "ollama"
        mock_gw.config.active_model = "gemma4:e2b"

        res = health_check()
        assert res["status"] == "unavailable"
        assert res["intent_planner_ready"] is False


# -------------------------------------------------------------------------
# 2. connect_local_dataset: handles Windows paths and quotes seamlessly
# -------------------------------------------------------------------------
def test_connect_local_dataset_windows_and_quoted(sample_csv):
    """Handles forward slashes, backslashes, and quoted paths without 404."""
    # 1. Forward slashes
    fwd_path = sample_csv.replace("\\", "/")
    entry1, df1, res1 = connect_local_dataset(fwd_path)
    assert entry1.file_path == os.path.normpath(sample_csv)
    assert len(df1) == 4

    # 2. Backslashes
    bck_path = sample_csv.replace("/", "\\")
    entry2, df2, res2 = connect_local_dataset(bck_path)
    assert entry2.file_path == os.path.normpath(sample_csv)
    assert len(df2) == 4

    # 3. Quoted path (double quotes)
    quoted_d = f'"{sample_csv}"'
    entry3, df3, res3 = connect_local_dataset(quoted_d)
    assert len(df3) == 4

    # 4. Quoted path (single quotes)
    quoted_s = f"'{sample_csv}'"
    entry4, df4, res4 = connect_local_dataset(quoted_s)
    assert len(df4) == 4

    # 5. Non-existent path raises 404
    with pytest.raises(Exception) as exc_info:
        connect_local_dataset("C:/non_existent_folder_99/missing.csv")
    assert "404" in str(exc_info.value) or getattr(exc_info.value, "status_code", None) == 404


# -------------------------------------------------------------------------
# 3. Folder reconciliation via /api/chat, /api/query, and /api/chat/query
# -------------------------------------------------------------------------
def test_chat_reconcile_folder_explicit_prompt(sample_folder):
    """Reconcile folder prompt invokes CustomerFolderReconciler and returns exact contract."""
    client = TestClient(app)
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    norm_folder = os.path.normpath(sample_folder)
    payload = {
        "query": f"reconcile folder {norm_folder}"
    }

    res = client.post("/api/chat", json=payload, headers=headers)
    assert res.status_code == 200, f"Failed: {res.text}"
    data = res.json()

    assert data["status"] == "SUCCEEDED"
    assert data["dataset_id"].startswith("reconciled_")
    assert "Reconciled 2 files in folder" in data["response"]
    assert "Master dataset created with 4 rows." in data["response"]
    assert "artifacts" in data
    assert "reports" in data["artifacts"]
    assert "manifest" in data["artifacts"]
    assert len(data["artifacts"]["reports"]) > 0
    assert data["artifacts"]["manifest"]["files_processed"] == 2
    assert data["artifacts"]["manifest"]["total_rows"] == 4


def test_chat_query_endpoint_reconcile_folder(sample_folder):
    """POST /api/chat/query also supports folder reconciliation."""
    client = TestClient(app)
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    norm_folder = os.path.normpath(sample_folder)
    payload = {
        "query": f'reconcile folder "{norm_folder}"'
    }

    res = client.post("/api/chat/query", json=payload, headers=headers)
    assert res.status_code == 200, f"Failed: {res.text}"
    data = res.json()

    assert data["status"] == "SUCCEEDED"
    assert data["dataset_id"].startswith("reconciled_")
    assert "artifacts" in data
    assert "manifest" in data["artifacts"]


def test_chat_bare_folder_path_detection(sample_folder):
    """Bare folder path where os.path.isdir is True triggers folder reconciliation."""
    client = TestClient(app)
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    norm_folder = os.path.normpath(sample_folder)
    payload = {
        "query": norm_folder
    }

    res = client.post("/api/chat", json=payload, headers=headers)
    assert res.status_code == 200, f"Failed: {res.text}"
    data = res.json()

    assert data["status"] == "SUCCEEDED"
    assert data["dataset_id"].startswith("reconciled_")
    assert "Reconciled 2 files in folder" in data["response"]


# -------------------------------------------------------------------------
# 4. Local file path connect-only via chat
# -------------------------------------------------------------------------
def test_chat_connect_file_path_connect_only(sample_csv):
    """Connecting a bare file path returns connect summary with dataset_id, row_count, column_count."""
    client = TestClient(app)
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    from backend.api.datasets import issue_source_authorization
    payload = {
        "query": sample_csv,
        "source_authorization": issue_source_authorization(sample_csv)["source_authorization"],
    }

    res = client.post("/api/chat", json=payload, headers=headers)
    assert res.status_code == 200, f"Failed: {res.text}"
    data = res.json()

    assert data["status"] == "SUCCEEDED"
    assert data["dataset_id"] is not None
    assert data["dataset_name"] == "sales.csv"
    assert data["row_count"] == 4
    assert data["column_count"] == 3
    assert data["plan"]["primary_intent"] == "CONNECT_DATASET"


# -------------------------------------------------------------------------
# 5. Local file path with accompanying query
# -------------------------------------------------------------------------
def test_chat_file_path_with_accompanying_query(sample_csv):
    """Path + query (e.g. 'clean C:/.../sales.csv') connects and executes against the dataset."""
    client = TestClient(app)
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    orig_req = ollama_service.structured_request
    ollama_service.structured_request = lambda req: OllamaResponse(
        success=True,
        content='{"tool": "filter_data", "arguments": {"column": "sales", "condition": ">", "value": 500}}',
        parsed_json={"tool": "filter_data", "arguments": {"column": "sales", "condition": ">", "value": 500}}
    )

    try:
        from backend.api.datasets import issue_source_authorization
        norm_p = os.path.normpath(sample_csv).replace("\\", "/")
        payload = {
            "query": f"Filter sales > 500 in {norm_p}",
            "source_authorization": issue_source_authorization(sample_csv)["source_authorization"],
        }
        res = client.post("/api/chat/query", json=payload, headers=headers)
    finally:
        ollama_service.structured_request = orig_req

    assert res.status_code == 200, f"Failed: {res.text}"
    data = res.json()
    assert data["status"] == "SUCCEEDED"
    assert data["result"] is not None
    # Verify dataset was connected and made active
    active = dataset_registry.get_active()
    assert active is not None
    assert active.file_path == os.path.normpath(sample_csv)
