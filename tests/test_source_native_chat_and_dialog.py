import os
import shutil
import hashlib
import tempfile
import pytest
import pandas as pd
from fastapi.testclient import TestClient

from server import app
from backend.core.dataset_registry import dataset_registry, DatasetEntry
from backend.api.datasets import extract_dataset_path, connect_local_dataset, UPLOAD_DIR
import backend.api.datasets as datasets_api
from backend.persistence.investigation_store import InvestigationStore
from backend.intelligence.ollama_service import ollama_service, OllamaResponse
from modules.models.execution_result import CanonicalQueryResponse


@pytest.fixture(autouse=True)
def clean_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(
        datasets_api,
        "_investigation_store",
        InvestigationStore(tmp_path / "source-investigations.sqlite3"),
    )
    dataset_registry.clear()
    yield
    dataset_registry.clear()


@pytest.fixture
def sample_csv(tmp_path):
    csv_file = tmp_path / "sales_data.csv"
    csv_file.write_text("sales,region,profit\n100,North,20\n200,North,45\n600,South,120\n800,South,210\n", encoding="utf-8")
    return str(csv_file)


@pytest.fixture
def sample_csv_with_spaces(tmp_path):
    sub_dir = tmp_path / "my business files"
    sub_dir.mkdir(parents=True, exist_ok=True)
    csv_file = sub_dir / "quarterly revenue.csv"
    csv_file.write_text("revenue,quarter,costs\n1500,Q1,900\n2200,Q2,1100\n3100,Q3,1400\n", encoding="utf-8")
    return str(csv_file)


def _authorize_source(client, file_path, headers):
    response = client.post(
        "/api/datasets/authorize-source",
        json={"file_path": file_path},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    return response.json()["source_authorization"]


def test_extract_dataset_path():
    """Verify regex extraction across Windows, POSIX, quoted, and UNC paths."""
    # 1. Windows path only
    p1, r1 = extract_dataset_path(r"D:\Projects\DataPilot\data\sales.csv")
    assert p1 == r"D:\Projects\DataPilot\data\sales.csv"
    assert r1 == ""

    # 2. Windows path with prompt
    p2, r2 = extract_dataset_path(r"Analyze this dataset: D:\Projects\DataPilot\data\sales.csv")
    assert p2 == r"D:\Projects\DataPilot\data\sales.csv"
    assert r2 == "Analyze this dataset"

    # 3. Quoted path with spaces
    p3, r3 = extract_dataset_path(r'"C:\My Documents\quarterly sales.xlsx"')
    assert p3 == r"C:\My Documents\quarterly sales.xlsx"
    assert r3 == ""

    # 4. Quoted path with prompt
    p4, r4 = extract_dataset_path(r'Filter sales > 100 in "C:\My Data\data.csv" please')
    assert p4 == r"C:\My Data\data.csv"
    assert r4 == "Filter sales > 100 in please" or "Filter sales > 100" in r4

    # 5. Non-path query
    res = extract_dataset_path("What is the average sales in the active dataset?")
    assert res is None


def test_source_native_connect_zero_copy(sample_csv):
    """Verify in-place source-native connection does not copy into uploads/."""
    # Snapshot uploads/ before connect
    before_uploads = set(os.listdir(UPLOAD_DIR)) if os.path.exists(UPLOAD_DIR) else set()

    # Connect via helper
    entry, df, res = connect_local_dataset(sample_csv)

    # Assert source-native properties
    assert entry.is_source_native is True
    assert entry.source_storage == "source_native"
    assert entry.file_path == sample_csv
    assert entry.row_count == 4
    assert entry.column_count == 3
    assert dataset_registry.get_active().dataset_id == entry.dataset_id

    # Verify no new files in uploads/
    after_uploads = set(os.listdir(UPLOAD_DIR)) if os.path.exists(UPLOAD_DIR) else set()
    new_files = after_uploads - before_uploads
    assert len(new_files) == 0, f"Files leaked into uploads: {new_files}"


def test_source_native_connect_records_scoped_read_grant(sample_csv, tmp_path, monkeypatch):
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    monkeypatch.setattr(datasets_api, "_investigation_store", store)

    _, _, first = connect_local_dataset(sample_csv)
    _, _, second = connect_local_dataset(sample_csv)

    assert first["investigation_id"] == second["investigation_id"]
    assert first["source_grant_id"] == second["source_grant_id"]
    assert os.path.exists(sample_csv)
    assert not os.path.abspath(sample_csv).startswith(os.path.abspath(UPLOAD_DIR))


def test_chat_direct_path_connection(sample_csv):
    """Sending a bare path to /api/chat connects the dataset source-native."""
    client = TestClient(app)

    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    payload = {
        "query": sample_csv,
        "source_authorization": _authorize_source(client, sample_csv, headers),
    }

    res = client.post("/api/chat", json=payload, headers=headers)
    assert res.status_code == 200, f"Failed: {res.text}"

    data = res.json()
    assert data["status"] == "SUCCEEDED"
    assert data["plan"]["primary_intent"] == "CONNECT_DATASET"
    assert data["result"]["is_source_native"] is True
    assert data["result"]["source_storage"] == "source_native"
    assert data["result"]["row_count"] == 4
    assert data["result"]["column_count"] == 3

    # Active dataset is set
    active = dataset_registry.get_active()
    assert active is not None
    assert active.dataset_id == data["result"]["dataset_id"]


def test_chat_quoted_path_with_spaces(sample_csv_with_spaces):
    """Quoted paths with spaces connect successfully."""
    client = TestClient(app)
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    payload = {
        "query": f'"{sample_csv_with_spaces}"',
        "source_authorization": _authorize_source(client, sample_csv_with_spaces, headers),
    }

    res = client.post("/api/chat", json=payload, headers=headers)
    assert res.status_code == 200, f"Failed: {res.text}"

    data = res.json()
    assert data["status"] == "SUCCEEDED"
    assert data["result"]["is_source_native"] is True
    assert data["result"]["row_count"] == 3


def test_chat_direct_path_with_query_execution(sample_csv):
    """Providing a path + analytical query connects and executes the query."""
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
        payload = {
            "query": f"Filter sales > 500 in {sample_csv}",
            "source_authorization": _authorize_source(client, sample_csv, headers),
        }
        res = client.post("/api/chat", json=payload, headers=headers)
    finally:
        ollama_service.structured_request = orig_req

    assert res.status_code == 200, f"Failed: {res.text}"
    data = res.json()
    assert data["status"] == "SUCCEEDED"
    assert data["result"] is not None
    # Verify dataset was connected and made active
    active = dataset_registry.get_active()
    assert active is not None
    assert active.file_path == sample_csv


def test_chat_missing_path_returns_404():
    """Missing path returns HTTP 404 DATASET_NOT_FOUND without synthetic success."""
    client = TestClient(app)
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    non_existent = r"C:\DataPilot_Test_Non_Existent_Folder\missing_file_9999.csv"
    res = client.post(
        "/api/datasets/authorize-source",
        json={"file_path": non_existent},
        headers=headers,
    )
    assert res.status_code == 404, f"Expected 404, got {res.status_code}: {res.text}"
    data = res.json()
    # Canonical error structure check
    detail = data.get("detail", data)
    code = detail.get("error_code")
    assert code in ("DATASET_NOT_FOUND", "DATASET_INVALID")


def test_failed_connection_preserves_active_dataset(sample_csv):
    """If a new connection fails, the existing active dataset is preserved."""
    # First, connect a valid dataset
    entry, df, res = connect_local_dataset(sample_csv)
    original_id = entry.dataset_id
    assert dataset_registry.get_active().dataset_id == original_id

    # A missing source cannot receive authorization, so it cannot reach chat.
    client = TestClient(app)
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    non_existent = r"C:\Bogus\bad_dataset_123.csv"
    resp = client.post(
        "/api/datasets/authorize-source",
        json={"file_path": non_existent},
        headers=headers,
    )
    assert resp.status_code == 404

    # Active dataset is still the original!
    active_now = dataset_registry.get_active()
    assert active_now is not None
    assert active_now.dataset_id == original_id
