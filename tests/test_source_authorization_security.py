from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from server import app
import backend.api.datasets as datasets_api
from backend.core.dataset_registry import dataset_registry
from backend.main import verify_token
from backend.persistence.investigation_store import InvestigationStore, InvestigationStoreError
from modules.models.execution_result import CanonicalQueryResponse


@pytest.fixture(autouse=True)
def isolated_sources(tmp_path, monkeypatch):
    monkeypatch.delenv("DATAPILOT_API_TOKEN", raising=False)
    monkeypatch.setattr(
        datasets_api,
        "_investigation_store",
        InvestigationStore(tmp_path / "investigations.sqlite3"),
    )
    datasets_api._source_authorizations.clear()
    dataset_registry.clear()
    yield
    datasets_api._source_authorizations.clear()
    dataset_registry.clear()


def _csv(path: Path, value: int = 1) -> Path:
    path.write_text(f"value\n{value}\n", encoding="utf-8")
    return path


def test_connect_rejects_path_before_loader_without_source_authorization(tmp_path, monkeypatch):
    source = _csv(tmp_path / "private.csv")
    called = False

    def forbidden_load(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("loader must not run before source authorization")

    monkeypatch.setattr(datasets_api.dataset_loader, "load", forbidden_load)
    response = TestClient(app).post("/api/datasets/connect", json={"file_path": str(source)})

    assert response.status_code == 403
    assert response.json()["error_code"] == "SOURCE_AUTHORIZATION_REQUIRED"
    assert called is False


def test_source_authorization_is_exact_and_one_use(tmp_path):
    source = _csv(tmp_path / "selected.csv")
    other = _csv(tmp_path / "other.csv", 2)
    client = TestClient(app)

    issued = client.post("/api/datasets/authorize-source", json={"file_path": str(source)})
    assert issued.status_code == 200
    token = issued.json()["source_authorization"]

    mismatch = client.post(
        "/api/datasets/connect",
        json={"file_path": str(other), "source_authorization": token},
    )
    assert mismatch.status_code == 403
    assert mismatch.json()["error_code"] == "SOURCE_AUTHORIZATION_MISMATCH"

    issued_again = client.post("/api/datasets/authorize-source", json={"file_path": str(source)}).json()
    connected = client.post(
        "/api/datasets/connect",
        json={"file_path": str(source), "source_authorization": issued_again["source_authorization"]},
    )
    assert connected.status_code == 200, connected.text

    replay = client.post(
        "/api/datasets/connect",
        json={"file_path": str(source), "source_authorization": issued_again["source_authorization"]},
    )
    assert replay.status_code == 403
    assert replay.json()["error_code"] == "SOURCE_AUTHORIZATION_INVALID"


def test_identical_content_at_different_paths_gets_distinct_grants(tmp_path):
    first = _csv(tmp_path / "a.csv")
    second_dir = tmp_path / "nested"
    second_dir.mkdir()
    second = _csv(second_dir / "a.csv")

    _, _, first_result = datasets_api.connect_local_dataset(str(first))
    _, _, second_result = datasets_api.connect_local_dataset(str(second))

    assert first_result["source_grant_id"] != second_result["source_grant_id"]
    assert first_result["investigation_id"] != second_result["investigation_id"]


def test_store_failure_does_not_activate_or_cache_dataset(tmp_path, monkeypatch):
    source = _csv(tmp_path / "uncommitted.csv")

    class BrokenStore:
        def create_investigation(self, *_args, **_kwargs):
            raise InvestigationStoreError("disk unavailable")

    monkeypatch.setattr(datasets_api, "_get_investigation_store", lambda: BrokenStore())
    with pytest.raises(HTTPException) as error:
        datasets_api.connect_local_dataset(str(source))

    assert error.value.status_code == 503
    assert dataset_registry.get_active() is None
    assert dataset_registry.list_all() == []


def test_pii_scanner_failure_is_unknown_not_clean(tmp_path, monkeypatch):
    from backend.governance.pii_sanitizer import PIIScanner

    monkeypatch.setattr(PIIScanner, "scan_dataframe", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("scanner offline")))
    profile = datasets_api.compute_profile_summary(pd.DataFrame({"email": ["person@example.com"]}), "ds_test", "test")

    assert profile["pii_profile"]["scan_status"] == "failed"
    assert profile["pii_profile"]["has_pii"] is None
    assert "unknown" in profile["pii_profile"]["error"].lower()


def test_localhost_cors_is_limited_to_known_renderer_origins():
    client = TestClient(app)
    hostile = client.options(
        "/api/datasets",
        headers={"Origin": "http://localhost:9876", "Access-Control-Request-Method": "GET"},
    )
    trusted = client.options(
        "/api/datasets",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )

    assert hostile.headers.get("access-control-allow-origin") is None
    assert trusted.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_tokenless_real_loopback_request_is_not_trusted(monkeypatch):
    monkeypatch.delenv("DATAPILOT_API_TOKEN", raising=False)
    request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={})
    with pytest.raises(HTTPException) as error:
        verify_token(request)
    assert error.value.status_code == 401


def test_graph_run_fails_loudly_instead_of_fake_started():
    response = TestClient(app).post(
        "/api/graph/run",
        json={"workflow_id": "wf_test", "intent": {}, "dataset_id": "ds_test"},
    )
    assert response.status_code == 501
    assert response.json()["detail"]["error_code"] == "GRAPH_EXECUTION_NOT_IMPLEMENTED"


@pytest.mark.parametrize("domain", ["DATA_SCIENCE", "COORDINATED"])
def test_unified_task_rejects_unapproved_user_path_before_loader(tmp_path, monkeypatch, domain):
    source = _csv(tmp_path / f"{domain.lower()}.csv")
    called = False

    def forbidden_load(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("loader must not run before source authorization")

    monkeypatch.setattr(datasets_api.dataset_loader, "load", forbidden_load)
    prompt = str(source) if domain == "DATA_SCIENCE" else f"Analyze {source} and write report.md"
    response = TestClient(app).post(
        "/api/agent/unified/task",
        json={"prompt": prompt, "domain": domain},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "FAILED"
    assert "authorization" in body["unresolved_errors"][0].lower()
    assert called is False


def test_unified_task_source_authorization_works_once(tmp_path, monkeypatch):
    from modules.query_orchestrator import QueryOrchestrator

    source = _csv(tmp_path / "approved.csv")
    load_calls = 0
    real_load = datasets_api.dataset_loader.load

    def counted_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(datasets_api.dataset_loader, "load", counted_load)
    monkeypatch.setattr(
        QueryOrchestrator,
        "process_query",
        lambda **_kwargs: CanonicalQueryResponse(status="SUCCEEDED", result={"verified": True}),
    )
    client = TestClient(app)
    token = client.post(
        "/api/datasets/authorize-source", json={"file_path": str(source)}
    ).json()["source_authorization"]
    payload = {
        "prompt": str(source),
        "domain": "DATA_SCIENCE",
        "source_authorization": token,
    }

    first = client.post("/api/agent/unified/task", json=payload)
    replay = client.post("/api/agent/unified/task", json=payload)

    assert first.status_code == 200
    assert first.json()["status"] == "COMPLETED"
    assert replay.status_code == 200
    assert replay.json()["status"] == "FAILED"
    assert "authorization" in replay.json()["unresolved_errors"][0].lower()
    assert load_calls == 1
