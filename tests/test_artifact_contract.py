"""Adversarial contract tests: Copilot artifacts must carry the UI routing payloads.

Each artifact type must land in exactly one UI destination:
- table/code  -> Results panel + Code editor (SET_CODE / SET_EXECUTION)
- plotly_spec -> Results panel chart renderer
- metrics     -> Results panel Metrics tab
- report      -> Reporting Studio (report_url/report payload)
- receipt     -> Receipts modal (receipt_id lookup)
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from backend.agent import copilot_agent
from backend.agent.copilot_tools import COPILOT_TOOL_CATALOG, CopilotToolCatalog, CopilotToolContext
from backend.core.dataset_registry import dataset_registry
from backend.ds_engine.execution_receipt import emit_studio_receipt


@pytest.fixture(autouse=True)
def clean_state():
    dataset_registry.clear()
    yield
    dataset_registry.clear()


def _df() -> pd.DataFrame:
    return pd.DataFrame({
        "user_id": list(range(1, 41)),
        "segment": ["pro", "free"] * 20,
        "spend": [float(10 + (i * 7) % 90) for i in range(40)],
        "age": [float(18 + (i * 3) % 50) for i in range(40)],
        "churned": [i % 3 == 0 for i in range(40)],
    })


def _ctx() -> CopilotToolContext:
    return CopilotToolContext(mode="act", dataset_id="ds_contract", df=_df(), dataset_name="contract.csv")


def test_sql_artifact_routes_to_table_and_code_editor():
    catalog = CopilotToolCatalog()
    res = catalog.execute(
        "query_sql",
        {"query": "SELECT segment, COUNT(*) AS n FROM active_dataset GROUP BY segment ORDER BY segment"},
        _ctx(),
    )
    assert res["ok"] is True, res
    art = res["artifact"]
    assert art["type"] == "sql_result"
    assert art["table"]["rows"]
    assert art["code"]


def test_chart_artifact_carries_renderable_spec_not_just_points():
    catalog = CopilotToolCatalog()
    res = catalog.execute(
        "generate_chart",
        {"query": "spend by segment", "x_field": "segment", "y_field": "spend", "chart_type": "bar"},
        _ctx(),
    )
    assert res["ok"] is True, res
    art = res["artifact"]
    assert art["type"] == "chart"
    spec = art["plotly_spec"]
    assert isinstance(spec, dict) and spec.get("data"), spec
    assert art["table"]["rows"]


def test_statistical_artifact_carries_metrics_dict():
    catalog = CopilotToolCatalog()
    res = catalog.execute(
        "run_statistical_analysis",
        {"analysis_type": "statistical_test", "columns": ["spend", "age"], "method": "ttest"},
        _ctx(),
    )
    assert res["ok"] is True, res
    art = res["artifact"]
    assert art["type"] == "analysis"
    assert isinstance(art.get("metrics"), dict)
    assert art.get("code")
    assert art["table"]["rows"]


def test_automl_artifact_carries_metrics_for_metrics_tab():
    catalog = CopilotToolCatalog()
    res = catalog.execute(
        "train_automl",
        {"target_column": "churned", "algorithm": "random_forest", "validation_strategy": "split"},
        _ctx(),
    )
    assert res["ok"] is True, res
    art = res["artifact"]
    assert art["type"] == "ml_model"
    assert art["metrics"], "ML metrics must be present for the Results Metrics tab"
    assert art["receipt_id"]


def test_report_artifact_routes_to_reporting_studio():
    catalog = CopilotToolCatalog()
    res = catalog.execute("generate_report", {"title": "Contract Report"}, _ctx())
    assert res["ok"] is True, res
    art = res["artifact"]
    assert art["type"] == "report"
    assert art["report_url"].startswith("/api/reports/latest")
    assert isinstance(art["report"], dict) and art["report"].get("report_id")


def test_receipt_artifact_routes_to_receipts_modal():
    catalog = CopilotToolCatalog()
    seed = emit_studio_receipt(task_name="contract_probe", capability="SQL", code="value = 1")
    res = catalog.execute(
        "export_receipt",
        {"receipt_id": seed.receipt_id, "format": "json"},
        _ctx(),
    )
    assert res["ok"] is True, res
    art = res["artifact"]
    assert art["type"] == "receipt"
    assert art["receipt_id"] == seed.receipt_id
    assert art["receipt_export"]


def test_verification_gate_only_references_real_catalog_tools():
    catalog_names = set(COPILOT_TOOL_CATALOG)
    assert copilot_agent._VERIFY_TOOLS <= catalog_names, copilot_agent._VERIFY_TOOLS - catalog_names
    assert copilot_agent._MUTATING_VERIFY_TARGETS <= catalog_names, copilot_agent._MUTATING_VERIFY_TARGETS - catalog_names


def test_verified_mutation_tools_require_followup_check():
    # Every state-changing workspace/dataset tool must trigger the verification nudge.
    for tool in ("create_file", "apply_file_patch", "ws_edit_file", "move_file", "delete_file", "connect_dataset"):
        assert tool in copilot_agent._MUTATING_VERIFY_TARGETS, tool


def _with_api_token():
    token = "artifact-contract-token"
    old = os.environ.get("DATAPILOT_API_TOKEN")
    os.environ["DATAPILOT_API_TOKEN"] = token
    return token, old


def _restore_api_token(old) -> None:
    if old is not None:
        os.environ["DATAPILOT_API_TOKEN"] = old
    else:
        os.environ.pop("DATAPILOT_API_TOKEN", None)


def test_artifact_api_returns_chart_payload_the_ui_adapter_reads():
    from fastapi.testclient import TestClient

    from backend.core.run_events import run_execution_manager
    from backend.main import app

    meta = run_execution_manager.register_artifact(
        "run_contract",
        artifact_type="chart",
        title="Contract Chart",
        content={
            "type": "chart",
            "plotly_spec": {"data": [{"x": ["pro", "free"], "y": [3, 2], "type": "bar"}]},
            "table": {"columns": ["x", "y"], "rows": [{"x": "pro", "y": 3}, {"x": "free", "y": 2}]},
        },
        dataset_id="ds_contract",
    )
    token, old = _with_api_token()
    try:
        with TestClient(app) as client:
            resp = client.get(
                f"/api/artifacts/{meta['artifact_id']}",
                headers={"Authorization": f"Bearer {token}"},
            )
        assert resp.status_code == 200, resp.text
        doc = resp.json()
        assert doc["artifact_type"] == "chart"
        assert doc["content"]["plotly_spec"]["data"]
    finally:
        _restore_api_token(old)
        Path(meta["content_uri"]).unlink(missing_ok=True)


def test_receipt_api_returns_canonical_receipt_for_modal():
    from fastapi.testclient import TestClient

    from backend.main import app

    seed = emit_studio_receipt(task_name="modal_probe", capability="SQL", code="value = 2")
    token, old = _with_api_token()
    try:
        with TestClient(app) as client:
            resp = client.get(
                f"/api/receipts/{seed.receipt_id}",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 200, resp.text
            doc = resp.json()
            assert doc["receipt_id"] == seed.receipt_id
            assert doc["capability"] == "SQL"
            assert doc["code_record"]["raw_code"] == "value = 2"

            # The Receipts modal posts this exact payload back for HMAC verification.
            verify_resp = client.post(
                "/api/receipts/verify",
                json={"receipt": doc, "receipt_id": doc["receipt_id"]},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert verify_resp.status_code == 200, verify_resp.text
            assert verify_resp.json()["valid"] is True
    finally:
        _restore_api_token(old)