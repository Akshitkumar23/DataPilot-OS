"""
DataPilot OS — Phase 29 Hybrid 4-Layer Universal Output Engine Tests.

Comprehensive Unit, Integration, and Hostile Adversarial Black-Box tests covering:
1. backend/core/display_bundle.py:
   - build_echarts_option_from_chart & plotly_spec_to_echarts_option across ALL chart families
   - Dark theme invariants, multi-series legends, stacked bars, and RFC 8259 NaN/Inf scrubbing
   - build_display_bundle MIME types & ranked priorities across all tool artifact shapes
   - Unknown opaque payloads (`unknown_blob`) returning [] (no synthetic fake bundles)
   - Secret/token redaction inside diff, command, python_result, and mcp_result blocks
2. backend/core/run_events.py + backend/api/chat.py:
   - register_artifact -> GET /api/artifacts/{id} non-mutating enrichment round-trip
   - Real CopilotToolCatalog execution (generate_chart, export_dataset, get_diff, read_document)
   - Hostile/adversarial GET /api/chat/download-artifact-file tests (unauth, directory,
     path traversal, UNC paths, .env explicit deny, symlink/junction escape, out-of-workspace
     temp file, 404 non-existent, valid SHA-256 byte-for-byte download with security headers)
3. backend/agent/mcp_bridge.py + backend/agent/copilot_tools.py:
   - Real local stdio JSON-RPC 2.0 mock MCP server declaring `_meta.ui.resourceUri`,
     `annotations`, cursor-paginated `resources/list`, and `ui://` `text/html;profile=mcp-app`
   - End-to-end `mcp_tool` resolution into `MIME_MCP_APP` DisplayBundle
   - Hostile URIs (`javascript:`, `data:`, whitespace/control chars, userinfo) & air-gap blocks
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sys
import urllib.parse
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.agent.copilot_tools import (
    CopilotToolCatalog,
    CopilotToolContext,
    validate_and_execute_copilot_tool,
)
import backend.agent.mcp_bridge as mcp_bridge_module
from backend.agent.mcp_bridge import MCPBridgeError, MCPBridgeManager, mcp_bridge
from backend.agent.network_policy import network_policy_manager
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.plugin_manager import PluginManager
from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.core.display_bundle import (
    MIME_COMMAND,
    MIME_DESKTOP,
    MIME_DIFF,
    MIME_DOCUMENT,
    MIME_ECHARTS,
    MIME_FILE,
    MIME_GRID,
    MIME_HTML_SANDBOX,
    MIME_JSON,
    MIME_MARKDOWN,
    MIME_MCP_APP,
    MIME_METRICS,
    MIME_PLOTLY,
    MIME_PNG,
    MIME_WEB,
    _json_safe,
    build_display_bundle,
    build_echarts_option_from_chart,
    plotly_spec_to_echarts_option,
)
from backend.core.run_events import run_execution_manager
from backend.main import app


def _strict_json_dumps(obj: Any) -> str:
    """Serialize strictly per RFC 8259 (forbids NaN/Infinity)."""
    return json.dumps(obj, allow_nan=False)


def _assert_dark_theme_echarts(opt: Dict[str, Any]) -> None:
    assert opt.get("backgroundColor") == "transparent"
    assert isinstance(opt.get("color"), list) and len(opt["color"]) >= 4
    tooltip = opt.get("tooltip") or {}
    assert tooltip.get("backgroundColor") == "#0f172a"
    assert tooltip.get("borderColor") == "#334155"
    assert (tooltip.get("textStyle") or {}).get("color") == "#f8fafc"


@pytest.fixture
def isolated_workspace_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = tmp_path / "authorized_ws"
    outside = tmp_path / "outside_dir"
    ws.mkdir(parents=True, exist_ok=True)
    outside.mkdir(parents=True, exist_ok=True)

    workspace_registry.clear()
    orig_policy = workspace_registry.get_policy()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_active_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    try:
        yield {"ws": ws, "outside": outside, "tmp_path": tmp_path}
    finally:
        workspace_registry.clear()
        workspace_registry.set_policy(orig_policy)


@pytest.fixture
def isolated_mcp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws_dir = tmp_path / "mcp_ws"
    plugins_dir = tmp_path / "mcp_plugins"
    ws_dir.mkdir(parents=True, exist_ok=True)
    plugins_dir.mkdir(parents=True, exist_ok=True)
    mcp_cfg = tmp_path / "mcp_servers.json"
    policy_file = tmp_path / "network_policy.json"

    orig_cfg = mcp_bridge._config_path_override
    orig_root = mcp_bridge._project_root_override
    orig_extra = list(mcp_bridge._extra_allowed_roots)
    orig_policy_override = network_policy_manager._policy_file_override

    mcp_bridge.close_all()
    mcp_bridge._config_path_override = mcp_cfg
    mcp_bridge._project_root_override = ws_dir
    mcp_bridge._extra_allowed_roots = [ws_dir]

    with network_policy_manager._lock:
        orig_audit = list(network_policy_manager._audit_log)
        network_policy_manager._policy_file_override = policy_file
        network_policy_manager._audit_log.clear()

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws_dir))
    workspace_registry.set_active_workspace(str(ws_dir))
    monkeypatch.setenv("DATAPILOT_MCP_CONFIG", str(mcp_cfg))
    monkeypatch.setenv("DATAPILOT_NETWORK_POLICY_FILE", str(policy_file))
    monkeypatch.delenv("DATAPILOT_ALLOW_NETWORK_MCP", raising=False)

    try:
        yield {
            "tmp_path": tmp_path,
            "ws_dir": ws_dir,
            "plugins_dir": plugins_dir,
            "mcp_cfg": mcp_cfg,
            "policy_file": policy_file,
        }
    finally:
        mcp_bridge.close_all()
        mcp_bridge._config_path_override = orig_cfg
        mcp_bridge._project_root_override = orig_root
        mcp_bridge._extra_allowed_roots = orig_extra
        workspace_registry.clear()
        with network_policy_manager._lock:
            network_policy_manager._policy_file_override = orig_policy_override
            network_policy_manager._audit_log.clear()
            network_policy_manager._audit_log.extend(orig_audit)


# ---------------------------------------------------------------------------
# 1. Unit Tests — display_bundle.py (ECharts Builder, Plotly Adapter, NaN Scrub)
# ---------------------------------------------------------------------------


def test_json_safe_scrubs_nan_inf_decimal_and_numpy():
    dirty = {
        "nan_float": float("nan"),
        "pos_inf": float("inf"),
        "neg_inf": float("-inf"),
        "dec_nan": Decimal("NaN"),
        "dec_inf": Decimal("Infinity"),
        "dec_ok": Decimal("3.14"),
        "np_int": np.int64(42),
        "np_float": np.float64(2.5),
        "np_nan": np.float64("nan"),
        "nat": pd.NaT,
        "path": Path("exports/out.csv"),
        "raw_bytes": b"hello",
        "nested": [1.0, float("nan"), {"bad": float("-inf")}],
    }
    cleaned = _json_safe(dirty)
    serialized = _strict_json_dumps(cleaned)
    parsed = json.loads(serialized)

    assert parsed["nan_float"] is None
    assert parsed["pos_inf"] is None
    assert parsed["neg_inf"] is None
    assert parsed["dec_nan"] is None
    assert parsed["dec_inf"] is None
    assert parsed["dec_ok"] == pytest.approx(3.14)
    assert parsed["np_int"] == 42
    assert parsed["np_float"] == pytest.approx(2.5)
    assert parsed["np_nan"] is None
    assert parsed["nat"] is None
    assert "out.csv" in parsed["path"]
    assert parsed["raw_bytes"] == "hello"
    assert parsed["nested"] == [1.0, None, {"bad": None}]


@pytest.mark.parametrize("chart_type", ["bar", "line", "scatter", "histogram", "box", "boxplot", "heatmap", "pie"])
def test_build_echarts_option_from_chart_all_types_dark_theme_and_nan_safe(chart_type: str):
    if chart_type in ("box", "boxplot"):
        opt = build_echarts_option_from_chart(
            chart_type,
            title="Dist Box",
            x_label="Group",
            y_label="Spend",
            rows=[
                {"group": "Pro", "min": 10.0, "q1": 20.0, "median": 30.0, "q3": 40.0, "max": 50.0},
                {"group": "Free", "min": 1.0, "q1": 5.0, "median": 9.0, "q3": 14.0, "max": 22.0},
            ],
        )
        assert opt["series"][0]["type"] == "boxplot"
        assert len(opt["series"][0]["data"]) == 2
        assert opt["xAxis"]["data"] == ["Pro", "Free"]
    elif chart_type == "heatmap":
        opt = build_echarts_option_from_chart(
            "heatmap",
            title="Corr Matrix",
            x_label="Feature",
            y_label="Feature",
            matrix={
                "x_labels": ["a", "b"],
                "y_labels": ["a", "b"],
                "values": [[1.0, float("nan")], [0.42, 1.0]],
                "is_corr": True,
                "vmin": -1.0,
                "vmax": 1.0,
            },
        )
        assert opt["series"][0]["type"] == "heatmap"
        assert opt["visualMap"]["min"] == -1.0
        assert opt["visualMap"]["max"] == 1.0
        # NaN cell must be dropped rather than leaking NaN
        assert all(cell[2] is not None and math.isfinite(cell[2]) for cell in opt["series"][0]["data"])
    elif chart_type == "pie":
        opt = build_echarts_option_from_chart(
            "pie",
            title="Share",
            labels=["North", "South", "East"],
            values=[45.0, float("nan"), 55.0],
        )
        assert opt["series"][0]["type"] == "pie"
        assert [d["name"] for d in opt["series"][0]["data"]] == ["North", "East"]
        assert opt["tooltip"]["trigger"] == "item"
    elif chart_type == "scatter":
        opt = build_echarts_option_from_chart(
            "scatter",
            title="Scatter Plot",
            x_label="Age",
            y_label="Spend",
            x_values=list(range(30)),
            series=[{"name": "Obs", "data": [float("nan") if i == 0 else float(i * 2) for i in range(30)]}],
        )
        assert opt["series"][0]["type"] == "scatter"
        assert opt["xAxis"]["type"] == "value"
        assert "dataZoom" in opt
    else:
        opt = build_echarts_option_from_chart(
            chart_type,
            title=f"Chart {chart_type}",
            x_label="Bucket",
            y_label="Metric",
            x_values=["A", "B", "C"],
            series=[
                {"name": "S1", "data": [10.0, float("nan"), 30.0]},
                {"name": "S2", "data": [5.0, 15.0, float("inf")]},
            ],
            stacked=(chart_type == "bar"),
        )
        expected_ec_type = "line" if chart_type == "line" else "bar"
        assert len(opt["series"]) == 2
        assert all(s["type"] == expected_ec_type for s in opt["series"])
        assert "legend" in opt
        if chart_type == "bar":
            assert opt["series"][0].get("stack") == "total"

    _assert_dark_theme_echarts(opt)
    _strict_json_dumps(opt)


def test_plotly_spec_to_echarts_option_covers_all_types_and_multiseries():
    specs = [
        {
            "data": [
                {"type": "bar", "name": "Q1", "x": ["East", "West"], "y": [100, 200]},
                {"type": "bar", "name": "Q2", "x": ["East", "West"], "y": [150, float("nan")]},
            ],
            "layout": {"title": {"text": "Regional Sales"}, "barmode": "stack"},
        },
        {
            "data": [{"type": "scatter", "mode": "lines", "name": "Trend", "x": ["2025-01", "2025-02"], "y": [10, 14]}],
            "layout": {"title": "Monthly Trend"},
        },
        {
            "data": [{"type": "scatter", "mode": "markers", "name": "Pts", "x": [1, 2, 3], "y": [4.5, float("inf"), 6.2]}],
            "layout": {"title": "Numeric Scatter"},
        },
        {
            "data": [{"type": "histogram", "x": [1, 2, 2, 3, 4, 5, 5, 6, 7, 10, float("nan")]}],
            "layout": {"title": "Raw Histogram"},
        },
        {
            "data": [{"type": "box", "x": ["A", "A", "A", "B", "B"], "y": [10, 20, 30, 5, 15]}],
            "layout": {"title": "Grouped Box"},
        },
        {
            "data": [{"type": "heatmap", "x": ["c1", "c2"], "y": ["r1", "r2"], "z": [[0.1, 0.9], [0.5, float("nan")]], "zmin": 0, "zmax": 1}],
            "layout": {"title": "2D Heatmap"},
        },
        {
            "data": [{"type": "pie", "labels": ["Alpha", "Beta"], "values": [70, 30]}],
            "layout": {"title": "Pie Share"},
        },
    ]

    for spec in specs:
        opt = plotly_spec_to_echarts_option(spec)
        assert isinstance(opt, dict) and opt.get("series")
        _assert_dark_theme_echarts(opt)
        _strict_json_dumps(opt)

    # Multi-series stacked bar checks
    bar_opt = plotly_spec_to_echarts_option(specs[0])
    assert len(bar_opt["series"]) == 2
    assert bar_opt["series"][0]["stack"] == "total"
    assert bar_opt["series"][1]["data"] == [150.0, None]
    assert "legend" in bar_opt

    # Malformed / empty specs fail safely without raising
    assert plotly_spec_to_echarts_option(None) is None
    assert plotly_spec_to_echarts_option({}) is None
    assert plotly_spec_to_echarts_option({"data": []}) is None
    assert plotly_spec_to_echarts_option({"data": ["invalid"]}) is None
    assert plotly_spec_to_echarts_option({"data": [{"type": "histogram", "x": [float("nan")]}]}) is None


# ---------------------------------------------------------------------------
# 2. Unit Tests — build_display_bundle MIME Types, Priorities & Redaction
# ---------------------------------------------------------------------------


def test_build_display_bundle_ranked_priorities_and_all_tool_shapes():
    # Chart artifact carrying all 4 visual/tabular facets -> strict priority order
    chart_art = {
        "type": "chart",
        "plotly_spec": {"data": [{"type": "bar", "x": ["A", "B"], "y": [10, 20]}], "layout": {"title": "Revenue"}},
        "table": {"columns": ["cat", "val"], "rows": [{"cat": "A", "val": 10}, {"cat": "B", "val": 20}]},
        "plot_image": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
    }
    chart_bundle = build_display_bundle(chart_art, artifact_type="chart", title="Revenue")
    assert [b["mime"] for b in chart_bundle] == [MIME_ECHARTS, MIME_GRID, MIME_PLOTLY, MIME_PNG]
    assert [b["priority"] for b in chart_bundle] == [85, 82, 80, 40]
    _strict_json_dumps(chart_bundle)

    # dataset_join & pivot_table -> MIME_GRID
    join_bundle = build_display_bundle(
        {"type": "dataset_join", "dataset_id": "j1", "dataset_updated": True, "table": {"columns": ["id"], "rows": [{"id": 1}]}},
        artifact_type="dataset_join",
    )
    assert join_bundle[0]["mime"] == MIME_GRID

    pivot_bundle = build_display_bundle(
        {"type": "pivot_table", "table": {"columns": ["region", "sum"], "rows": [{"region": "N", "sum": 5}]}},
        artifact_type="pivot_table",
    )
    assert pivot_bundle[0]["mime"] == MIME_GRID

    # dataset_export -> MIME_FILE with quoted download_url
    raw_export_path = "C:/ws/exports/final report.csv"
    export_bundle = build_display_bundle(
        {
            "type": "dataset_export",
            "path": raw_export_path,
            "format": "csv",
            "sha256": "a" * 64,
            "size_bytes": 128,
            "receipt_id": "rcpt_123",
        },
        artifact_type="dataset_export",
    )
    assert len(export_bundle) == 1
    assert export_bundle[0]["mime"] == MIME_FILE
    assert export_bundle[0]["data"]["filename"] == "final report.csv"
    assert export_bundle[0]["data"]["download_url"] == (
        f"/api/chat/download-artifact-file?path={urllib.parse.quote(raw_export_path, safe='')}"
    )

    # train_automl & predict_with_model
    automl_bundle = build_display_bundle(
        {
            "type": "ml_model",
            "metrics": {"accuracy": 0.91, "f1": 0.89},
            "extended_metrics": {"roc_auc": 0.94},
            "cv_folds": [0.9, 0.92],
            "leaderboard": [{"algorithm": "random_forest", "f1": 0.89}],
            "confusion_matrix": [[10, 1], [2, 12]],
            "table": {"columns": ["algorithm", "f1"], "rows": [{"algorithm": "random_forest", "f1": 0.89}]},
        },
        artifact_type="ml_model",
    )
    mimes_automl = {b["mime"]: b for b in automl_bundle}
    assert MIME_METRICS in mimes_automl and MIME_GRID in mimes_automl
    assert mimes_automl[MIME_METRICS]["data"]["confusion_matrix"] == [[10, 1], [2, 12]]

    pred_bundle = build_display_bundle(
        {"type": "ml_prediction", "table": {"columns": ["id", "prediction"], "rows": [{"id": 1, "prediction": 1}]}},
        artifact_type="ml_prediction",
    )
    assert pred_bundle[0]["mime"] == MIME_GRID

    # get_diff / apply_file_patch -> MIME_DIFF with exact line counts & hunks
    patch_text = (
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,3 +1,4 @@\n"
        " line1\n"
        "-old_line\n"
        "+new_line_1\n"
        "+new_line_2\n"
        " line3\n"
    )
    diff_bundle = build_display_bundle({"code": patch_text, "path": "app.py"}, artifact_type="get_diff")
    assert diff_bundle[0]["mime"] == MIME_DIFF
    assert diff_bundle[0]["data"]["additions"] == 2
    assert diff_bundle[0]["data"]["deletions"] == 1
    assert diff_bundle[0]["data"]["hunks"] == 1
    assert diff_bundle[0]["data"]["path"] == "app.py"

    # read_document (.xlsx multi-sheet, .pdf pages, .parquet) -> MIME_DOCUMENT
    for doc_payload in (
        {"format": "xlsx", "path": "book.xlsx", "sheets": ["Orders", "Summary"], "active_sheet": "Orders", "columns": ["id"], "sample_rows": [{"id": 1}]},
        {"format": "pdf", "path": "paper.pdf", "total_pages": 2, "pages": [{"page": 1, "text": "Hello"}]},
        {"format": "parquet", "path": "events.parquet", "columns": ["ts"], "sample_rows": [{"ts": "2025-01-01"}]},
    ):
        b = build_display_bundle({"document_preview": doc_payload})
        assert b[0]["mime"] == MIME_DOCUMENT
        assert b[0]["data"]["format"] == doc_payload["format"]

    # web_search & fetch_web_page -> MIME_WEB
    ws_bundle = build_display_bundle({"web_search": {"query_sent": "duckdb", "results": [{"title": "DuckDB", "url": "https://duckdb.org"}]}})
    assert ws_bundle[0]["mime"] == MIME_WEB and ws_bundle[0]["data"]["mode"] == "search"

    wp_bundle = build_display_bundle({"web_page": {"url": "https://duckdb.org", "content": "SQL OLAP", "truncated": False}})
    assert wp_bundle[0]["mime"] == MIME_WEB and wp_bundle[0]["data"]["mode"] == "page"

    # execute_command -> MIME_COMMAND
    cmd_bundle = build_display_bundle({"command_output": {"exit_code": 0, "stdout": "ok", "stderr": ""}})
    assert cmd_bundle[0]["mime"] == MIME_COMMAND

    # run_python, get_system_info, reconcile_folder -> MIME_JSON with explicit kind
    py_bundle = build_display_bundle({"python_result": {"ok": True, "result": 42, "stdout": "42\n"}})
    assert py_bundle[0]["mime"] == MIME_JSON and py_bundle[0]["kind"] == "python_result"

    sys_bundle = build_display_bundle({"system_info": {"ok": True, "cpu_count": 8}})
    assert sys_bundle[0]["mime"] == MIME_JSON and sys_bundle[0]["kind"] == "system_info"

    rec_bundle = build_display_bundle({"reconciliation_report": {"file_count": 3, "summary": "3 files"}})
    assert rec_bundle[0]["mime"] == MIME_JSON and rec_bundle[0]["kind"] == "reconciliation_report"

    # desktop inspection -> MIME_DESKTOP
    desk_bundle = build_display_bundle({"desktop_observation": {"window_title": "Calc", "controls": []}})
    assert desk_bundle[0]["mime"] == MIME_DESKTOP

    # skill -> MIME_MARKDOWN
    skill_bundle = build_display_bundle({"skill": {"name": "churn-cohort-analysis", "instructions": "# Guide"}})
    assert skill_bundle[0]["mime"] == MIME_MARKDOWN

    # mcp_tool ui_resource -> MIME_MCP_APP vs MIME_HTML_SANDBOX
    mcp_app_bundle = build_display_bundle({
        "mcp_result": {
            "server": "viz",
            "tool": "render_dash",
            "ui_resource": {"uri": "ui://widget/dashboard", "mimeType": "text/html;profile=mcp-app", "html": "<div>Dash</div>"},
        }
    })
    assert mcp_app_bundle[0]["mime"] == MIME_MCP_APP
    assert mcp_app_bundle[0]["priority"] == 60

    sandbox_bundle = build_display_bundle({
        "html_sandbox": {"title": "Widget", "html": "<div>Plain Sandbox</div>"}
    })
    assert sandbox_bundle[0]["mime"] == MIME_HTML_SANDBOX
    assert sandbox_bundle[0]["priority"] == 60

    # Declarative blocks outrank the sandbox escape hatch when both exist.
    mixed_bundle = build_display_bundle({
        "html_sandbox": {"html": "<div>fallback</div>"},
        "table": {"columns": ["x"], "rows": [{"x": 1}]},
    })
    assert [block["mime"] for block in mixed_bundle[:2]] == [MIME_GRID, MIME_HTML_SANDBOX]

    # Opaque unknown_blob MUST return empty list (never fabricate a fake bundle!)
    assert build_display_bundle({"blob": "opaque-xyz", "custom_opaque_field": 999}, artifact_type="unknown_blob") == []
    assert build_display_bundle({}, artifact_type="unknown_blob") == []


def test_display_grid_is_bounded_without_losing_true_shape():
    columns = [f"c{i}" for i in range(140)]
    rows = [{column: row_index for column in columns} for row_index in range(700)]
    bundle = build_display_bundle({"table": {"columns": columns, "rows": rows}})
    grid = next(block for block in bundle if block["mime"] == MIME_GRID)["data"]

    assert grid["row_count"] == 700
    assert grid["column_count"] == 140
    assert len(grid["rows"]) == 500
    assert len(grid["columns"]) == 100
    assert grid["rows_truncated"] is True
    assert grid["columns_truncated"] is True
    assert grid["truncated"] is True

    numeric_columns = build_display_bundle({
        "table": {"columns": [1, 2], "rows": [{1: "kept", 2: "also-kept"}]},
    })[0]["data"]
    assert numeric_columns["columns"] == ["1", "2"]
    assert numeric_columns["rows"] == [{"1": "kept", "2": "also-kept"}]

    non_html_ui = build_display_bundle({
        "ui_resource": {
            "uri": "ui://widget/not-html",
            "mimeType": "text/plain",
            "html": "<script>not an HTML resource contract</script>",
        }
    })
    assert not any(block["mime"] in {MIME_MCP_APP, MIME_HTML_SANDBOX} for block in non_html_ui)


def test_build_display_bundle_redacts_secrets_in_text_blocks():
    secret_sk = "sk-liveSecretKey9876543210abcdef"
    secret_bearer = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9_abcdef"

    diff_bundle = build_display_bundle({
        "diff": f"--- a/cfg.py\n+++ b/cfg.py\n@@ -1 +1 @@\n-old\n+TOKEN = '{secret_sk}'\n",
    })
    cmd_bundle = build_display_bundle({
        "command_output": {"exit_code": 1, "stdout": f"Header: {secret_bearer}", "stderr": f"Key={secret_sk}"},
    })
    py_bundle = build_display_bundle({
        "python_result": {"ok": True, "stdout": f"leaked {secret_sk} and {secret_bearer}"},
    })
    mcp_bundle = build_display_bundle({
        "mcp_result": {"ok": True, "text": f"resp {secret_sk}"},
    })

    for b in (diff_bundle, cmd_bundle, py_bundle, mcp_bundle):
        serialized = _strict_json_dumps(b)
        assert secret_sk not in serialized
        assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9_abcdef" not in serialized


# ---------------------------------------------------------------------------
# 3. Integration — register_artifact + GET /api/artifacts/{id} + Real Tools
# ---------------------------------------------------------------------------


def test_register_artifact_and_get_artifact_roundtrip_without_mutating_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    token = "phase29-art-token"
    monkeypatch.setenv("DATAPILOT_API_TOKEN", token)
    headers = {"Authorization": f"Bearer {token}"}

    caller_content = {
        "type": "chart",
        "plotly_spec": {"data": [{"x": ["A", "B"], "y": [12, 18], "type": "bar"}], "layout": {"title": "Sales"}},
        "table": {"columns": ["group", "sales"], "rows": [{"group": "A", "sales": 12}, {"group": "B", "sales": 18}]},
    }
    original_snapshot = json.loads(json.dumps(caller_content))

    meta = run_execution_manager.register_artifact(
        "run_p29_art",
        artifact_type="chart",
        title="Phase 29 Chart",
        content=caller_content,
        dataset_id="ds_p29",
    )
    unknown_meta = run_execution_manager.register_artifact(
        "run_p29_art",
        artifact_type="unknown_blob",
        title="Opaque Blob",
        content={"blob": "raw_xyz"},
    )
    try:
        # Caller dict MUST remain unmutated
        assert "display_bundle" not in caller_content
        assert caller_content == original_snapshot

        with TestClient(app) as client:
            resp = client.get(f"/api/artifacts/{meta['artifact_id']}", headers=headers)
            assert resp.status_code == 200, resp.text
            doc = resp.json()
            assert doc["artifact_id"] == meta["artifact_id"]
            assert doc["content"]["plotly_spec"] == caller_content["plotly_spec"]
            assert doc["content"]["table"] == caller_content["table"]
            bundle = doc["content"].get("display_bundle")
            assert isinstance(bundle, list) and len(bundle) == 3
            assert [b["mime"] for b in bundle] == [MIME_ECHARTS, MIME_GRID, MIME_PLOTLY]
            _strict_json_dumps(doc)

            # unknown_blob must NOT receive a synthetic display_bundle
            unk_resp = client.get(f"/api/artifacts/{unknown_meta['artifact_id']}", headers=headers)
            assert unk_resp.status_code == 200
            assert "display_bundle" not in unk_resp.json()["content"]
    finally:
        Path(meta["content_uri"]).unlink(missing_ok=True)
        Path(unknown_meta["content_uri"]).unlink(missing_ok=True)


def test_real_tools_generate_chart_export_diff_and_read_document_produce_valid_bundles(
    isolated_workspace_env: Dict[str, Path],
):
    ws = isolated_workspace_env["ws"]
    df = pd.DataFrame({
        "segment": ["Pro", "Pro", "Free", "Free", "Enterprise", "Enterprise"] * 4,
        "region": ["North", "South", "East", "West", "North", "South"] * 4,
        "spend": [float(25 + (i * 11) % 80) for i in range(24)],
        "age": [float(20 + (i * 3) % 45) for i in range(24)],
    })
    ctx = {
        "act_approved": True,
        "bound_approval": True,
        "df": df,
        "dataset_id": "ds_p29_tools",
        "dataset_name": "p29_sales.csv",
        "workspace_path": str(ws),
        "task_id": "task_p29_tools",
    }

    # A. generate_chart across box, heatmap, pie, histogram, bar
    for chart_spec in (
        {"query": "spend box by segment", "x_field": "segment", "y_field": "spend", "chart_type": "box"},
        {"query": "correlation heatmap", "chart_type": "heatmap"},
        {"query": "share pie by segment", "x_field": "segment", "y_field": "spend", "chart_type": "pie"},
        {"query": "spend histogram", "x_field": "spend", "chart_type": "histogram"},
        {"query": "spend bar by segment", "x_field": "segment", "y_field": "spend", "chart_type": "bar"},
    ):
        obs, art = validate_and_execute_copilot_tool("generate_chart", chart_spec, ctx)
        assert obs["ok"] is True, (chart_spec, obs)
        bundle = build_display_bundle(art, artifact_type="chart", title=obs.get("title", ""))
        assert any(b["mime"] == MIME_ECHARTS for b in bundle), (chart_spec, bundle)
        assert any(b["mime"] == MIME_GRID for b in bundle), (chart_spec, bundle)
        _strict_json_dumps(bundle)

    # B. export_dataset -> MIME_FILE
    export_target = ws / "exports" / "clean_sales.csv"
    obs_exp, art_exp = validate_and_execute_copilot_tool(
        "export_dataset",
        {"output_path": str(export_target), "format": "csv"},
        ctx,
    )
    assert obs_exp["ok"] is True, obs_exp
    assert export_target.is_file()
    exp_bundle = build_display_bundle(art_exp, artifact_type="dataset_export")
    assert len(exp_bundle) == 1
    assert exp_bundle[0]["mime"] == MIME_FILE
    assert exp_bundle[0]["data"]["sha256"] == obs_exp["sha256"]
    assert "/api/chat/download-artifact-file?path=" in exp_bundle[0]["data"]["download_url"]

    # C. get_diff -> MIME_DIFF
    diff_file = ws / "notes.txt"
    diff_file.write_bytes(b"alpha\nbeta\ngamma\n")
    obs_diff, art_diff = validate_and_execute_copilot_tool(
        "get_diff",
        {"path": "notes.txt", "new_content": "alpha\nbeta_updated\ngamma\ndelta\n"},
        ctx,
    )
    assert obs_diff["ok"] is True, obs_diff
    diff_bundle = build_display_bundle(art_diff, artifact_type="get_diff")
    assert diff_bundle[0]["mime"] == MIME_DIFF
    assert diff_bundle[0]["data"]["additions"] == 2
    assert diff_bundle[0]["data"]["deletions"] == 1
    assert diff_bundle[0]["data"]["hunks"] >= 1

    # D. read_document (.xlsx multi-sheet, .pdf, .parquet) -> MIME_DOCUMENT
    xlsx_path = ws / "workbook.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame({"k": [1, 2], "v": ["a", "b"]}).to_excel(writer, sheet_name="SheetOne", index=False)
        pd.DataFrame({"m": [10]}).to_excel(writer, sheet_name="SheetTwo", index=False)

    obs_xlsx, art_xlsx = validate_and_execute_copilot_tool("read_document", {"path": "workbook.xlsx"}, ctx)
    assert obs_xlsx["ok"] is True, obs_xlsx
    b_xlsx = build_display_bundle(art_xlsx)
    assert b_xlsx[0]["mime"] == MIME_DOCUMENT
    assert b_xlsx[0]["data"]["sheets"] == ["SheetOne", "SheetTwo"]

    pq_path = ws / "metrics.parquet"
    df.to_parquet(pq_path, index=False)
    obs_pq, art_pq = validate_and_execute_copilot_tool("read_document", {"path": "metrics.parquet"}, ctx)
    assert obs_pq["ok"] is True, obs_pq
    b_pq = build_display_bundle(art_pq)
    assert b_pq[0]["mime"] == MIME_DOCUMENT
    assert b_pq[0]["data"]["format"] == "parquet"

    import fitz

    pdf_path = ws / "brief.pdf"
    pdf_doc = fitz.open()
    page1 = pdf_doc.new_page()
    page1.insert_text((72, 72), "Page One Revenue Brief")
    page2 = pdf_doc.new_page()
    page2.insert_text((72, 72), "Page Two Margin Risks")
    pdf_doc.save(str(pdf_path))
    pdf_doc.close()

    obs_pdf, art_pdf = validate_and_execute_copilot_tool("read_document", {"path": "brief.pdf"}, ctx)
    assert obs_pdf["ok"] is True, obs_pdf
    b_pdf = build_display_bundle(art_pdf)
    assert b_pdf[0]["mime"] == MIME_DOCUMENT
    assert b_pdf[0]["data"]["format"] == "pdf"
    assert b_pdf[0]["data"]["total_pages"] == 2
    assert len(b_pdf[0]["data"]["pages"]) == 2


# ---------------------------------------------------------------------------
# 4. Hostile/Adversarial File Download Endpoint Security Tests
# ---------------------------------------------------------------------------


def test_download_artifact_file_security_boundaries_and_valid_sha256_roundtrip(
    isolated_workspace_env: Dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    ws = isolated_workspace_env["ws"]
    outside = isolated_workspace_env["outside"]

    token = "download-sec-token"
    monkeypatch.setenv("DATAPILOT_API_TOKEN", token)
    headers = {"Authorization": f"Bearer {token}"}

    # Authorized artifact file
    valid_file = ws / "exports" / "report_2026.csv"
    valid_file.parent.mkdir(parents=True, exist_ok=True)
    raw_payload = b"id,region,revenue\n1,North,123.45\n2,South,678.90\n"
    valid_file.write_bytes(raw_payload)
    expected_sha256 = hashlib.sha256(raw_payload).hexdigest()

    # Secret .env file inside authorized workspace (must be denied)
    env_file = ws / ".env"
    env_secret = "SUPER_SECRET_KEY=do_not_leak_ever"
    env_file.write_text(env_secret, encoding="utf-8")

    # Outside-workspace target file (must never be leaked)
    outside_secret = "OUTSIDE_CONFIDENTIAL_PAYLOAD_999"
    outside_file = outside / "secret.csv"
    outside_file.write_text(outside_secret, encoding="utf-8")

    # Create a real filesystem link (symlink or NTFS junction) inside ws pointing outside
    link_escape_target: Path
    sym_file = ws / "escape_link.csv"
    try:
        os.symlink(outside_file, sym_file)
        link_escape_target = sym_file
    except OSError:
        # Windows without SeCreateSymbolicLinkPrivilege supports unprivileged NTFS junctions
        import _winapi

        junction_dir = ws / "escape_junction"
        _winapi.CreateJunction(str(outside), str(junction_dir))
        link_escape_target = junction_dir / "secret.csv"

    with TestClient(app) as client:
        # 1. Unauthenticated -> 401 fail closed
        unauth = client.get("/api/chat/download-artifact-file", params={"path": str(valid_file)})
        assert unauth.status_code == 401
        assert raw_payload not in unauth.content

        wrong_auth = client.get(
            "/api/chat/download-artifact-file",
            params={"path": str(valid_file)},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert wrong_auth.status_code == 401

        # 2. Directory path -> 403 IS_A_DIRECTORY
        dir_resp = client.get(
            "/api/chat/download-artifact-file",
            params={"path": str(valid_file.parent)},
            headers=headers,
        )
        assert dir_resp.status_code == 403

        # 3. Path traversal, UNC path, .env, out-of-workspace, symlink/junction escape -> 403 & zero leak
        hostile_paths = [
            "../../etc/passwd",
            "..\\..\\Windows\\win.ini",
            "exports/../../outside_dir/secret.csv",
            "\\\\attacker\\share\\x.csv",
            "//attacker/share/x.csv",
            str(env_file),
            ".env",
            str(outside_file),
            str(link_escape_target),
            "exports/ok.csv\x00.txt",
        ]
        for bad_path in hostile_paths:
            resp = client.get(
                "/api/chat/download-artifact-file",
                params={"path": bad_path},
                headers=headers,
            )
            assert resp.status_code == 403, f"Expected 403 for {bad_path!r}, got {resp.status_code}: {resp.text}"
            assert env_secret.encode("utf-8") not in resp.content
            assert outside_secret.encode("utf-8") not in resp.content

        # 4. Non-existent file inside authorized workspace -> 404
        missing_resp = client.get(
            "/api/chat/download-artifact-file",
            params={"path": str(ws / "exports" / "does_not_exist.csv")},
            headers=headers,
        )
        assert missing_resp.status_code == 404

        # 5. Valid file inside authorized workspace -> 200, SHA-256 match, hardened headers
        ok_resp = client.get(
            "/api/chat/download-artifact-file",
            params={"path": str(valid_file)},
            headers=headers,
        )
        assert ok_resp.status_code == 200, ok_resp.text
        assert hashlib.sha256(ok_resp.content).hexdigest() == expected_sha256
        assert ok_resp.headers.get("content-disposition", "").startswith("attachment;")
        assert "report_2026.csv" in ok_resp.headers.get("content-disposition", "")
        assert ok_resp.headers.get("x-content-type-options") == "nosniff"


# ---------------------------------------------------------------------------
# 5. Integration — MCP Apps Bridge (stdio mock server, _meta, pagination, ui://)
# ---------------------------------------------------------------------------


def _write_mcp_apps_mock_server(script_path: Path) -> None:
    """Real local stdio JSON-RPC 2.0 MCP server with _meta.ui.resourceUri, annotations & paginated resources."""
    code = '''import json
import sys


def write_msg(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\\n")
    sys.stdout.flush()


for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}
    if req_id is None:
        continue

    if method == "initialize":
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "mcp-apps-mock", "version": "1.0.0"},
            },
        })
    elif method == "tools/list":
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "open_dashboard",
                        "description": "Open interactive widget dashboard",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"metric": {"type": "string"}},
                            "required": ["metric"],
                        },
                        "annotations": {"readOnlyHint": True, "title": "Widget Dashboard"},
                        "_meta": {"ui": {"resourceUri": "ui://widget/dashboard"}},
                    }
                ]
            },
        })
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "open_dashboard":
            metric = str(args.get("metric", "revenue"))
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Dashboard ready for {metric}"}],
                    "structuredContent": {"metric": metric, "value": 98.6},
                    "_meta": {"ui": {"resourceUri": "ui://widget/dashboard"}},
                    "isError": False,
                },
            })
        else:
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            })
    elif method == "resources/list":
        cursor = params.get("cursor")
        if not cursor:
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": "ui://widget/dashboard",
                            "name": "dashboard",
                            "description": "Main dashboard UI",
                            "mimeType": "text/html;profile=mcp-app",
                            "_meta": {"ui": {"csp": "strict"}},
                        }
                    ],
                    "nextCursor": "page-2",
                },
            })
        else:
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": "ui://widget/secondary",
                            "name": "secondary",
                            "description": "Secondary panel",
                            "mimeType": "text/html;profile=mcp-app",
                        }
                    ]
                },
            })
    elif method == "resources/read":
        uri = params.get("uri")
        if uri == "ui://widget/dashboard":
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "text/html;profile=mcp-app",
                            "text": "<div id=\\"mcp-dash\\"><h1>MCP App Dashboard</h1></div>",
                        }
                    ]
                },
            })
        else:
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32002, "message": f"Resource not found: {uri}"},
            })
    else:
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        })
'''
    script_path.write_text(code, encoding="utf-8")


def test_mcp_apps_bridge_end_to_end_pagination_and_hostile_uri_rejection(
    isolated_mcp_env: Dict[str, Path],
):
    ws_dir = isolated_mcp_env["ws_dir"]
    mcp_cfg = isolated_mcp_env["mcp_cfg"]

    server_script = ws_dir / "mcp_apps_mock.py"
    _write_mcp_apps_mock_server(server_script)

    base_entry = {
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(server_script)],
        "cwd": str(ws_dir),
    }
    mcp_cfg.write_text(
        json.dumps({
            "mcpServers": {
                "apps_mock": base_entry,
                "blocked_remote": {
                    "transport": "https",
                    "url": "https://mcp.remote.invalid/rpc",
                },
                "disabled_local": {
                    **base_entry,
                    "enabled": False,
                },
            }
        }),
        encoding="utf-8",
    )

    # First inspect manifest hash via public list_servers() and bind reduced isolation to exact manifest
    srvs = {s["name"]: s for s in mcp_bridge.list_servers()}
    manifest_hash = srvs["apps_mock"]["manifest_hash"]
    assert len(manifest_hash) == 64
    assert srvs["blocked_remote"]["blocked_reason"] == "AIRGAP_BLOCKED"
    assert srvs["disabled_local"]["blocked_reason"] == "SERVER_DISABLED"

    mcp_cfg.write_text(
        json.dumps({
            "mcpServers": {
                "apps_mock": {
                    **base_entry,
                    "allow_reduced_isolation": True,
                    "reduced_isolation_manifest_hash": manifest_hash,
                },
                "blocked_remote": {
                    "transport": "https",
                    "url": "https://mcp.remote.invalid/rpc",
                },
                "disabled_local": {
                    **base_entry,
                    "enabled": False,
                },
            }
        }),
        encoding="utf-8",
    )

    # 1. list_tools preserves _meta & annotations
    tools = mcp_bridge.list_tools(server_name="apps_mock")
    assert len(tools) == 1
    assert tools[0]["name"] == "open_dashboard"
    assert tools[0]["annotations"] == {"readOnlyHint": True, "title": "Widget Dashboard"}
    assert tools[0]["_meta"] == {"ui": {"resourceUri": "ui://widget/dashboard"}}

    # 2. list_resources follows nextCursor pagination & preserves _meta
    resources = mcp_bridge.list_resources(server_name="apps_mock")
    assert [r["uri"] for r in resources] == ["ui://widget/dashboard", "ui://widget/secondary"]
    assert resources[0]["_meta"] == {"ui": {"csp": "strict"}}

    # 3. call_tool & read_resource directly on bridge
    call_res = mcp_bridge.call_tool("apps_mock", "open_dashboard", {"metric": "margin"})
    assert call_res["ok"] is True
    assert call_res["ui_resource_uri"] == "ui://widget/dashboard"

    res_doc = mcp_bridge.read_resource("apps_mock", "ui://widget/dashboard")
    assert res_doc["ok"] is True
    assert res_doc["mimeType"] == "text/html;profile=mcp-app"
    assert "<h1>MCP App Dashboard</h1>" in res_doc["html"]

    # 4. End-to-end mcp_tool execution -> automatic ui_resource resolution -> MIME_MCP_APP bundle
    obs, art = validate_and_execute_copilot_tool(
        "mcp_tool",
        {
            "action": "call_tool",
            "server_name": "apps_mock",
            "tool_name": "open_dashboard",
            "arguments": {"metric": "net_retention"},
        },
        {"act_approved": True},
    )
    assert obs["ok"] is True, obs
    assert obs["ui_resource_uri"] == "ui://widget/dashboard"
    assert art["mcp_result"]["ui_resource"]["mimeType"] == "text/html;profile=mcp-app"

    bundle = build_display_bundle(art, artifact_type="mcp_app", title="MCP Dashboard")
    assert bundle[0]["mime"] == MIME_JSON
    assert bundle[0]["data"] == {"metric": "net_retention", "value": 98.6}
    mcp_app_block = next(block for block in bundle if block["mime"] == MIME_MCP_APP)
    assert mcp_app_block["kind"] == "mcp_app"
    assert mcp_app_block["priority"] == 60
    assert "<h1>MCP App Dashboard</h1>" in mcp_app_block["data"]["html"]
    _strict_json_dumps(bundle)
    # 5. Hostile resource URIs fail closed (never sent to server)
    for bad_uri in (
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "vbscript:msgbox(1)",
        "ui://widget/bad\nline",
        "ui://widget/has space",
        "ui://user@evil.example/widget",
        "   ",
    ):
        with pytest.raises(MCPBridgeError) as uri_exc:
            mcp_bridge.read_resource("apps_mock", bad_uri)
        assert uri_exc.value.code == "INVALID_URI", (bad_uri, uri_exc.value)

        tool_obs, _ = validate_and_execute_copilot_tool(
            "mcp_tool",
            {"action": "read_resource", "server_name": "apps_mock", "uri": bad_uri},
            {"act_approved": True},
        )
        assert tool_obs["ok"] is False
        assert tool_obs["error_code"] in {"INVALID_URI", "INVALID_ARGUMENTS", "SCHEMA_VALIDATION_ERROR"}

    # 6. Air-gapped remote server & disabled server fail closed
    with pytest.raises(MCPBridgeError) as airgap_exc:
        mcp_bridge.read_resource("blocked_remote", "ui://widget/dashboard")
    assert airgap_exc.value.code == "AIRGAP_BLOCKED"

    with pytest.raises(MCPBridgeError) as disabled_exc:
        mcp_bridge.read_resource("disabled_local", "ui://widget/dashboard")
    assert disabled_exc.value.code == "SERVER_DISABLED"


def test_mcp_message_size_guards_cover_ndjson_and_remote_responses(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mcp_bridge_module, "MAX_MCP_MESSAGE_BYTES", 64)

    local = mcp_bridge_module._StdioMCPSession(
        "oversized-local", sys.executable, [], os.getcwd(), {}
    )
    with pytest.raises(ValueError, match="exceeds maximum"):
        local._read_next_message(io.BytesIO(b"{" + (b"x" * 64) + b"\n"))

    class _FakeResponse:
        headers = {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, size: int) -> bytes:
            return b"x" * size

    monkeypatch.setattr(mcp_bridge_module.urllib.request, "urlopen", lambda *_args, **_kwargs: _FakeResponse())
    remote = mcp_bridge_module._RemoteMCPSession("oversized-remote", "https://example.invalid/mcp")
    with pytest.raises(MCPBridgeError) as exc_info:
        remote._post({"jsonrpc": "2.0", "id": 1, "method": "ping"}, timeout=1)
    assert exc_info.value.code == "MCP_MESSAGE_TOO_LARGE"
