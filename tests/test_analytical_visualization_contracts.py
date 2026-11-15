"""
DataPilot OS — Analytical Visualization Contracts Test Suite
============================================================
Comprehensive test suite verifying Scenarios A through I for dynamic,
LLM-driven analytical visualizations in Agent Studio.

Scenarios Covered:
- Scenario A: Categorical comparison (Bar chart)
- Scenario B: Time series trend (Line chart, chronologically ordered)
- Scenario C: Continuous numeric relationship (Scatter plot)
- Scenario D: Dynamic dataset generalization (unfamiliar schema, zero hardcoding)
- Scenario E: Text-only query (no visualization generated, returns None)
- Scenario F: Deterministic validation & malformed spec rejection
- Scenario G: Empty / insufficient data handling (honest limitation)
- Scenario H: Model availability & fail-closed error boundaries
- Scenario I: Security & provenance tracking (path containment & metadata)
"""

import os
import tempfile
import pandas as pd
import pytest

from backend.agent import tools, security
from backend.agent.permissions import workspace_registry, enforce_operation_permission, AgentAction, PermissionDeniedError
from backend.agent.visualization import (
    ChartType,
    DataSeries,
    VisualizationSpec,
    build_visualization_spec,
    has_visual_intent,
    validate_visualization_spec,
)
from backend.agent.planner import generate_task_plan, PlannerError
from backend.agent.config import agent_config


@pytest.fixture
def disposable_workspace(tmp_path):
    ws = tmp_path / "viz_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    ws_str = str(ws)
    workspace_registry.authorize_workspace(ws_str)
    workspace_registry.set_active_workspace(ws_str)
    yield ws_str
    workspace_registry.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Scenario A: Categorical Comparison (Bar Chart)
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_a_categorical_bar_chart(disposable_workspace):
    """Scenario A: Natural language categorical comparison generates a typed Bar Chart."""
    csv_path = os.path.join(disposable_workspace, "regional_sales.csv")
    df = pd.DataFrame({
        "region": ["North", "South", "East", "West"],
        "sales": [1200.0, 850.0, 1400.0, 1100.0],
        "returns": [50.0, 30.0, 60.0, 40.0],
    })
    df.to_csv(csv_path, index=False)

    res = tools.analyze_dataset(
        path=csv_path,
        operation="summary",
        query="Plot sales by region",
    )
    assert res.success is True
    analytical = res.output.get("analytical_result")
    assert analytical is not None

    viz = analytical.get("visualization")
    assert viz is not None, "Expected visualization spec in analytical result"
    assert viz["schema_version"] == "1.0"
    assert viz["chart_type"] in ("bar", "line") or viz["chart_type"] == ChartType.BAR
    assert viz["is_valid"] is True
    assert len(viz["validation_errors"]) == 0
    assert viz["x_field"] == "region"
    assert viz["x_values"] == ["North", "South", "East", "West"]

    # Verify series
    assert len(viz["series"]) >= 1
    sales_series = [s for s in viz["series"] if s["name"] == "sales"][0]
    assert sales_series["y_values"] == [1200.0, 850.0, 1400.0, 1100.0]

    # Verify Plotly spec compatibility with InteractiveChart.jsx
    plotly_spec = viz["plotly_spec"]
    assert "data" in plotly_spec and len(plotly_spec["data"]) >= 1
    t0 = plotly_spec["data"][0]
    assert t0["type"] == "bar"
    assert t0["x"] == ["North", "South", "East", "West"]
    assert t0["y"] == [1200.0, 850.0, 1400.0, 1100.0]
    assert "layout" in plotly_spec


# ─────────────────────────────────────────────────────────────────────────────
# Scenario B: Time Series Trend (Line Chart, Chronologically Ordered)
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_b_time_series_line_chart_chronologically_ordered(disposable_workspace):
    """Scenario B: Time series queries generate a Line chart that is strictly ordered chronologically."""
    csv_path = os.path.join(disposable_workspace, "monthly_performance.csv")
    # Provide data in UNSORTED order to test chronological ordering
    df = pd.DataFrame({
        "month": ["2026-04", "2026-01", "2026-03", "2026-02"],
        "revenue": [45000.0, 12000.0, 32000.0, 21000.0],
    })
    df.to_csv(csv_path, index=False)

    res = tools.analyze_dataset(
        path=csv_path,
        operation="summary",
        query="Show the monthly revenue trend",
    )
    assert res.success is True
    analytical = res.output.get("analytical_result")
    assert analytical is not None

    viz = analytical.get("visualization")
    assert viz is not None
    assert viz["chart_type"] == "line" or viz["chart_type"] == ChartType.LINE
    assert viz["is_valid"] is True

    # Critical invariant: must be chronologically ordered (2026-01, 2026-02, 2026-03, 2026-04)
    expected_months = ["2026-01", "2026-02", "2026-03", "2026-04"]
    expected_revenue = [12000.0, 21000.0, 32000.0, 45000.0]
    assert viz["x_values"] == expected_months
    assert viz["series"][0]["y_values"] == expected_revenue

    # Verify Plotly spec has scatter with lines for InteractiveChart.jsx
    plotly_spec = viz["plotly_spec"]
    t0 = plotly_spec["data"][0]
    assert t0["type"] == "scatter"
    assert "lines" in t0.get("mode", "")
    assert t0["x"] == expected_months
    assert t0["y"] == expected_revenue


# ─────────────────────────────────────────────────────────────────────────────
# Scenario C: Continuous Numeric Relationship (Scatter Plot)
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_c_continuous_numeric_scatter_plot(disposable_workspace):
    """Scenario C: Two continuous variables generate a Scatter Plot."""
    csv_path = os.path.join(disposable_workspace, "marketing_data.csv")
    df = pd.DataFrame({
        "ad_spend": [1000.0, 2500.0, 4000.0, 5500.0, 7000.0],
        "sales": [5000.0, 11500.0, 19000.0, 24500.0, 31000.0],
    })
    df.to_csv(csv_path, index=False)

    res = tools.analyze_dataset(
        path=csv_path,
        operation="summary",
        query="Visualize the relationship between ad_spend and sales",
    )
    assert res.success is True
    analytical = res.output.get("analytical_result")
    assert analytical is not None

    viz = analytical.get("visualization")
    assert viz is not None
    assert viz["chart_type"] == "scatter" or viz["chart_type"] == ChartType.SCATTER
    assert viz["is_valid"] is True

    plotly_spec = viz["plotly_spec"]
    t0 = plotly_spec["data"][0]
    assert t0["type"] == "scatter"
    assert t0.get("mode") == "markers"
    assert len(t0["x"]) == 5
    assert len(t0["y"]) == 5


# ─────────────────────────────────────────────────────────────────────────────
# Scenario D: Dynamic Dataset Generalization (Unfamiliar Schema, Zero Hardcoding)
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_d_dynamic_dataset_generalization(disposable_workspace):
    """Scenario D: Dynamic schema discovery operates with zero hardcoded column names."""
    csv_path = os.path.join(disposable_workspace, "iot_telemetry.csv")
    # Novel columns never seen before in any other test
    df = pd.DataFrame({
        "sensor_uuid": ["SN-A1", "SN-B2", "SN-C3", "SN-D4"],
        "ambient_temp_celsius": [21.4, 28.7, 19.1, 33.2],
        "vibration_frequency_hz": [120.5, 145.0, 112.3, 180.2],
    })
    df.to_csv(csv_path, index=False)

    res = tools.analyze_dataset(
        path=csv_path,
        operation="summary",
        query="Plot ambient_temp_celsius by sensor_uuid",
    )
    assert res.success is True
    analytical = res.output.get("analytical_result")
    assert analytical is not None

    viz = analytical.get("visualization")
    assert viz is not None
    assert viz["is_valid"] is True
    assert viz["chart_type"] in ("bar", "line")
    assert viz["x_field"] == "sensor_uuid"
    assert viz["x_values"] == ["SN-A1", "SN-B2", "SN-C3", "SN-D4"]
    assert viz["series"][0]["name"] == "ambient_temp_celsius"
    assert viz["series"][0]["y_values"] == [21.4, 28.7, 19.1, 33.2]


# ─────────────────────────────────────────────────────────────────────────────
# Scenario E: Text-Only Query (No Visualization Generated)
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_e_text_only_query_returns_no_visualization(disposable_workspace):
    """Scenario E: Text-only questions without visual intent return visualization is None."""
    csv_path = os.path.join(disposable_workspace, "inventory.csv")
    df = pd.DataFrame({
        "item_name": ["Widget A", "Widget B", "Widget C"],
        "stock_count": [45, 12, 88],
    })
    df.to_csv(csv_path, index=False)

    text_queries = [
        "What is the average stock count?",
        "Summarize this inventory dataset",
        "Find items with stock count under 20",
    ]

    for q in text_queries:
        assert has_visual_intent(q) is False, f"Expected no visual intent for: {q}"
        res = tools.analyze_dataset(
            path=csv_path,
            operation="summary",
            query=q,
        )
        assert res.success is True
        analytical = res.output.get("analytical_result")
        if analytical:
            assert analytical.get("visualization") is None, f"Spurious chart generated for text query: {q}"


# ─────────────────────────────────────────────────────────────────────────────
# Scenario F: Deterministic Validation & Malformed Spec Rejection
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_f_deterministic_validation_rejects_malformed_specs():
    """Scenario F: Corrupted or mismatched specifications fail deterministic validation safely."""
    # 1. Series length mismatch
    spec_mismatch = VisualizationSpec(
        chart_type=ChartType.BAR,
        title="Invalid Series Length",
        x_field="category",
        x_label="category",
        x_values=["A", "B", "C"],
        series=[DataSeries(name="val", y_field="val", y_values=[10.0, 20.0])],  # 2 values vs 3 x_values
        plotly_spec={"data": [{"type": "bar", "x": ["A", "B", "C"], "y": [10.0, 20.0]}]},
    )
    is_valid, errors = validate_visualization_spec(spec_mismatch)
    assert is_valid is False
    assert any("does not match x_values length" in err for err in errors)

    # 2. Non-numeric / NaN values
    spec_nan = VisualizationSpec(
        chart_type=ChartType.BAR,
        title="NaN Values",
        x_field="category",
        x_label="category",
        x_values=["A", "B"],
        series=[DataSeries(name="val", y_field="val", y_values=[10.0, float("nan")])],
        plotly_spec={"data": [{"type": "bar", "x": ["A", "B"], "y": [10.0, None]}]},
    )
    is_valid_nan, errors_nan = validate_visualization_spec(spec_nan)
    assert is_valid_nan is False
    assert any("contains NaN or infinite" in err for err in errors_nan)

    # 3. Missing Plotly data traces
    spec_no_data = VisualizationSpec(
        chart_type=ChartType.LINE,
        title="No Data",
        x_field="x",
        x_label="x",
        x_values=["1"],
        series=[DataSeries(name="y", y_field="y", y_values=[1.0])],
        plotly_spec={"layout": {"title": "Missing Data"}},
    )
    is_valid_nd, errors_nd = validate_visualization_spec(spec_no_data)
    assert is_valid_nd is False
    assert any("missing valid 'data' list" in err for err in errors_nd)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario G: Empty / Insufficient Data Handling
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_g_empty_dataset_insufficient_data(disposable_workspace):
    """Scenario G: 0-row datasets report honest insufficient-data status without unhandled errors."""
    csv_path = os.path.join(disposable_workspace, "empty_dataset.csv")
    df = pd.DataFrame(columns=["category", "metric_value"])
    df.to_csv(csv_path, index=False)

    res = tools.analyze_dataset(
        path=csv_path,
        operation="summary",
        query="Plot metric_value by category",
    )
    assert res.success is True
    analytical = res.output.get("analytical_result")
    assert analytical is not None

    viz = analytical.get("visualization")
    assert viz is not None
    assert viz["is_valid"] is False
    assert any("Insufficient data" in err for err in viz["validation_errors"])


# ─────────────────────────────────────────────────────────────────────────────
# Scenario H: Model Availability & Fail-Closed Error Boundaries
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_h_model_unavailable_fails_closed(disposable_workspace, monkeypatch):
    """Scenario H: When the configured model is unavailable, the planner fails closed without silent fallback."""
    from backend.intelligence.ollama_service import ollama_service, OllamaReadinessStatus

    # Simulate model unavailability
    monkeypatch.setattr(ollama_service, "verify_ready", lambda: OllamaReadinessStatus(
        ready=False,
        ollama_url="http://localhost:11434",
        model="qwen2.5:3b-instruct",
        model_available=False,
        error_code="OLLAMA_SERVICE_UNAVAILABLE",
        error_message="Ollama server connection refused at http://localhost:11434"
    ))

    with pytest.raises(PlannerError) as exc_info:
        generate_task_plan(
            user_prompt="Plot sales by region in store_metrics.csv",
            workspace_path=disposable_workspace,
        )

    err = exc_info.value
    assert err.code in ("CONFIGURED_MODEL_UNAVAILABLE", "OLLAMA_SERVICE_UNAVAILABLE")
    assert "Start" in err.required_action or "ollama" in err.required_action.lower() or "ollama" in err.message.lower()


# ─────────────────────────────────────────────────────────────────────────────
# Scenario I: Security & Provenance Tracking
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_i_security_and_provenance_tracking(disposable_workspace):
    """Scenario I: Verifies fail-closed path containment and comprehensive provenance metadata."""
    csv_path = os.path.join(disposable_workspace, "secured_sales.csv")
    df = pd.DataFrame({"dept": ["HR", "Eng", "Sales"], "budget": [100.0, 500.0, 300.0]})
    df.to_csv(csv_path, index=False)

    # 1. Authorized access succeeds and includes full provenance
    res = tools.analyze_dataset(
        path=csv_path,
        operation="summary",
        query="Plot budget by dept",
    )
    assert res.success is True
    viz = res.output["analytical_result"]["visualization"]
    assert viz is not None
    prov = viz["provenance"]
    assert prov["source_dataset"] == csv_path
    assert prov["dataset_id"] == res.output["dataset_id"]
    assert prov["row_count"] == 3
    assert prov["query"] == "Plot budget by dept"
    assert "generated_at" in prov

    # 2. Unauthorized / directory traversal path fails closed immediately with error code
    res_bad = tools.analyze_dataset(
        path="../../../etc/passwd",
        operation="summary",
        query="Plot passwords",
    )
    assert res_bad.success is False
    assert res_bad.error_code in ("PERMISSION_DENIED", "PATH_NOT_FOUND", "SECURITY_CONTAINMENT_BREACH", "SECURITY_VIOLATION", "PATH_NOT_AUTHORIZED")
