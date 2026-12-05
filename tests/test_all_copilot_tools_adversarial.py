"""
Black-Box Adversarial Execution Sweep across ALL DataPilot Copilot Tools.
Verifies:
1. Universal Schema-Grounded Column Resolution (_resolve_column_name / _resolve_columns_exist)
   across exact, case-insensitive, and underscored/lowercased canonical names (e.g. "event_hour" ->
   "Event Hour", "measure_mg_dl" -> "Measure (mg/dL)"), and fail-closed rejection on missing or
   ambiguous columns.
2. End-to-end execution of ALL core & analytical tools via validate_and_execute_copilot_tool on a
   messy multi-domain DataFrame with spaced/symbol columns, DD/MM/YYYY dates starting with day<=12
   (exercising pandas 3.0.3 date parsing edge cases), missing values, outliers, and PII emails.
3. Hostile & adversarial inputs (SQL injection, catalog exfiltration, empty queries, invalid chart
   types, schema violations, ambiguous columns, bad filter operators/values, missing dataset).
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from backend.agent.copilot_tools import (
    COPILOT_TOOL_CATALOG,
    CopilotToolCatalog,
    CopilotToolContext,
    _resolve_column_name,
    _resolve_columns_exist,
    build_ollama_tool_schemas,
    compact_observation_json,
    validate_and_execute_copilot_tool,
)
from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.core.run_events import dataset_version_manager


def _make_messy_multidomain_df(n_rows: int = 36) -> pd.DataFrame:
    """Build a synthetic messy dataset with spaced/symbol columns, DD/MM/YYYY dates, nulls, outliers, and PII."""
    rng = np.random.default_rng(2025)
    start = date(2025, 3, 1)  # Starts 01/03/2025 so naive MM/DD inference fails on 15/03/2025!
    tiers = ["Gold", "Silver", "Bronze"]

    dates = [(start + timedelta(days=i)).strftime("%d/%m/%Y") for i in range(n_rows)]
    assert "15/03/2025" in dates

    hours = [i % 24 for i in range(n_rows)]
    customer_tiers = [tiers[i % len(tiers)] for i in range(n_rows)]
    unit_prices = [round(45.0 + 2.5 * i + float(rng.normal(0, 3.0)), 2) for i in range(n_rows)]
    measures = [round(110.0 + 1.8 * i + float(rng.normal(0, 5.0)), 2) for i in range(n_rows)]
    baseline_scores = [round(60.0 + 0.9 * (i % 7) + float(rng.normal(0, 2.0)), 2) for i in range(n_rows)]
    outcome_flag = [int((i + int(rng.integers(0, 2))) % 2) for i in range(n_rows)]
    emails = [f"client{i}@acme-corp.example" for i in range(n_rows)]
    region_codes = ["North", "South", "North", "West"][0:4] * (n_rows // 4)
    region_codes = (region_codes + ["North"] * n_rows)[:n_rows]

    # Inject MAR/MCAR nulls and extreme numeric outliers
    for idx in (2, 11, 23):
        if idx < n_rows:
            unit_prices[idx] = np.nan
    for idx in (5, 17):
        if idx < n_rows:
            measures[idx] = np.nan
    if 15 < n_rows:
        unit_prices[15] = 9999.99
    if 18 < n_rows:
        measures[18] = 2500.50

    return pd.DataFrame({
        "Event Date": dates,
        "Event Hour": hours,
        "Customer Tier": customer_tiers,
        "Region Code": region_codes,
        "Unit Price ($)": unit_prices,
        "Measure (mg/dL)": measures,
        "Baseline Score": baseline_scores,
        "Outcome Flag": outcome_flag,
        "Contact Email": emails,
    })


def _ctx(df: pd.DataFrame, ds_id: str = "adv_sweep_ds") -> Dict[str, Any]:
    return {
        "act_approved": True,
        "df": df.copy(),
        "dataset_id": ds_id,
        "dataset_name": "synthetic_ops_clinical.csv",
        "task_id": f"task_{ds_id}",
    }


def test_universal_column_resolver_precedence_and_ambiguity():
    df = pd.DataFrame({
        "Event Hour": [1, 2],
        "Measure (mg/dL)": [95.0, 102.0],
        "Change ($)": [5.0, -2.0],
        "Change (%)": [10.0, -4.0],
        "Col A": [1, 2],
        "Col_A": [3, 4],
        "Dup Case": [5, 6],
        "DUP CASE": [7, 8],
        "???": [9, 10],
    })

    # 1. Exact match wins even when canonical keys overlap
    assert _resolve_column_name(df, "Col A") == "Col A"
    assert _resolve_column_name(df, "Col_A") == "Col_A"
    assert _resolve_column_name(df, "Change ($)") == "Change ($)"

    # 2. Case-insensitive unique match wins even when another column shares _canon_col_key
    assert _resolve_column_name(df, "change ($)") == "Change ($)"
    assert _resolve_column_name(df, "CHANGE (%)") == "Change (%)"

    # 3. Canonical key unique match resolves underscored/lowercased forms
    assert _resolve_column_name(df, "event_hour") == "Event Hour"
    assert _resolve_column_name(df, "measure_mg_dl") == "Measure (mg/dL)"

    # 4. Ambiguous case-insensitive / canonical matches and unknown/empty inputs fail closed
    assert _resolve_column_name(df, "dup case") is None
    assert _resolve_column_name(df, "cola") is None
    assert _resolve_column_name(df, "col-a") is None
    assert _resolve_column_name(df, "nonexistent_col") is None
    assert _resolve_column_name(df, "") is None
    assert _resolve_column_name(df, "   ") is None
    assert _resolve_column_name(df, "!!!") is None  # empty canonical key must never match "???"

    resolved_map, err = _resolve_columns_exist(df, ["event_hour", "measure_mg_dl", None])
    assert err is None
    assert resolved_map == {
        "event_hour": "Event Hour",
        "measure_mg_dl": "Measure (mg/dL)",
    }

    bad_map, bad_err = _resolve_columns_exist(df, ["event_hour", "cola"])
    assert bad_map == {}
    assert bad_err is not None
    assert "Available columns:" in bad_err


def test_all_copilot_tools_end_to_end_with_canonical_column_resolution():
    base_df = _make_messy_multidomain_df(36)
    ds_id = "adv_all_tools_e2e"
    dataset_registry.register(
        ds_id,
        DatasetEntry(
            dataset_id=ds_id,
            name="synthetic_ops_clinical.csv",
            file_path="synthetic_ops_clinical.csv",
            format="csv",
            row_count=len(base_df),
            column_count=len(base_df.columns),
            knowledge_model={"columns": list(base_df.columns)},
            loaded_at=datetime.now(timezone.utc).isoformat(),
            file_hash=f"hash_{ds_id}",
        ),
    )
    dataset_registry._dataframes_cache[ds_id] = base_df.copy(deep=True)
    dataset_registry.set_active(ds_id)
    dataset_version_manager._histories.pop(ds_id, None)
    dataset_version_manager.ensure_baseline(ds_id, base_df, dataset_name="synthetic_ops_clinical.csv")
    try:
        ctx = _ctx(base_df, ds_id=ds_id)

        # 1. profile_dataset
        obs, art = validate_and_execute_copilot_tool("profile_dataset", {}, ctx)
        assert obs["ok"] is True, obs
        assert obs["row_count"] == 36
        assert obs["column_count"] == 9
        assert art["table"] is not None

        # 2. query_sql (with underscored columns + DD/MM/YYYY date parsing)
        obs, art = validate_and_execute_copilot_tool(
            "query_sql",
            {
                "query": (
                    "SELECT customer_tier, COUNT(*) AS n, AVG(unit_price) AS avg_price, "
                    "DATE_FORMAT(event_date, 'YYYY-MM-DD') AS iso_day "
                    "FROM active_dataset GROUP BY customer_tier, iso_day ORDER BY iso_day LIMIT 10"
                )
            },
            ctx,
        )
        assert obs["ok"] is True, obs
        assert obs["row_count"] == 10
        assert obs["sample_rows"][0]["iso_day"].startswith("2025-03-")

        # 3. aggregate_or_group (underscored/lowercased column names + pie->bar alias)
        obs, art = validate_and_execute_copilot_tool(
            "aggregate_or_group",
            {
                "group_by": ["customer_tier"],
                "metric": "measure_mg_dl",
                "aggregation": "avg",
                "chart_type": "pie",
                "limit": 5,
            },
            ctx,
        )
        assert obs["ok"] is True, obs
        assert obs["row_count"] == 3
        assert art["plotly_spec"]["data"][0]["type"] == "bar"

        # 4. filter_and_sort (underscored columns + operator alias)
        obs, art = validate_and_execute_copilot_tool(
            "filter_and_sort",
            {
                "filters": [{"column": "unit_price", "operator": "gt", "value": 60.0}],
                "sort_by": "event_hour",
                "order": "asc",
                "limit": 10,
            },
            ctx,
        )
        assert obs["ok"] is True, obs
        assert 1 <= obs["row_count"] <= 10
        assert "Event Hour" in obs["columns"]

        # 5. diagnose_missingness (diagnose only, then diagnose_and_impute with group_median alias)
        obs, art = validate_and_execute_copilot_tool(
            "diagnose_missingness",
            {
                "columns": ["unit_price", "measure_mg_dl"],
                "covariate_cols": ["customer_tier", "event_hour"],
                "action": "diagnose",
            },
            ctx,
        )
        assert obs["ok"] is True, obs
        assert obs["imputed"] is False

        obs, art = validate_and_execute_copilot_tool(
            "diagnose_missingness",
            {
                "columns": ["unit_price", "measure_mg_dl"],
                "covariate_cols": ["customer_tier"],
                "action": "diagnose_and_impute",
                "impute": True,
                "impute_method": "group_median",
                "group_by_col": "customer_tier",
                "preserve_indicators": True,
            },
            ctx,
        )
        assert obs["ok"] is True, obs
        assert obs["imputed"] is True
        assert ctx["df"]["Unit Price ($)"].isna().sum() == 0
        assert ctx["df"]["Measure (mg/dL)"].isna().sum() == 0

        # 6. clean_nulls (clip_iqr with omitted columns & impute_median on fresh df)
        obs, _ = validate_and_execute_copilot_tool(
            "clean_nulls",
            {"method": "clip_iqr"},
            ctx,
        )
        assert obs["ok"] is True, obs
        assert float(ctx["df"]["Unit Price ($)"].max()) < 9999.99

        clean_ctx = _ctx(base_df, ds_id="adv_clean_omitted")
        obs_imp, _ = validate_and_execute_copilot_tool(
            "clean_nulls",
            {"method": "impute_median"},
            clean_ctx,
        )
        assert obs_imp["ok"] is True, obs_imp
        assert clean_ctx["df"]["Unit Price ($)"].isna().sum() == 0

        obs_scoped, _ = validate_and_execute_copilot_tool(
            "clean_nulls",
            {"method": "impute_mean", "columns": ["measure_mg_dl"]},
            _ctx(base_df, ds_id="adv_clean_scoped"),
        )
        assert obs_scoped["ok"] is True, obs_scoped

        # 7. transform_features (standardize, create_lag, create_rolling, create_difference, create_calendar_features)
        tf_ctx = _ctx(ctx["df"], ds_id="adv_transform")
        obs_std, _ = validate_and_execute_copilot_tool(
            "transform_features",
            {"method": "standardize", "columns": ["measure_mg_dl"]},
            tf_ctx,
        )
        assert obs_std["ok"] is True, obs_std

        obs_lag, _ = validate_and_execute_copilot_tool(
            "transform_features",
            {"method": "create_lag", "columns": ["unit_price"], "window": 2, "time_column": "event_date"},
            tf_ctx,
        )
        assert obs_lag["ok"] is True, obs_lag
        assert "Unit Price ($)__lag_2" in obs_lag["columns"]

        obs_roll, _ = validate_and_execute_copilot_tool(
            "transform_features",
            {"method": "create_rolling", "columns": ["unit_price"], "window": 3, "time_column": "event_date"},
            tf_ctx,
        )
        assert obs_roll["ok"] is True, obs_roll
        assert "Unit Price ($)__roll_mean_3" in obs_roll["columns"]

        obs_diff, _ = validate_and_execute_copilot_tool(
            "transform_features",
            {"method": "create_difference", "columns": ["baseline_score"], "window": 1, "time_column": "event_date"},
            tf_ctx,
        )
        assert obs_diff["ok"] is True, obs_diff
        assert "Baseline Score__diff_1" in obs_diff["columns"]

        obs_cal, _ = validate_and_execute_copilot_tool(
            "transform_features",
            {"method": "create_calendar_features", "columns": ["event_date"], "time_column": "event_date"},
            tf_ctx,
        )
        assert obs_cal["ok"] is True, obs_cal
        assert "Event Date__day" in obs_cal["columns"]

        # 8. run_statistical_analysis across all core analytical sub-types
        stat_ctx = _ctx(ctx["df"], ds_id=ds_id)
        for a_type, extra_args in [
            ("eda_data", {"columns": ["event_hour", "measure_mg_dl"]}),
            ("correlate_data", {"columns": ["unit_price", "measure_mg_dl", "baseline_score"], "method": "pearson"}),
            ("correlate_data", {"columns": ["unit_price", "measure_mg_dl"], "method": "spearman", "chart_type": "scatter"}),
            ("statistical_test", {"columns": ["unit_price", "measure_mg_dl"], "method": "ttest"}),
            ("statistical_test", {"columns": ["measure_mg_dl", "customer_tier"], "method": "anova"}),
            ("statistical_test", {"columns": ["customer_tier", "region_code"], "method": "chi2"}),
            ("statistical_test", {"columns": ["unit_price", "baseline_score"], "method": "mannwhitney"}),
            ("statistical_test", {"target_column": "measure_mg_dl", "time_column": "event_date", "method": "stationarity"}),
            ("detect_anomalies", {"columns": ["unit_price", "measure_mg_dl"]}),
            ("detect_anomalies", {"columns": ["unit_price"], "method": "zscore", "sensitivity": 2.0}),
            ("detect_anomalies", {"columns": ["unit_price", "measure_mg_dl"], "method": "isolation_forest"}),
            ("cluster_data", {"columns": ["unit_price", "measure_mg_dl", "event_hour"], "n_clusters": 3}),
            ("pca_analysis", {"columns": ["unit_price", "measure_mg_dl", "baseline_score"]}),
        ]:
            obs_s, _ = validate_and_execute_copilot_tool(
                "run_statistical_analysis",
                {"analysis_type": a_type, **extra_args},
                stat_ctx,
            )
            assert obs_s["ok"] is True, f"{a_type} {extra_args} failed: {obs_s}"

        # 9. forecast_timeseries (DD/MM/YYYY date strings + spaced/symbol metric + ARIMA & naive)
        obs_fc, art_fc = validate_and_execute_copilot_tool(
            "forecast_timeseries",
            {
                "time_column": "event_date",
                "target_column": "measure_mg_dl",
                "model_type": "arima",
                "horizon": 5,
            },
            stat_ctx,
        )
        assert obs_fc["ok"] is True, obs_fc
        assert obs_fc["time_column"] == "Event Date"
        assert obs_fc["target_column"] == "Measure (mg/dL)"
        assert len(obs_fc["sample_rows"]) == 5
        assert art_fc["table"] is not None
        assert art_fc["plot_image"] is not None

        # 10. train_automl (regression + classification + cross_validation + time_series_split on DD/MM/YYYY)
        obs_reg, _ = validate_and_execute_copilot_tool(
            "train_automl",
            {
                "target_column": "measure_mg_dl",
                "feature_columns": ["unit_price", "event_hour", "customer_tier", "baseline_score"],
                "task": "regression",
                "algorithm": "auto",
                "validation_strategy": "cross_validation",
                "cv_folds": 3,
            },
            stat_ctx,
        )
        assert obs_reg["ok"] is True, obs_reg
        assert obs_reg["target_column"] == "Measure (mg/dL)"
        assert obs_reg["cross_validation"]["performed"] is True

        obs_clf, _ = validate_and_execute_copilot_tool(
            "train_automl",
            {
                "target_column": "outcome_flag",
                "feature_columns": ["unit_price", "event_hour", "customer_tier"],
                "task": "classification",
                "algorithm": "random_forest",
                "validation_strategy": "time_series_split",
                "time_column": "event_date",
            },
            stat_ctx,
        )
        assert obs_clf["ok"] is True, obs_clf
        assert obs_clf["target_column"] == "Outcome Flag"

        # 11. generate_chart (bar, line, scatter, pie->bar, count aggregation)
        for chart_args in [
            {"query": "Bar chart by tier", "chart_type": "bar", "x_field": "customer_tier", "y_field": "measure_mg_dl", "aggregation": "mean"},
            {"query": "Pie chart mapped to bar", "chart_type": "pie", "x_field": "customer_tier", "y_field": "unit_price", "aggregation": "sum"},
            {"query": "Line chart over date", "chart_type": "line", "x_field": "event_date", "y_field": "measure_mg_dl"},
            {"query": "Scatter plot", "chart_type": "scatter", "x_field": "event_hour", "y_field": "unit_price"},
            {"query": "Count by tier", "chart_type": "bar", "x_field": "customer_tier", "aggregation": "count"},
            {"query": "Inferred chart type", "x_field": "event_hour", "y_field": "measure_mg_dl"},
        ]:
            obs_ch, art_ch = validate_and_execute_copilot_tool("generate_chart", chart_args, stat_ctx)
            assert obs_ch["ok"] is True, f"generate_chart {chart_args} failed: {obs_ch}"
            assert art_ch["plotly_spec"] is not None

        # 12. audit_pii (scan, tokenize, audit_log) + observation PII redaction check
        obs_scan, _ = validate_and_execute_copilot_tool(
            "audit_pii",
            {"action": "scan", "columns": ["contact_email"]},
            stat_ctx,
        )
        assert obs_scan["ok"] is True, obs_scan
        assert obs_scan["pii_columns_count"] == 1
        assert obs_scan["findings"][0]["column"] == "Contact Email"

        obs_tok, _ = validate_and_execute_copilot_tool(
            "audit_pii",
            {"action": "tokenize", "columns": ["contact_email"]},
            stat_ctx,
        )
        assert obs_tok["ok"] is True, obs_tok
        assert obs_tok["tokenized_count"] >= 36
        assert "acme-corp.example" not in json.dumps(obs_tok)
        assert "acme-corp.example" not in compact_observation_json(obs_tok)

        obs_log, _ = validate_and_execute_copilot_tool("audit_pii", {"action": "audit_log"}, stat_ctx)
        assert obs_log["ok"] is True, obs_log
        assert obs_log["entry_count"] >= 1

        # 13. generate_report
        obs_rep, art_rep = validate_and_execute_copilot_tool(
            "generate_report",
            {"title": "Adversarial E2E Audit Report"},
            stat_ctx,
        )
        assert obs_rep["ok"] is True, obs_rep
        assert obs_rep["sections_count"] >= 5
        assert obs_rep["evidence_count"] >= 1
        assert json.dumps(art_rep["report"], default=str)
    finally:
        dataset_registry.unregister(ds_id)
        dataset_version_manager._histories.pop(ds_id, None)


def test_hostile_and_adversarial_inputs_fail_closed():
    df = _make_messy_multidomain_df(20)
    ctx = _ctx(df, ds_id="adv_hostile")

    # 1. SQL injection & catalog exfiltration & empty queries
    for bad_sql, expected_codes in [
        ("DROP TABLE active_dataset", {"SQL_READ_ONLY_VIOLATION", "MUTATION_BLOCKED"}),
        ("SELECT * FROM duckdb_tables", {"FORBIDDEN_CATALOG_ACCESS"}),
        ("SELECT 1; DROP TABLE active_dataset", {"SQL_READ_ONLY_VIOLATION", "MUTATION_BLOCKED"}),
        ("COPY active_dataset TO '/tmp/leak.csv'", {"SQL_READ_ONLY_VIOLATION", "MUTATION_BLOCKED"}),
        ("", {"SQL_EMPTY"}),
        ("   ;  ", {"SQL_EMPTY"}),
    ]:
        obs, _ = validate_and_execute_copilot_tool("query_sql", {"query": bad_sql}, ctx)
        assert obs["ok"] is False, f"SQL unexpectedly succeeded: {bad_sql}"
        assert obs["error_code"] in expected_codes, f"{bad_sql} -> {obs}"

    # 2. Non-existent column across EVERY dataset tool must fail closed with COLUMN_NOT_FOUND
    missing_col_calls = [
        ("aggregate_or_group", {"group_by": ["no_such_col"], "metric": "unit_price"}),
        ("aggregate_or_group", {"group_by": ["customer_tier"], "metric": "no_such_metric"}),
        ("filter_and_sort", {"column": "no_such_col", "operator": "==", "value": "x"}),
        ("filter_and_sort", {"sort_by": "no_such_sort"}),
        ("clean_nulls", {"method": "impute_median", "columns": ["no_such_col"]}),
        ("transform_features", {"method": "standardize", "columns": ["no_such_col"]}),
        ("transform_features", {"method": "create_lag", "columns": ["unit_price"], "time_column": "no_such_time"}),
        ("diagnose_missingness", {"columns": ["no_such_col"]}),
        ("diagnose_missingness", {"columns": ["unit_price"], "group_by_col": "no_such_grp"}),
        ("run_statistical_analysis", {"analysis_type": "correlate_data", "columns": ["unit_price", "no_such_col"]}),
        ("forecast_timeseries", {"time_column": "no_such_time", "target_column": "unit_price"}),
        ("train_automl", {"target_column": "no_such_target"}),
        ("train_automl", {"target_column": "outcome_flag", "feature_columns": ["unit_price", "no_such_feat"]}),
        ("generate_chart", {"chart_type": "bar", "x_field": "no_such_x", "y_field": "unit_price"}),
        ("audit_pii", {"action": "scan", "columns": ["no_such_pii_col"]}),
    ]
    for tool_name, bad_args in missing_col_calls:
        obs, _ = validate_and_execute_copilot_tool(tool_name, bad_args, ctx)
        assert obs["ok"] is False, f"{tool_name}({bad_args}) unexpectedly succeeded"
        assert obs["error_code"] == "COLUMN_NOT_FOUND", f"{tool_name}({bad_args}) -> {obs}"
        assert "Available columns" in obs["error"]

    # 3. Ambiguous canonical columns ("Col A" & "Col_A" / "Col A" & "COL A") fail closed
    ambig_df = pd.DataFrame({
        "Col A": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        "Col_A": [11.0, 22.0, 33.0, 44.0, 55.0, 66.0],
        "Dup Case": ["x", "y", "x", "y", "x", "y"],
        "DUP CASE": ["a", "b", "a", "b", "a", "b"],
        "Metric": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })
    ambig_ctx = _ctx(ambig_df, ds_id="adv_ambig_cols")
    for tool_name, args in [
        ("aggregate_or_group", {"group_by": ["cola"], "metric": "metric"}),
        ("filter_and_sort", {"column": "col-a", "operator": ">", "value": 10}),
        ("aggregate_or_group", {"group_by": ["dup case"], "metric": "metric"}),
        ("generate_chart", {"chart_type": "bar", "x_field": "cola", "y_field": "metric"}),
    ]:
        obs, _ = validate_and_execute_copilot_tool(tool_name, args, ambig_ctx)
        assert obs["ok"] is False, f"Ambiguous column unexpectedly resolved: {tool_name} {args}"
        assert obs["error_code"] == "COLUMN_NOT_FOUND"

    # 4. Invalid chart types & invalid filter values/operators fail closed
    obs_bad_chart, _ = validate_and_execute_copilot_tool(
        "generate_chart",
        {"chart_type": "3d_hologram", "x_field": "customer_tier", "y_field": "unit_price"},
        ctx,
    )
    assert obs_bad_chart["ok"] is False
    assert obs_bad_chart["error_code"] == "SCHEMA_VALIDATION_ERROR"

    obs_same_axis, _ = validate_and_execute_copilot_tool(
        "generate_chart",
        {"chart_type": "scatter", "x_field": "unit_price", "y_field": "unit_price"},
        ctx,
    )
    assert obs_same_axis["ok"] is False
    assert obs_same_axis["error_code"] == "CHART_INVALID"

    obs_bad_op, _ = validate_and_execute_copilot_tool(
        "filter_and_sort",
        {"column": "unit_price", "operator": "eval_python", "value": 10},
        ctx,
    )
    assert obs_bad_op["ok"] is False
    assert obs_bad_op["error_code"] == "SCHEMA_VALIDATION_ERROR"

    obs_bad_thresh, _ = validate_and_execute_copilot_tool(
        "filter_and_sort",
        {"column": "unit_price", "operator": ">", "value": None},
        ctx,
    )
    assert obs_bad_thresh["ok"] is False
    assert obs_bad_thresh["error_code"] == "INVALID_FILTER_VALUE"

    obs_nonnum_thresh, _ = validate_and_execute_copilot_tool(
        "filter_and_sort",
        {"column": "customer_tier", "operator": ">", "value": 10},
        ctx,
    )
    assert obs_nonnum_thresh["ok"] is False
    assert obs_nonnum_thresh["error_code"] == "NON_NUMERIC_FILTER_COLUMN"

    # 5. Unknown tool, non-dict arguments, extra unknown fields, missing dataset
    assert validate_and_execute_copilot_tool("evil_tool", {}, ctx)[0]["error_code"] == "UNKNOWN_TOOL"
    assert validate_and_execute_copilot_tool("profile_dataset", "not_a_dict", ctx)[0]["error_code"] == "INVALID_ARGUMENTS"
    assert validate_and_execute_copilot_tool("profile_dataset", {"unexpected_field": 1}, ctx)[0]["error_code"] == "SCHEMA_VALIDATION_ERROR"
    assert validate_and_execute_copilot_tool("generate_report", {}, {"df": None})[0]["error_code"] == "NO_DATASET"

    # 6. All Ollama tool schemas flatten cleanly without $ref/$defs issues
    ollama_defs = build_ollama_tool_schemas(list(COPILOT_TOOL_CATALOG.values()))
    assert len(ollama_defs) == len(COPILOT_TOOL_CATALOG)
    for d in ollama_defs:
        serialized = json.dumps(d)
        assert '"$defs"' not in serialized
        assert '"$ref"' not in serialized


def test_industry_ds_tools_and_catalog_plan_act_gating():
    """Verify industry DS sub-operators, additional cleaning/transform modes, and Plan/Act gating."""
    rng = np.random.default_rng(99)
    n = 48
    start = date(2025, 3, 1)
    dates = [(start + timedelta(days=i)).strftime("%d/%m/%Y") for i in range(n)]
    industry_df = pd.DataFrame({
        "Entity ID": [f"u_{i % 12}" for i in range(n)],
        "Observed Timestamp": dates,
        "Event Action": (["start", "active", "complete", "exit"] * 12)[:n],
        "Duration (Days)": [float(5 + (i % 15)) for i in range(n)],
        "Event Flag": [int(i % 2) for i in range(n)],
        "Cohort Arm": ["control" if i % 2 == 0 else "treatment" for i in range(n)],
        "Stratum Band": ["low" if i < 24 else "high" for i in range(n)],
        "Outcome Metric ($)": [float(10.0 + (2.0 if i % 2 else 0.0) + rng.normal(0, 0.5)) for i in range(n)],
    })
    ctx = _ctx(industry_df, ds_id="adv_industry_ds")

    # Industry DS sub-operators with underscored/lowercased columns
    obs_surv, _ = validate_and_execute_copilot_tool(
        "run_statistical_analysis",
        {
            "analysis_type": "survival_analysis",
            "time_column": "duration_days",
            "event_column": "event_flag",
            "group_column": "cohort_arm",
        },
        ctx,
    )
    assert obs_surv["ok"] is True, obs_surv

    obs_ab, _ = validate_and_execute_copilot_tool(
        "run_statistical_analysis",
        {
            "analysis_type": "ab_experiment",
            "group_column": "cohort_arm",
            "target_column": "outcome_metric",
            "entity_column": "entity_id",
        },
        ctx,
    )
    assert obs_ab["ok"] is True, obs_ab

    obs_simp, _ = validate_and_execute_copilot_tool(
        "run_statistical_analysis",
        {
            "analysis_type": "simpson_paradox_check",
            "group_column": "cohort_arm",
            "target_column": "outcome_metric",
            "confounder_cols": ["stratum_band"],
        },
        ctx,
    )
    assert obs_simp["ok"] is True, obs_simp

    obs_sess, _ = validate_and_execute_copilot_tool(
        "run_statistical_analysis",
        {
            "analysis_type": "sessionize_events",
            "entity_column": "entity_id",
            "time_column": "observed_timestamp",
            "event_column": "event_action",
        },
        ctx,
    )
    assert obs_sess["ok"] is True, obs_sess

    # Additional cleaning & transform variants (impute_constant, drop_missing, normalize_minmax, log_transform, yeo_johnson, one_hot_encode)
    messy_df = _make_messy_multidomain_df(30)
    clean_const_ctx = _ctx(messy_df, ds_id="adv_const")
    obs_const, _ = validate_and_execute_copilot_tool(
        "clean_nulls",
        {"method": "impute_constant", "columns": ["unit_price"], "fill_value": 0.0},
        clean_const_ctx,
    )
    assert obs_const["ok"] is True, obs_const
    assert clean_const_ctx["df"]["Unit Price ($)"].isna().sum() == 0

    obs_drop, _ = validate_and_execute_copilot_tool(
        "clean_nulls",
        {"method": "drop_missing", "columns": ["measure_mg_dl"]},
        clean_const_ctx,
    )
    assert obs_drop["ok"] is True, obs_drop
    assert clean_const_ctx["df"]["Measure (mg/dL)"].isna().sum() == 0

    for t_args in [
        {"method": "normalize_minmax", "columns": ["unit_price"]},
        {"method": "log_transform", "columns": ["measure_mg_dl"]},
        {"method": "yeo_johnson", "columns": ["baseline_score"]},
        {"method": "one_hot_encode", "columns": ["customer_tier"]},
    ]:
        obs_t, _ = validate_and_execute_copilot_tool("transform_features", t_args, clean_const_ctx)
        assert obs_t["ok"] is True, f"transform {t_args} failed: {obs_t}"

    # CopilotToolCatalog Plan vs Act gating + ctx.df sync
    catalog = CopilotToolCatalog()
    plan_ctx = CopilotToolContext(mode="plan", dataset_id="adv_cat", df=messy_df.copy(), dataset_name="messy.csv")
    plan_gate = catalog.execute("transform_features", {"method": "standardize", "columns": ["baseline_score"]}, plan_ctx)
    assert plan_gate["ok"] is False
    assert plan_gate["gated_in_plan"] is True

    act_ctx = CopilotToolContext(mode="act", dataset_id="adv_cat", df=messy_df.copy(), dataset_name="messy.csv")
    act_res = catalog.execute("clean_nulls", {"method": "impute_median"}, act_ctx)
    assert act_res["ok"] is True, act_res
    assert act_ctx.df["Unit Price ($)"].isna().sum() == 0

