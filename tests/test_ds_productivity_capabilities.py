"""
DataPilot OS — Adversarial Black-Box Verification Suite for DS Productivity Capabilities.

Covers all 6 DS productivity features end-to-end against real implementations with
isolated tmp_path state, strict fail-closed error verification, schema/round-trip
checks, Plan/Act gating, provenance receipt validation, and hostile inputs:
  1. join_datasets
  2. export_dataset
  3. pivot_table & expanded generate_chart (histogram, box, heatmap, pie)
  4. predict_with_model (with train_automl end-to-end)
  5. Built-in DS Skills Pack (skills_loader + copilot skill tools)
  6. Persistent Chat Threads, .ipynb/.py Reproducible Export, & Ollama Hardware Advisor API
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.agent import copilot_tools
from backend.agent.copilot_tools import (
    COPILOT_TOOL_CATALOG,
    CopilotToolContext,
    build_ollama_tool_schemas,
    copilot_tool_catalog,
    is_mutating_tool_call,
    validate_and_execute_copilot_tool,
)
from backend.agent.network_policy import network_policy_manager
from backend.agent.permissions import workspace_registry
from backend.agent.skills_loader import skill_registry
from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.core.run_events import dataset_version_manager
from backend.dataset_engine.ml_engine import ml_engine
from backend.ds_engine.dataset_profiler import DatasetProfiler
from backend.ds_engine.execution_receipt import receipt_repo, verify_receipt
from backend.main import app
from backend.persistence.chat_threads import chat_thread_store

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _register_memory_dataset(ds_id: str, name: str, df: pd.DataFrame, *, set_active: bool = True) -> DatasetEntry:
    df_hash = DatasetProfiler.compute_hash(df, dataset_name=name)
    entry = DatasetEntry(
        dataset_id=ds_id,
        name=name,
        file_path="",
        format="memory",
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        knowledge_model={"columns": [str(c) for c in df.columns]},
        loaded_at=datetime.now(timezone.utc).isoformat(),
        file_hash=df_hash,
        initial_df_hash=df_hash,
        is_source_native=False,
    )
    dataset_registry.register(ds_id, entry)
    dataset_registry.register(ds_id, df.copy(deep=True))
    if set_active:
        dataset_registry.set_active(ds_id)
    return entry


def _decode_and_assert_png(b64_payload: Any) -> bytes:
    assert isinstance(b64_payload, str) and len(b64_payload) > 100
    raw = base64.b64decode(b64_payload, validate=True)
    assert raw.startswith(PNG_MAGIC), "Decoded image must begin with valid PNG signature."
    assert len(raw) > 512, "Rendered PNG payload is unexpectedly tiny."
    return raw


@pytest.fixture
def isolated_ds_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Dict[str, Any], None, None]:
    """Isolate workspace_registry, ml_engine.models_dir, and dataset cleanup onto tmp_path."""
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    orig_models_dir = ml_engine.models_dir
    orig_cache = copilot_tools._MODEL_META_CACHE
    monkeypatch.setattr(ml_engine, "models_dir", str(models_dir))
    monkeypatch.setattr(copilot_tools, "_MODEL_META_CACHE", {})

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws_dir))

    before_ids = {d.dataset_id for d in dataset_registry.list_all()}
    try:
        yield {
            "tmp_path": tmp_path,
            "ws_dir": ws_dir,
            "models_dir": models_dir,
        }
    finally:
        after_ids = {d.dataset_id for d in dataset_registry.list_all()}
        for ds_id in after_ids - before_ids:
            dataset_registry.unregister(ds_id)
            dataset_version_manager._histories.pop(ds_id, None)
        workspace_registry.clear()
        ml_engine.models_dir = orig_models_dir
        copilot_tools._MODEL_META_CACHE = orig_cache


@pytest.fixture
def isolated_api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Dict[str, Any], None, None]:
    """Isolated FastAPI TestClient with tmp_path chat_threads.db and network_policy.json."""
    token = f"adv-token-{uuid.uuid4().hex[:10]}"
    monkeypatch.setenv("DATAPILOT_API_TOKEN", token)
    headers = {"Authorization": f"Bearer {token}"}

    threads_db = tmp_path / "chat_threads.db"
    monkeypatch.setattr(chat_thread_store, "_db_path_override", threads_db)
    monkeypatch.setattr(chat_thread_store, "_initialized_paths", set())

    policy_file = tmp_path / "network_policy.json"
    orig_policy_override = network_policy_manager._policy_file_override
    with network_policy_manager._lock:
        orig_audit = list(network_policy_manager._audit_log)
        network_policy_manager._policy_file_override = policy_file
        network_policy_manager._audit_log.clear()

    try:
        with TestClient(app) as client:
            yield {
                "client": client,
                "headers": headers,
                "threads_db": threads_db,
                "policy_file": policy_file,
                "tmp_path": tmp_path,
            }
    finally:
        with network_policy_manager._lock:
            network_policy_manager._policy_file_override = orig_policy_override
            network_policy_manager._audit_log.clear()
            network_policy_manager._audit_log.extend(orig_audit)


# ---------------------------------------------------------------------------
# Feature 1: join_datasets
# ---------------------------------------------------------------------------

def test_join_datasets_adversarial_full_matrix(isolated_ds_env: Dict[str, Any]):
    ws_dir = isolated_ds_env["ws_dir"]
    tag = uuid.uuid4().hex[:6]
    left_id = f"ds_orders_{tag}"
    right_id = f"ds_targets_{tag}"
    cust_id = f"ds_customers_{tag}"
    disjoint_id = f"ds_disjoint_{tag}"

    orders_df = pd.DataFrame({
        "region": ["North", "North", "South", "East"],
        "quarter": ["Q1", "Q2", "Q1", "Q1"],
        "cust_id": [101, 102, 103, 999],
        "revenue": [100.0, 250.0, 300.0, 50.0],
        "note": ["l1", "l2", "l3", "l4"],
    })
    targets_df = pd.DataFrame({
        "region": ["North", "South", "West"],
        "quarter": ["Q1", "Q1", "Q1"],
        "target_rev": [90.0, 280.0, 400.0],
        "note": ["r1", "r3", "r_west"],
    })
    customers_df = pd.DataFrame({
        "customer_key": [101, 102, 104],
        "segment": ["Enterprise", "SMB", "MidMarket"],
    })
    disjoint_df = pd.DataFrame({
        "region": ["Mars"],
        "quarter": ["Q9"],
        "extra": [1],
    })

    _register_memory_dataset(right_id, "regional_targets.csv", targets_df, set_active=False)
    _register_memory_dataset(cust_id, "customers.csv", customers_df, set_active=False)
    _register_memory_dataset(disjoint_id, "disjoint.csv", disjoint_df, set_active=False)
    _register_memory_dataset(left_id, "orders.csv", orders_df, set_active=True)

    # 1. Plan mode gating: join_datasets is mutating and must be gated in Plan mode
    plan_ctx = CopilotToolContext(
        mode="plan",
        dataset_id=left_id,
        df=orders_df,
        dataset_name="orders.csv",
        workspace_root=str(ws_dir),
    )
    count_before = len(dataset_registry.list_all())
    plan_res = copilot_tool_catalog.execute(
        "join_datasets",
        {"right_dataset_id": right_id, "on": ["region", "quarter"], "how": "inner"},
        plan_ctx,
    )
    assert plan_res["ok"] is False
    assert plan_res["gated_in_plan"] is True
    assert plan_res["requires_approval"] is True
    assert len(dataset_registry.list_all()) == count_before

    # 2. Multi-key inner join with set_active=False preserves active dataset & emits verified receipt
    act_ctx = CopilotToolContext(
        mode="act",
        dataset_id=left_id,
        df=orders_df,
        dataset_name="orders.csv",
        workspace_root=str(ws_dir),
    )
    inner_res = copilot_tool_catalog.execute(
        "join_datasets",
        {
            "right_dataset_id": right_id,
            "on": ["region", "quarter"],
            "how": "inner",
            "set_active": False,
            "output_name": "orders_targets_inner",
        },
        act_ctx,
    )
    assert inner_res["ok"] is True, inner_res
    inner_obs = inner_res["observation"]
    assert inner_obs["row_count"] == 2
    assert set(["region", "quarter", "revenue", "target_rev", "note_left", "note_right"]).issubset(
        set(inner_obs["columns"])
    )
    assert inner_obs["set_active"] is False
    assert act_ctx.dataset_id == left_id
    assert dataset_registry.get_active().dataset_id == left_id
    assert dataset_registry.get_dataframe(inner_obs["dataset_id"]) is not None
    assert inner_res["artifacts"].get("dataset_updated") is None

    receipt_id = inner_obs.get("receipt_id")
    assert receipt_id
    receipt = receipt_repo.get_receipt(receipt_id)
    assert receipt is not None
    assert receipt.task_name == "JOIN_DATASETS"
    verification = verify_receipt(receipt)
    assert verification.valid is True
    assert verification.tampered is False

    # 3. Outer join on multi-key (including "full" alias) preserves unmatched rows from both sides
    outer_res = copilot_tool_catalog.execute(
        "join_datasets",
        {
            "left_dataset_id": left_id,
            "right_dataset_id": right_id,
            "on": ["region", "quarter"],
            "how": "full",
            "set_active": False,
        },
        act_ctx,
    )
    assert outer_res["ok"] is True, outer_res
    assert outer_res["observation"]["how"] == "outer"
    assert outer_res["observation"]["row_count"] == 5

    # 4. Different-column left join (left_on / right_on) with set_active=True switches active dataset
    left_join_ctx = CopilotToolContext(
        mode="act",
        dataset_id=left_id,
        df=orders_df,
        dataset_name="orders.csv",
        workspace_root=str(ws_dir),
    )
    lj_res = copilot_tool_catalog.execute(
        "join_datasets",
        {
            "right_dataset_id": cust_id,
            "left_on": "cust_id",
            "right_on": "customer_key",
            "how": "left",
            "set_active": True,
        },
        left_join_ctx,
    )
    assert lj_res["ok"] is True, lj_res
    lj_obs = lj_res["observation"]
    assert lj_obs["row_count"] == 4
    assert lj_obs["set_active"] is True
    assert left_join_ctx.dataset_id == lj_obs["dataset_id"]
    assert left_join_ctx.mutated_dataset_id == lj_obs["dataset_id"]
    assert dataset_registry.get_active().dataset_id == lj_obs["dataset_id"]
    assert pd.isna(left_join_ctx.df.loc[left_join_ctx.df["cust_id"] == 999, "segment"].iloc[0])

    # 5. Zero-row join produces explicit warning without failing
    zero_res = copilot_tool_catalog.execute(
        "join_datasets",
        {
            "left_dataset_id": left_id,
            "right_dataset_id": disjoint_id,
            "on": ["region", "quarter"],
            "how": "inner",
            "set_active": False,
        },
        act_ctx,
    )
    assert zero_res["ok"] is True, zero_res
    assert zero_res["observation"]["row_count"] == 0
    assert any("0 rows" in w for w in zero_res["observation"].get("warnings", []))

    # 6. Cartesian explosion guard (> 5,000,000 rows blocked before allocating memory)
    big_left_id = f"ds_big_l_{tag}"
    big_right_id = f"ds_big_r_{tag}"
    big_left = pd.DataFrame({"k": ["same"] * 2500, "lv": range(2500)})
    big_right = pd.DataFrame({"k": ["same"] * 2500, "rv": range(2500)})
    _register_memory_dataset(big_left_id, "big_left.csv", big_left, set_active=False)
    _register_memory_dataset(big_right_id, "big_right.csv", big_right, set_active=False)

    cart_res = copilot_tool_catalog.execute(
        "join_datasets",
        {"left_dataset_id": big_left_id, "right_dataset_id": big_right_id, "on": "k", "how": "inner"},
        act_ctx,
    )
    assert cart_res["ok"] is False
    assert cart_res["error_code"] == "CARTESIAN_EXPLOSION_BLOCKED"

    # 7. Fail-closed checks: missing dataset, missing keys, mismatched lengths, ambiguous keys, missing column
    fail_cases = [
        ({"right_dataset_id": "missing_ds_xyz", "on": "region"}, "DATASET_NOT_FOUND"),
        ({"left_dataset_id": "missing_left_xyz", "right_dataset_id": right_id, "on": "region"}, "DATASET_NOT_FOUND"),
        ({"left_dataset_id": left_id, "right_dataset_id": right_id}, "KEY_COLUMNS_REQUIRED"),
        (
            {"left_dataset_id": left_id, "right_dataset_id": right_id, "left_on": ["region", "quarter"], "right_on": ["region"]},
            "KEY_COLUMNS_REQUIRED",
        ),
        (
            {"left_dataset_id": left_id, "right_dataset_id": right_id, "on": "region", "left_on": "region", "right_on": "region"},
            "AMBIGUOUS_JOIN_KEYS",
        ),
        ({"left_dataset_id": left_id, "right_dataset_id": right_id, "on": "nonexistent_col"}, "COLUMN_NOT_FOUND"),
    ]
    for bad_args, expected_code in fail_cases:
        bad_res = copilot_tool_catalog.execute("join_datasets", bad_args, act_ctx)
        assert bad_res["ok"] is False, f"Expected failure for {bad_args}"
        assert bad_res["error_code"] == expected_code, f"{bad_args} -> {bad_res}"


# ---------------------------------------------------------------------------
# Feature 2: export_dataset
# ---------------------------------------------------------------------------

def test_export_dataset_roundtrip_sha256_overwrite_traversal_and_plan_gating(isolated_ds_env: Dict[str, Any]):
    ws_dir: Path = isolated_ds_env["ws_dir"]
    tag = uuid.uuid4().hex[:6]
    ds_id = f"ds_export_{tag}"

    src_df = pd.DataFrame({
        "id": [1, 2, 3],
        "city": ["München", "São Paulo", "Tokyo 東京"],
        "amount": [1234.56, 0.0, -42.25],
        "active": [True, False, True],
    })
    _register_memory_dataset(ds_id, "export_source.csv", src_df, set_active=True)

    # 1. Plan mode gating: export_dataset is mutating and must NOT write to disk in Plan mode
    plan_ctx = CopilotToolContext(
        mode="plan",
        dataset_id=ds_id,
        df=src_df,
        dataset_name="export_source.csv",
        workspace_root=str(ws_dir),
    )
    plan_res = copilot_tool_catalog.execute("export_dataset", {"output_path": "blocked.csv"}, plan_ctx)
    assert plan_res["ok"] is False
    assert plan_res["gated_in_plan"] is True
    assert plan_res["requires_approval"] is True
    assert not (ws_dir / "blocked.csv").exists()

    # 2. Direct handler execution without approval token/act_approved fails closed
    obs_no_auth, _ = validate_and_execute_copilot_tool(
        "export_dataset",
        {"output_path": "unapproved.csv"},
        {"df": src_df, "dataset_id": ds_id, "dataset_name": "export_source.csv", "workspace_path": str(ws_dir)},
    )
    assert obs_no_auth["ok"] is False
    assert obs_no_auth["error_code"] == "APPROVAL_REQUIRED"
    assert not (ws_dir / "unapproved.csv").exists()

    # 3. Round-trip export + SHA-256 + read-back verification across .csv, .xlsx, .parquet, .json
    act_ctx = CopilotToolContext(
        mode="act",
        dataset_id=ds_id,
        df=src_df,
        dataset_name="export_source.csv",
        workspace_root=str(ws_dir),
    )
    exports = [
        ("exports/out.csv", "csv", lambda p: pd.read_csv(p)),
        ("exports/out.xlsx", "xlsx", lambda p: pd.read_excel(p)),
        ("exports/out.parquet", "parquet", lambda p: pd.read_parquet(p)),
        ("exports/out.json", "json", lambda p: pd.read_json(p)),
    ]
    for rel_path, expected_fmt, reader in exports:
        res = copilot_tool_catalog.execute("export_dataset", {"output_path": rel_path}, act_ctx)
        assert res["ok"] is True, f"Failed exporting {rel_path}: {res}"
        obs = res["observation"]
        assert obs["format"] == expected_fmt
        assert obs["row_count"] == len(src_df)
        assert obs["column_count"] == len(src_df.columns)

        exported_file = Path(obs["path"])
        assert exported_file.is_file()
        assert exported_file.resolve().is_relative_to(ws_dir.resolve())
        file_bytes = exported_file.read_bytes()
        assert obs["size_bytes"] == len(file_bytes)
        assert obs["sha256"] == hashlib.sha256(file_bytes).hexdigest()

        receipt = receipt_repo.get_receipt(obs["receipt_id"])
        assert receipt is not None
        assert receipt.task_name == "EXPORT_DATASET"
        assert verify_receipt(receipt).valid is True

        read_back = reader(exported_file)
        assert list(read_back.columns) == list(src_df.columns)
        assert len(read_back) == len(src_df)
        assert read_back["city"].tolist() == src_df["city"].tolist()
        assert np.allclose(read_back["amount"].to_numpy(dtype=float), src_df["amount"].to_numpy(dtype=float))

    # 4. Fail-closed overwrite=False -> FILE_EXISTS (must preserve original file bytes)
    csv_path = ws_dir / "exports" / "out.csv"
    original_bytes = csv_path.read_bytes()
    csv_path.write_text("SENTINEL_DO_NOT_CLOBBER\n", encoding="utf-8")
    sentinel_bytes = csv_path.read_bytes()

    no_overwrite_res = copilot_tool_catalog.execute(
        "export_dataset",
        {"output_path": "exports/out.csv", "overwrite": False},
        act_ctx,
    )
    assert no_overwrite_res["ok"] is False
    assert no_overwrite_res["error_code"] == "FILE_EXISTS"
    assert csv_path.read_bytes() == sentinel_bytes

    # 5. overwrite=True replaces existing file cleanly and updates SHA-256
    overwrite_res = copilot_tool_catalog.execute(
        "export_dataset",
        {"output_path": "exports/out.csv", "overwrite": True},
        act_ctx,
    )
    assert overwrite_res["ok"] is True, overwrite_res
    assert csv_path.read_bytes() == original_bytes
    assert overwrite_res["observation"]["sha256"] == hashlib.sha256(original_bytes).hexdigest()

    # 6. Path traversal & out-of-workspace absolute path blocked with PATH_NOT_AUTHORIZED
    escaped_file = ws_dir.parent / "escape.csv"
    assert not escaped_file.exists()
    traversal_res = copilot_tool_catalog.execute(
        "export_dataset",
        {"output_path": "../escape.csv"},
        act_ctx,
    )
    assert traversal_res["ok"] is False
    assert traversal_res["error_code"] == "PATH_NOT_AUTHORIZED"
    assert not escaped_file.exists()

    outside_abs = ws_dir.parent / "outside_abs.csv"
    abs_res = copilot_tool_catalog.execute(
        "export_dataset",
        {"output_path": str(outside_abs)},
        act_ctx,
    )
    assert abs_res["ok"] is False
    assert abs_res["error_code"] == "PATH_NOT_AUTHORIZED"
    assert not outside_abs.exists()


# ---------------------------------------------------------------------------
# Feature 3: pivot_table & Expanded generate_chart
# ---------------------------------------------------------------------------

def test_pivot_table_adversarial_and_guards(isolated_ds_env: Dict[str, Any]):
    ws_dir = isolated_ds_env["ws_dir"]
    df = pd.DataFrame({
        "Region": ["North", "North", "South", "South", "West"],
        "Segment": ["SMB", "Ent", "SMB", "Ent", "SMB"],
        "Revenue": [100.0, 200.0, 150.0, 350.0, 50.0],
        "Label": ["a", "b", "c", "d", "e"],
    })
    plan_ctx = CopilotToolContext(
        mode="plan",
        dataset_id="piv_ds",
        df=df,
        dataset_name="sales.csv",
        workspace_root=str(ws_dir),
    )

    # 1. 2D pivot_table with index + columns + values + include_totals=True (allowed in Plan mode)
    res_2d = copilot_tool_catalog.execute(
        "pivot_table",
        {"index": "Region", "columns": "Segment", "values": "Revenue", "aggfunc": "sum", "include_totals": True},
        plan_ctx,
    )
    assert res_2d["ok"] is True, res_2d
    obs_2d = res_2d["observation"]
    assert obs_2d["include_totals"] is True
    assert "Total" in obs_2d["columns"]
    tbl_2d = res_2d["artifact"]["table"]
    assert res_2d["artifact"]["type"] == "pivot_table"
    rows_2d = {r["Region"]: r for r in tbl_2d["rows"]}
    assert rows_2d["North"]["Ent"] == pytest.approx(200.0)
    assert rows_2d["North"]["SMB"] == pytest.approx(100.0)
    assert rows_2d["North"]["Total"] == pytest.approx(300.0)
    assert rows_2d["Total"]["Total"] == pytest.approx(850.0)

    # 2. Record-count cross-tab (values=None)
    res_ct = copilot_tool_catalog.execute(
        "pivot_table",
        {"index": "Region", "columns": "Segment", "values": None, "include_totals": True},
        plan_ctx,
    )
    assert res_ct["ok"] is True, res_ct
    rows_ct = {r["Region"]: r for r in res_ct["artifact"]["table"]["rows"]}
    assert rows_ct["West"]["SMB"] == 1
    assert rows_ct["West"]["Ent"] == 0
    assert rows_ct["Total"]["Total"] == 5

    # 3. Fail-closed checks: invalid columns, non-numeric values, overlapping index/columns
    for bad_args, expected_code in [
        ({"index": "NoSuchCol", "columns": "Segment", "values": "Revenue"}, "COLUMN_NOT_FOUND"),
        ({"index": "Region", "columns": "NoSuchCol", "values": "Revenue"}, "COLUMN_NOT_FOUND"),
        ({"index": "Region", "columns": "Segment", "values": "NoSuchVal"}, "COLUMN_NOT_FOUND"),
        ({"index": "Region", "columns": "Segment", "values": "Label", "aggfunc": "sum"}, "NON_NUMERIC_VALUES_COLUMN"),
        ({"index": "Region", "columns": "Region", "values": "Revenue"}, "INVALID_PIVOT_SPEC"),
    ]:
        err_res = copilot_tool_catalog.execute("pivot_table", bad_args, plan_ctx)
        assert err_res["ok"] is False, f"Expected failure for {bad_args}"
        assert err_res["error_code"] == expected_code

    # 4. Wide cardinality guard (> 250 unique column combinations -> PIVOT_TOO_WIDE)
    wide_df = pd.DataFrame({
        "row_key": ["r1", "r2"] * 130,
        "col_key": [f"c_{i}" for i in range(260)],
        "val": np.ones(260),
    })
    wide_ctx = CopilotToolContext(mode="plan", dataset_id="wide_piv", df=wide_df, workspace_root=str(ws_dir))
    wide_res = copilot_tool_catalog.execute(
        "pivot_table",
        {"index": "row_key", "columns": "col_key", "values": "val"},
        wide_ctx,
    )
    assert wide_res["ok"] is False
    assert wide_res["error_code"] == "PIVOT_TOO_WIDE"


def test_generate_chart_new_types_and_fail_closed_guards(isolated_ds_env: Dict[str, Any]):
    ws_dir = isolated_ds_env["ws_dir"]
    rng = np.random.default_rng(2026)
    df = pd.DataFrame({
        "segment": ["Enterprise", "SMB", "Startup", "Public"] * 15,
        "region": ["NA", "EU", "APAC"] * 20,
        "spend": np.round(rng.gamma(3.0, 250.0, size=60), 2),
        "tenure": rng.integers(1, 48, size=60).astype(float),
        "tickets": rng.integers(0, 15, size=60).astype(float),
    })
    ctx = CopilotToolContext(
        mode="plan",
        dataset_id="chart_ds",
        df=df,
        dataset_name="charts.csv",
        workspace_root=str(ws_dir),
    )

    # 1. Histogram: Plotly bins spec + summary table
    hist_res = copilot_tool_catalog.execute(
        "generate_chart",
        {"chart_type": "histogram", "x_field": "spend", "title": "Spend Distribution"},
        ctx,
    )
    assert hist_res["ok"] is True, hist_res
    assert hist_res["observation"]["chart_type"] == "histogram"
    hist_art = hist_res["artifact"]
    assert hist_art["plotly_spec"]["data"][0]["type"] == "bar"
    assert sum(hist_art["plotly_spec"]["data"][0]["y"]) == len(df)
    assert hist_art["table"] is not None
    assert {"bin", "bin_start", "bin_end", "count", "pct"}.issubset(set(hist_art["table"]["columns"]))

    # 2. Boxplot: valid PNG base64 + quartile summary table
    box_res = copilot_tool_catalog.execute(
        "generate_chart",
        {"chart_type": "box", "x_field": "segment", "y_field": "spend", "title": "Spend by Segment"},
        ctx,
    )
    assert box_res["ok"] is True, box_res
    assert box_res["observation"]["chart_type"] == "box"
    _decode_and_assert_png(box_res["artifact"].get("plot_image"))
    box_tbl = box_res["artifact"]["table"]
    assert box_tbl is not None
    assert {"group", "count", "min", "q1", "median", "q3", "max"}.issubset(set(box_tbl["columns"]))
    ent_row = next(r for r in box_tbl["rows"] if r["group"] == "Enterprise")
    assert ent_row["median"] == pytest.approx(float(np.median(df.loc[df["segment"] == "Enterprise", "spend"])), abs=1e-3)

    # 3. Heatmap (both correlation matrix AND 2D categorical matrix): valid PNG + table
    corr_hm_res = copilot_tool_catalog.execute(
        "generate_chart",
        {"chart_type": "heatmap", "title": "Correlation Heatmap"},
        ctx,
    )
    assert corr_hm_res["ok"] is True, corr_hm_res
    assert corr_hm_res["observation"]["chart_type"] == "heatmap"
    _decode_and_assert_png(corr_hm_res["artifact"].get("plot_image"))
    assert corr_hm_res["artifact"]["table"] is not None

    cat_hm_res = copilot_tool_catalog.execute(
        "generate_chart",
        {"chart_type": "heatmap", "x_field": "region", "y_field": "segment"},
        ctx,
    )
    assert cat_hm_res["ok"] is True, cat_hm_res
    _decode_and_assert_png(cat_hm_res["artifact"].get("plot_image"))
    assert cat_hm_res["artifact"]["table"] is not None

    # 4. Pie chart: valid PNG + plotly_spec + share_pct table summing to ~100%
    pie_res = copilot_tool_catalog.execute(
        "generate_chart",
        {"chart_type": "pie", "x_field": "segment", "y_field": "spend", "aggregation": "sum"},
        ctx,
    )
    assert pie_res["ok"] is True, pie_res
    assert pie_res["observation"]["chart_type"] == "pie"
    _decode_and_assert_png(pie_res["artifact"].get("plot_image"))
    assert pie_res["artifact"].get("plotly_spec") is not None
    pie_tbl = pie_res["artifact"]["table"]
    assert "share_pct" in pie_tbl["columns"]
    assert sum(r["share_pct"] for r in pie_tbl["rows"]) == pytest.approx(100.0, abs=0.2)

    # 5. Fail-closed pie chart on negative weights
    neg_df = pd.DataFrame({
        "category": ["A", "B", "C"],
        "net_profit": [120.0, -35.0, 80.0],
    })
    neg_ctx = CopilotToolContext(mode="plan", dataset_id="neg_pie", df=neg_df, workspace_root=str(ws_dir))
    neg_pie_res = copilot_tool_catalog.execute(
        "generate_chart",
        {"chart_type": "pie", "x_field": "category", "y_field": "net_profit", "aggregation": "sum"},
        neg_ctx,
    )
    assert neg_pie_res["ok"] is False
    assert neg_pie_res["error_code"] == "CHART_INVALID"
    assert "negative" in neg_pie_res["error"].lower()

    # 6. Missing column fails closed
    bad_col_res = copilot_tool_catalog.execute(
        "generate_chart",
        {"chart_type": "histogram", "x_field": "missing_metric"},
        ctx,
    )
    assert bad_col_res["ok"] is False
    assert bad_col_res["error_code"] == "COLUMN_NOT_FOUND"


# ---------------------------------------------------------------------------
# Feature 4: predict_with_model (End-to-End with train_automl)
# ---------------------------------------------------------------------------

def test_train_automl_and_predict_with_model_plan_act_and_schema_guard(isolated_ds_env: Dict[str, Any]):
    ws_dir = isolated_ds_env["ws_dir"]
    tag = uuid.uuid4().hex[:6]
    ds_id = f"ds_ml_{tag}"

    rng = np.random.default_rng(77)
    n = 96
    tenure = rng.uniform(1.0, 60.0, size=n)
    monthly_fee = rng.uniform(20.0, 200.0, size=n)
    tickets = rng.integers(0, 10, size=n).astype(float)
    plan_tier = rng.choice(["basic", "pro", "enterprise"], size=n)
    # Continuous score + noise guarantees real signal without deterministic leakage
    logit = -0.06 * tenure + 0.015 * monthly_fee + 0.35 * tickets + rng.normal(0.0, 1.0, size=n)
    churned = (logit > 0.5).astype(int)

    df = pd.DataFrame({
        "tenure_months": np.round(tenure, 2),
        "monthly_fee": np.round(monthly_fee, 2),
        "support_tickets": tickets,
        "plan_tier": plan_tier,
        "churned": churned,
    })
    _register_memory_dataset(ds_id, "churn_training.csv", df, set_active=True)

    act_ctx = CopilotToolContext(
        mode="act",
        dataset_id=ds_id,
        df=df,
        dataset_name="churn_training.csv",
        workspace_root=str(ws_dir),
    )

    # 1. Train model end-to-end via train_automl
    train_res = copilot_tool_catalog.execute(
        "train_automl",
        {
            "target_column": "churned",
            "feature_columns": ["tenure_months", "monthly_fee", "support_tickets", "plan_tier"],
            "task": "classification",
            "algorithm": "logistic_regression",
            "validation_strategy": "split",
        },
        act_ctx,
    )
    assert train_res["ok"] is True, train_res
    trained_model_id = train_res["observation"]["model_id"]
    assert trained_model_id

    # 2. Plan mode read-only scoring on new rows with omitted model_id (auto-picks latest!)
    assert is_mutating_tool_call("predict_with_model", {"rows": [{"a": 1}], "save_to_active_dataset": False}) is False
    assert is_mutating_tool_call("predict_with_model", {"save_to_active_dataset": True}) is True

    plan_ctx = CopilotToolContext(
        mode="plan",
        dataset_id=ds_id,
        df=df.copy(deep=True),
        dataset_name="churn_training.csv",
        workspace_root=str(ws_dir),
    )
    new_rows = [
        {"tenure_months": 2.0, "monthly_fee": 190.0, "support_tickets": 8, "plan_tier": "basic"},
        {"tenure_months": 55.0, "monthly_fee": 35.0, "support_tickets": 0, "plan_tier": "enterprise"},
    ]
    pred_plan_res = copilot_tool_catalog.execute(
        "predict_with_model",
        {"rows": new_rows, "output_column": "churn_pred", "save_to_active_dataset": False},
        plan_ctx,
    )
    assert pred_plan_res["ok"] is True, pred_plan_res
    pred_plan_obs = pred_plan_res["observation"]
    assert pred_plan_obs["model_id"] == trained_model_id
    assert pred_plan_obs["prediction_count"] == 2
    assert pred_plan_obs["saved_to_active_dataset"] is False
    assert "churn_pred" not in plan_ctx.df.columns
    assert "churn_pred" not in dataset_registry.get_dataframe(ds_id).columns
    assert pred_plan_res["artifact"]["type"] == "ml_prediction"
    assert len(pred_plan_res["artifact"]["table"]["rows"]) == 2

    # 3. Plan mode MUST gate save_to_active_dataset=True
    gated_res = copilot_tool_catalog.execute(
        "predict_with_model",
        {"output_column": "churn_pred", "save_to_active_dataset": True},
        plan_ctx,
    )
    assert gated_res["ok"] is False
    assert gated_res["gated_in_plan"] is True
    assert "churn_pred" not in plan_ctx.df.columns

    # 4. Act mode scoring on active dataset with omitted model_id + save_to_active_dataset=True
    pred_act_res = copilot_tool_catalog.execute(
        "predict_with_model",
        {"output_column": "predicted_churn", "save_to_active_dataset": True},
        act_ctx,
    )
    assert pred_act_res["ok"] is True, pred_act_res
    pred_act_obs = pred_act_res["observation"]
    assert pred_act_obs["model_id"] == trained_model_id
    assert pred_act_obs["prediction_count"] == len(df)
    assert pred_act_obs["saved_to_active_dataset"] is True
    assert "predicted_churn" in act_ctx.df.columns
    assert len(act_ctx.df["predicted_churn"].dropna()) == len(df)
    assert "predicted_churn" in dataset_registry.get_dataframe(ds_id).columns

    receipt_id = pred_act_obs.get("receipt_id")
    assert receipt_id
    receipt = receipt_repo.get_receipt(receipt_id)
    assert receipt is not None
    assert receipt.task_name == "PREDICT_WITH_MODEL"
    assert verify_receipt(receipt).valid is True

    # 5. Missing feature column fails closed with MODEL_SCHEMA_MISMATCH
    bad_schema_res = copilot_tool_catalog.execute(
        "predict_with_model",
        {
            "rows": [{"tenure_months": 10.0, "monthly_fee": 99.0}],
            "save_to_active_dataset": False,
        },
        plan_ctx,
    )
    assert bad_schema_res["ok"] is False
    assert bad_schema_res["error_code"] == "MODEL_SCHEMA_MISMATCH"

    # 6. Additional hostile inputs fail closed
    empty_rows_res = copilot_tool_catalog.execute(
        "predict_with_model",
        {"rows": [], "save_to_active_dataset": False},
        plan_ctx,
    )
    assert empty_rows_res["ok"] is False
    assert empty_rows_res["error_code"] == "INVALID_INPUT_DATA"

    bad_combo_res = copilot_tool_catalog.execute(
        "predict_with_model",
        {"rows": new_rows, "save_to_active_dataset": True},
        act_ctx,
    )
    assert bad_combo_res["ok"] is False
    assert bad_combo_res["error_code"] == "INVALID_ARGUMENTS"

    missing_model_res = copilot_tool_catalog.execute(
        "predict_with_model",
        {"model_id": "nonexistent_model_999", "rows": new_rows, "save_to_active_dataset": False},
        plan_ctx,
    )
    assert missing_model_res["ok"] is False
    assert missing_model_res["error_code"] == "MODEL_NOT_FOUND"


# ---------------------------------------------------------------------------
# Feature 5: Built-in DS Skills Pack
# ---------------------------------------------------------------------------

def test_builtin_ds_skills_pack_loads_and_appears_in_prompt_catalog():
    expected_skills = (
        "churn-cohort-analysis",
        "time-series-forecast-checklist",
        "leakage-safe-automl",
        "financial-kpi-reconciliation",
    )
    catalog_text = skill_registry.format_prompt_catalog()
    assert catalog_text.startswith("Available Analytical & Agent Skills")

    plan_ctx = CopilotToolContext(mode="plan")
    list_res = copilot_tool_catalog.execute("list_skills", {}, plan_ctx)
    assert list_res["ok"] is True
    listed_names = {s["name"] for s in list_res["observation"]["skills"]}

    for skill_name in expected_skills:
        loaded = skill_registry.load_skill(skill_name)
        assert loaded is not None, f"Failed loading built-in skill '{skill_name}'"
        assert loaded["name"] == skill_name
        assert loaded["source"] == "builtin"
        assert loaded["description"].strip()
        assert len(loaded["instructions"].strip()) > 100
        assert Path(loaded["path"]).is_file()
        assert skill_name in catalog_text
        assert skill_name in listed_names

        tool_res = copilot_tool_catalog.execute("load_skill", {"name": skill_name}, plan_ctx)
        assert tool_res["ok"] is True, tool_res
        assert tool_res["observation"]["name"] == skill_name
        assert tool_res["observation"]["source"] == "builtin"
        assert tool_res["artifact"]["skill"]["name"] == skill_name
        assert tool_res["artifact"]["skill"]["source"] == "builtin"

    # Unknown skill fails closed
    missing_res = copilot_tool_catalog.execute("load_skill", {"name": "no-such-skill-xyz"}, plan_ctx)
    assert missing_res["ok"] is False
    assert missing_res["error_code"] == "SKILL_NOT_FOUND"

    # Verify Ollama tool schemas for all declared tools remain $ref/$defs free
    schemas = build_ollama_tool_schemas(list(COPILOT_TOOL_CATALOG.values()))
    serialized = json.dumps(schemas)
    assert '"$defs"' not in serialized
    assert '"$ref"' not in serialized


# ---------------------------------------------------------------------------
# Feature 6: Persistent Threads, Notebook/Script Export, & Ollama Hardware Advisor
# ---------------------------------------------------------------------------

def test_chat_threads_crud_and_adversarial_validation(isolated_api_client: Dict[str, Any]):
    client: TestClient = isolated_api_client["client"]
    headers: Dict[str, str] = isolated_api_client["headers"]
    threads_db: Path = isolated_api_client["threads_db"]

    # Auth enforcement
    assert client.get("/api/chat/threads").status_code == 401

    tid_a = f"thread-a-{uuid.uuid4().hex[:8]}"
    tid_b = f"thread-b-{uuid.uuid4().hex[:8]}"
    messages_a = [
        {"role": "user", "content": "Analyze churn by cohort"},
        {
            "role": "assistant",
            "content": "Completed cohort aggregation.",
            "toolCalls": [{"tool": "query_sql", "arguments": {"query": "SELECT 1 AS ok"}, "status": "completed"}],
        },
    ]

    # Create thread A & B
    create_a = client.post(
        "/api/chat/threads",
        headers=headers,
        json={
            "thread_id": tid_a,
            "title": "Churn Analysis — 日本語 & Café",
            "messages": messages_a,
            "dataset_id": "ds_alpha",
            "dataset_name": "churn.csv",
            "model": "qwen2.5:7b-instruct",
        },
    )
    assert create_a.status_code == 200, create_a.text
    assert threads_db.is_file()
    body_a = create_a.json()
    assert body_a["ok"] is True
    assert body_a["summary"]["message_count"] == 2
    assert body_a["thread"]["messages"] == messages_a
    created_at_orig = body_a["thread"]["created_at"]

    create_b = client.post(
        "/api/chat/threads",
        headers=headers,
        json={
            "thread_id": tid_b,
            "title": "Revenue Forecast",
            "messages": [{"role": "user", "content": "Forecast Q4"}],
            "dataset_id": "ds_beta",
        },
    )
    assert create_b.status_code == 200

    # List all & filter by dataset_id
    list_all = client.get("/api/chat/threads", headers=headers)
    assert list_all.status_code == 200
    assert list_all.json()["count"] == 2

    list_alpha = client.get("/api/chat/threads", params={"dataset_id": "ds_alpha"}, headers=headers)
    assert list_alpha.status_code == 200
    assert list_alpha.json()["count"] == 1
    assert list_alpha.json()["threads"][0]["thread_id"] == tid_a

    # Get thread by id
    get_a = client.get(f"/api/chat/threads/{tid_a}", headers=headers)
    assert get_a.status_code == 200
    assert get_a.json()["title"] == "Churn Analysis — 日本語 & Café"
    assert len(get_a.json()["messages"]) == 2

    # Upsert existing thread updates messages & title while preserving created_at
    updated_messages = messages_a + [{"role": "user", "content": "Export notebook"}]
    upsert_a = client.post(
        "/api/chat/threads",
        headers=headers,
        json={
            "thread_id": tid_a,
            "title": "Churn Analysis v2",
            "messages": updated_messages,
            "dataset_id": "ds_alpha",
        },
    )
    assert upsert_a.status_code == 200
    assert upsert_a.json()["thread"]["created_at"] == created_at_orig
    assert upsert_a.json()["thread"]["message_count"] == 3
    assert upsert_a.json()["thread"]["title"] == "Churn Analysis v2"

    # Delete thread -> 200, subsequent GET/DELETE -> 404
    del_a = client.delete(f"/api/chat/threads/{tid_a}", headers=headers)
    assert del_a.status_code == 200
    assert del_a.json()["deleted"] is True

    assert client.get(f"/api/chat/threads/{tid_a}", headers=headers).status_code == 404
    assert client.delete(f"/api/chat/threads/{tid_a}", headers=headers).status_code == 404
    assert client.get("/api/chat/threads/missing-thread-999", headers=headers).status_code == 404

    # Hostile invalid payloads -> 422
    for bad_payload in [
        {"thread_id": "   ", "title": "Valid", "messages": []},
        {"thread_id": "valid_id", "title": "   ", "messages": []},
        {"thread_id": "bad\x00id", "title": "Valid", "messages": []},
    ]:
        bad_resp = client.post("/api/chat/threads", headers=headers, json=bad_payload)
        assert bad_resp.status_code == 422


def test_export_notebook_ipynb_py_and_empty_steps_fail_closed(isolated_api_client: Dict[str, Any]):
    client: TestClient = isolated_api_client["client"]
    headers: Dict[str, str] = isolated_api_client["headers"]

    messages = [
        {"role": "user", "content": "Inspect top customers by revenue"},
        {
            "role": "assistant",
            "content": "Queried top customers and trained churn classifier.",
            "toolCalls": [
                {
                    "tool": "query_sql",
                    "status": "completed",
                    "arguments": {"query": "SELECT segment, SUM(revenue) AS total_rev FROM active_dataset GROUP BY 1"},
                    "summary": "Aggregated revenue by segment.",
                },
                {
                    "tool": "run_python",
                    "status": "completed",
                    "arguments": {"code": "top_val = float(df['revenue'].max())\nprint(top_val)"},
                    "summary": "Computed max revenue.",
                },
                {
                    "tool": "pivot_table",
                    "status": "completed",
                    "arguments": {"index": "segment", "columns": "region", "values": "revenue", "aggfunc": "sum"},
                    "summary": "Built revenue pivot.",
                },
                {
                    "tool": "run_python",
                    "status": "failed",
                    "arguments": {"code": "raise RuntimeError('should_not_be_exported')"},
                    "summary": "Failed attempt.",
                },
            ],
        },
    ]

    # 1. Export as nbformat 4.5 .ipynb
    nb_resp = client.post(
        "/api/chat/export-notebook",
        headers=headers,
        json={
            "messages": messages,
            "dataset_name": "sales_2026.csv",
            "title": "Sales Pipeline Audit",
            "format": "ipynb",
        },
    )
    assert nb_resp.status_code == 200, nb_resp.text
    nb_body = nb_resp.json()
    assert nb_body["ok"] is True
    assert nb_body["format"] == "ipynb"
    assert nb_body["filename"].endswith(".ipynb")
    assert nb_body["step_count"] == 3

    nb = nb_body["notebook"]
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    assert nb["metadata"]["kernelspec"]["language"] == "python"
    assert nb["metadata"]["datapilot"]["dataset_name"] == "sales_2026.csv"
    assert nb["metadata"]["datapilot"]["step_count"] == 3

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
    assert len(code_cells) == 4  # setup + 3 reproducible steps
    assert len(md_cells) == 4
    for cell in code_cells:
        src = "".join(cell["source"])
        assert "should_not_be_exported" not in src
        ast.parse(src)

    # 2. Export as valid .py script
    py_resp = client.post(
        "/api/chat/export-notebook",
        headers=headers,
        json={
            "messages": messages,
            "dataset_name": "sales_2026.csv",
            "title": "Sales Pipeline Audit",
            "format": "py",
        },
    )
    assert py_resp.status_code == 200, py_resp.text
    py_body = py_resp.json()
    assert py_body["ok"] is True
    assert py_body["format"] == "py"
    assert py_body["filename"].endswith(".py")
    assert py_body["step_count"] == 3
    script = py_body["script"]
    assert "should_not_be_exported" not in script
    assert "# %% Setup" in script
    assert "# %% Step 1:" in script
    ast.parse(script)

    # 3. Fail-closed 400 NO_EXPORTABLE_STEPS on empty / non-code messages / missing run_id
    for empty_payload in [
        {"messages": [], "format": "ipynb"},
        {"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi!"}], "format": "py"},
        {"run_id": "nonexistent-run-id", "messages": None, "format": "ipynb"},
    ]:
        empty_resp = client.post("/api/chat/export-notebook", headers=headers, json=empty_payload)
        assert empty_resp.status_code == 400, f"Expected 400 for {empty_payload}, got {empty_resp.status_code}"
        assert empty_resp.json()["detail"]["code"] == "NO_EXPORTABLE_STEPS"


def test_ollama_recommendations_and_model_pull_guards(
    isolated_api_client: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
):
    client: TestClient = isolated_api_client["client"]
    headers: Dict[str, str] = isolated_api_client["headers"]

    # 1. GET /api/ollama/recommendations returns real RAM telemetry & tiered recommendations
    rec_resp = client.get("/api/ollama/recommendations", headers=headers)
    assert rec_resp.status_code == 200, rec_resp.text
    rec_data = rec_resp.json()
    assert "memory" in rec_data
    assert set(["total_gb", "available_gb", "used_percent"]).issubset(set(rec_data["memory"].keys()))
    assert rec_data["ram_tier"] in {"compact", "balanced", "high_capacity"}
    assert len(rec_data["recommendations"]) >= 3
    for item in rec_data["recommendations"]:
        assert {"model_name", "tier", "min_ram_gb", "size_gb_approx", "reason", "installed", "recommended", "active"}.issubset(
            set(item.keys())
        )

    # Deterministic RAM-tier mapping verification across compact / balanced / high_capacity
    import backend.api.ollama as ollama_api

    for sim_avail, expected_tier in [(4.0, "compact"), (10.0, "balanced"), (24.0, "high_capacity")]:
        monkeypatch.setattr(
            ollama_api,
            "_get_memory_telemetry",
            lambda avail=sim_avail: {"total_gb": 32.0, "available_gb": avail, "used_percent": 50},
        )
        r = client.get("/api/ollama/recommendations", headers=headers)
        assert r.status_code == 200
        body = r.json()
        assert body["ram_tier"] == expected_tier
        assert any(m["recommended"] and m["tier"] == expected_tier for m in body["recommendations"])
        assert all(m["recommended"] == (m["tier"] == expected_tier) for m in body["recommendations"])

    # 2. POST /api/ollama/model/pull blocks air-gapped downloads with 403 AIRGAP_BLOCKED
    assert network_policy_manager.get_policy()["air_gap_mode"] is True
    pull_airgap = client.post(
        "/api/ollama/model/pull",
        headers=headers,
        json={"model_name": "qwen2.5:3b-instruct"},
    )
    assert pull_airgap.status_code == 403, pull_airgap.text
    assert pull_airgap.json()["code"] == "AIRGAP_BLOCKED"
    audit_entries = network_policy_manager.get_audit_log()
    assert any(e["target"] == "qwen2.5:3b-instruct" and e["status"] == "blocked" for e in audit_entries)

    # 3. POST /api/ollama/model/pull rejects path traversal & malformed model names with 400 INVALID_MODEL_NAME
    for bad_name in [
        "../../bad",
        "../evil:latest",
        "http://evil.example/model",
        "/etc/passwd",
        "-rf",
        "a",
        "",
        "model;rm -rf /",
    ]:
        bad_pull = client.post(
            "/api/ollama/model/pull",
            headers=headers,
            json={"model_name": bad_name},
        )
        assert bad_pull.status_code == 400, f"{bad_name!r} -> {bad_pull.status_code} {bad_pull.text}"
        assert bad_pull.json()["code"] == "INVALID_MODEL_NAME"
