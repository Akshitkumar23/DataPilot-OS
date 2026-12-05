"""
DataPilot OS — UX Phase 4 Run Control Tests:
Checkpointed Safe Pause, Idempotent Step-Level Parameter-Edit Retry,
Dataset Version Conflict Protection, and Concurrent Deduplication.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
from fastapi.testclient import TestClient

from backend.agent import copilot_tools
from backend.agent.copilot_agent import (
    _build_system_prompt,
    _strip_placeholder_markdown_images,
    copilot_react_agent,
)
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.api.chat import _get_investigation_store
from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.core.run_events import RunExecutionManager, dataset_version_manager, run_execution_manager
from backend.intelligence.ollama_service import ollama_service
from backend.main import app


def _parse_sse_events(raw_text: str):
    events = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        data_line = next((l for l in block.splitlines() if l.startswith("data: ")), None)
        if data_line:
            events.append(json.loads(data_line[6:]))
    return events


def _register_test_dataset(ds_id: str, df: pd.DataFrame, name: str = "run_ctrl.csv") -> None:
    dataset_registry.register(
        ds_id,
        DatasetEntry(
            dataset_id=ds_id,
            name=name,
            file_path=name,
            format="csv",
            row_count=len(df),
            column_count=len(df.columns),
            knowledge_model={"columns": list(df.columns)},
            loaded_at=datetime.now(timezone.utc).isoformat(),
            file_hash=f"hash_{ds_id}",
        ),
    )
    dataset_registry._dataframes_cache[ds_id] = df.copy(deep=True)
    dataset_registry.set_active(ds_id)
    dataset_version_manager._histories.pop(ds_id, None)
    dataset_version_manager.ensure_baseline(ds_id, df, dataset_name=name)


def test_pause_at_safe_checkpoint_and_clear_pause(monkeypatch):
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "ux-p4-run-ctrl-token")
    monkeypatch.delenv("DATAPILOT_DATA_DIR", raising=False)
    headers = {"Authorization": "Bearer ux-p4-run-ctrl-token"}

    ds_id = "ux_p4_pause_ds"
    df = pd.DataFrame({"x": [10, 20, 30]})
    run_id = f"run-p4-pause-{uuid.uuid4().hex[:8]}"
    run_execution_manager.clear_pause(run_id)
    orig_policy = workspace_registry.get_policy()
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    try:
        # Direct agent unit verification at turn 1 boundary
        direct_events = list(
            copilot_react_agent.run_stream(
                query="Count rows",
                df=df,
                dataset_id=ds_id,
                mode="act",
                pause_check=lambda: True,
            )
        )
        assert direct_events[-1] == {
            "type": "paused",
            "answer": "Execution paused at safe checkpoint.",
            "checkpoint": {"turn": 1, "executed_steps": 0},
        }

        # Stream verification: Turn 1 runs query_sql, requests pause before Turn 2 -> pauses cleanly at Turn 2 checkpoint
        turns = {"n": 0}
        with TestClient(app) as client:
            _register_test_dataset(ds_id, df)
            try:
                def fake_stream(request):
                    turns["n"] += 1
                    if turns["n"] == 1:
                        pause_res = client.post(f"/api/runs/{run_id}/pause", headers=headers)
                        assert pause_res.status_code == 200
                        assert pause_res.json()["status"] == "pause_requested"
                        assert run_execution_manager.is_paused(run_id) is True
                        store_task = _get_investigation_store().resume_task(run_id)
                        assert store_task is not None
                        assert store_task["status"] == "pause_requested"

                        yield {
                            "type": "message",
                            "content": "",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "query_sql",
                                        "arguments": {"query": "SELECT COUNT(*) AS n FROM active_dataset"},
                                    },
                                }],
                            },
                            "metrics": {"model_used": "qwen2.5:3b-instruct"},
                        }
                    else:
                        raise AssertionError("Turn 2 should not execute after pause was requested before turn boundary")

                monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream)

                res = client.post(
                    "/api/chat/stream",
                    json={"query": "Count rows with SQL", "dataset_id": ds_id, "mode": "act", "request_id": run_id},
                    headers=headers,
                )
                assert res.status_code == 200
                events = _parse_sse_events(res.text)
                ev_types = [e.get("event_type") or e.get("type") for e in events]

                assert "tool_call_completed" in ev_types
                assert "run_paused" in ev_types
                assert "run_completed" not in ev_types
                assert turns["n"] == 1

                paused_evt = next(e for e in events if (e.get("event_type") or e.get("type")) == "run_paused")
                assert paused_evt["payload"]["checkpoint"] == {"turn": 2, "executed_steps": 1}

                store_task_after = _get_investigation_store().resume_task(run_id)
                assert store_task_after is not None
                assert store_task_after["status"] == "paused"
                assert run_execution_manager.is_paused(run_id) is True

                cleared = run_execution_manager.clear_pause(run_id)
                assert cleared["paused"] is False
                assert run_execution_manager.is_paused(run_id) is False
                assert _get_investigation_store().resume_task(run_id)["status"] == "running"
            finally:
                run_execution_manager.clear_pause(run_id)
                dataset_registry.unregister(ds_id)
                dataset_version_manager._histories.pop(ds_id, None)
    finally:
        workspace_registry.set_policy(orig_policy)


def test_retry_step_with_edited_params_succeeds(monkeypatch):
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "ux-p4-run-ctrl-token")
    monkeypatch.delenv("DATAPILOT_DATA_DIR", raising=False)
    headers = {"Authorization": "Bearer ux-p4-run-ctrl-token"}

    ds_id = "ux_p4_retry_ds"
    df = pd.DataFrame({"revenue": [100, 250, 150], "region": ["US", "EU", "US"]})
    run_id = f"run-p4-retry-{uuid.uuid4().hex[:8]}"
    turns = {"n": 0}

    def fake_failing_stream(request):
        turns["n"] += 1
        if turns["n"] == 1:
            yield {
                "type": "message",
                "content": "",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c_fail",
                        "type": "function",
                        "function": {
                            "name": "query_sql",
                            "arguments": {"query": "SELECT missing_col FROM active_dataset"},
                        },
                    }],
                },
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
        else:
            yield {"type": "token", "text": "Initial SQL query failed on missing_col."}
            yield {
                "type": "message",
                "content": "Initial SQL query failed on missing_col.",
                "message": {"role": "assistant", "content": "Initial SQL query failed on missing_col."},
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_failing_stream)
    orig_policy = workspace_registry.get_policy()
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    try:
        with TestClient(app) as client:
            _register_test_dataset(ds_id, df, name="sales_p4.csv")
            try:
                stream_res = client.post(
                    "/api/chat/stream",
                    json={"query": "Total revenue", "dataset_id": ds_id, "mode": "act", "request_id": run_id},
                    headers=headers,
                )
                assert stream_res.status_code == 200
                stream_events = _parse_sse_events(stream_res.text)
                failed_evt = next(e for e in stream_events if (e.get("event_type") or e.get("type")) == "step_failed")
                step_id = failed_evt["step_id"]

                retry_res = client.post(
                    f"/api/runs/{run_id}/retry-step",
                    json={
                        "step_id": step_id,
                        "arguments": {"query": "SELECT SUM(revenue) AS total_rev FROM active_dataset"},
                        "dataset_version": "v1",
                    },
                    headers=headers,
                )
                assert retry_res.status_code == 200
                body = retry_res.json()
                assert body["ok"] is True
                assert body["run_id"] == run_id
                assert body["step_id"] == step_id
                assert body["tool_id"] == "query_sql"
                assert body["deduplicated"] is False
                assert body["result"]["sample_rows"][0]["total_rev"] == 500

                persisted = client.get(f"/api/runs/{run_id}/events", headers=headers).json()["events"]
                kinds = [e["kind"] for e in persisted]
                assert "step_started" in kinds
                assert "tool_call_completed" in kinds
            finally:
                dataset_registry.unregister(ds_id)
                dataset_version_manager._histories.pop(ds_id, None)
    finally:
        workspace_registry.set_policy(orig_policy)


def test_retry_step_rejects_stale_dataset_version_409(monkeypatch):
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "ux-p4-run-ctrl-token")
    headers = {"Authorization": "Bearer ux-p4-run-ctrl-token"}

    ds_id = "ux_p4_stale_ds"
    df_v1 = pd.DataFrame({"val": [10.0, None, 30.0]})
    df_v2 = pd.DataFrame({"val": [10.0, 20.0, 30.0]})
    run_id = f"run-p4-stale-{uuid.uuid4().hex[:8]}"

    with TestClient(app) as client:
        _register_test_dataset(ds_id, df_v1, name="stale_test.csv")
        try:
            run_execution_manager.start_run(run_id, query="Query val", mode="act", dataset_id=ds_id)
            run_execution_manager.emit_event(
                run_id,
                "run_started",
                status="running",
                payload={"query": "Query val", "dataset_id": ds_id, "dataset_version": "v1"},
            )
            run_execution_manager.emit_event(
                run_id,
                "step_failed",
                status="failed",
                step_id="step_1",
                tool_id="query_sql",
                payload={
                    "arguments": {"query": "SELECT bad_col FROM active_dataset"},
                    "error": "bad_col missing",
                    "dataset_id": ds_id,
                    "dataset_version": "v1",
                },
            )

            # 1. Explicit stale version in request body while dataset is at v1 -> 409
            r_bad_req_ver = client.post(
                f"/api/runs/{run_id}/retry-step",
                json={
                    "step_id": "step_1",
                    "arguments": {"query": "SELECT COUNT(*) AS n FROM active_dataset"},
                    "dataset_version": "v0",
                },
                headers=headers,
            )
            assert r_bad_req_ver.status_code == 409
            assert r_bad_req_ver.json()["detail"]["code"] == "DATASET_VERSION_MISMATCH"

            # 2. Mutate dataset version to v2 -> retry with v1 (or omitted version) must fail closed with 409
            dataset_version_manager.record_mutation(
                ds_id,
                dataset_name="stale_test.csv",
                df_before=df_v1,
                df_after=df_v2,
                operation="impute_median",
                parameters={"columns": ["val"]},
                columns=["val"],
                run_id="other-run",
            )
            dataset_registry.update_dataframe(ds_id, df_v2)

            r_mutated = client.post(
                f"/api/runs/{run_id}/retry-step",
                json={
                    "step_id": "step_1",
                    "arguments": {"query": "SELECT COUNT(*) AS n FROM active_dataset"},
                    "dataset_version": "v1",
                },
                headers=headers,
            )
            assert r_mutated.status_code == 409
            assert r_mutated.json()["detail"]["code"] == "DATASET_VERSION_MISMATCH"

            r_mutated_omit = client.post(
                f"/api/runs/{run_id}/retry-step",
                json={
                    "step_id": "step_1",
                    "arguments": {"query": "SELECT COUNT(*) AS n FROM active_dataset"},
                },
                headers=headers,
            )
            assert r_mutated_omit.status_code == 409
            assert r_mutated_omit.json()["detail"]["code"] == "DATASET_VERSION_MISMATCH"
        finally:
            dataset_registry.unregister(ds_id)
            dataset_version_manager._histories.pop(ds_id, None)


def test_retry_step_idempotency_and_concurrency(monkeypatch):
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "ux-p4-run-ctrl-token")
    headers = {"Authorization": "Bearer ux-p4-run-ctrl-token"}

    ds_id = "ux_p4_idem_ds"
    df_orig = pd.DataFrame({"val": [1.0, None, 3.0]})
    run_id = f"run-p4-idem-{uuid.uuid4().hex[:8]}"

    call_counter = {"count": 0}
    orig_exec = copilot_tools.validate_and_execute_copilot_tool

    def counted_exec(name, raw_arguments, context):
        call_counter["count"] += 1
        time.sleep(0.03)
        return orig_exec(name, raw_arguments, context)

    monkeypatch.setattr(copilot_tools, "validate_and_execute_copilot_tool", counted_exec)

    with TestClient(app) as client:
        _register_test_dataset(ds_id, df_orig, name="idem_test.csv")
        try:
            run_execution_manager.start_run(run_id, query="Impute val", mode="act", dataset_id=ds_id)
            run_execution_manager.record_failed_step(
                run_id,
                "step_1",
                tool_id="clean_nulls",
                arguments={"method": "impute_median", "columns": ["typo_col"]},
                error="Column typo_col not found",
                dataset_id=ds_id,
                dataset_version="v1",
            )
            # Also record a read-only failed step to test implicit args-hash idempotency
            run_execution_manager.record_failed_step(
                run_id,
                "step_2",
                tool_id="query_sql",
                arguments={"query": "SELECT bad FROM active_dataset"},
                error="bad not found",
                dataset_id=ds_id,
                dataset_version="v1",
            )

            # 1. Explicit idempotency_key: concurrent duplicate requests must execute tool ONCE
            payload = {
                "step_id": "step_1",
                "arguments": {"columns": ["val"]},
                "idempotency_key": "idem-clean-001",
                "dataset_version": "v1",
            }
            with ThreadPoolExecutor(max_workers=3) as pool:
                futs = [
                    pool.submit(client.post, f"/api/runs/{run_id}/retry-step", json=payload, headers=headers)
                    for _ in range(3)
                ]
                responses = [f.result() for f in futs]

            assert all(r.status_code == 200 for r in responses)
            bodies = [r.json() for r in responses]
            assert call_counter["count"] == 1
            assert sum(1 for b in bodies if b["deduplicated"] is False) == 1
            assert sum(1 for b in bodies if b["deduplicated"] is True) == 2
            assert all(b["ok"] is True for b in bodies)
            assert dataset_registry.get_dataframe(ds_id)["val"].isna().sum() == 0

            # Subsequent duplicate retry with same key also deduplicates even though dataset moved to v2
            dup_res = client.post(f"/api/runs/{run_id}/retry-step", json=payload, headers=headers)
            assert dup_res.status_code == 200
            assert dup_res.json()["deduplicated"] is True
            assert call_counter["count"] == 1

            # Reset dataset back to v1 for implicit args-hash test on step_2 (update version history cleanly)
            dataset_version_manager.undo(ds_id)
            run_execution_manager.record_failed_step(
                run_id,
                "step_2",
                tool_id="query_sql",
                arguments={"query": "SELECT bad FROM active_dataset"},
                error="bad not found",
                dataset_id=ds_id,
                dataset_version="v1",
            )
            ro_payload = {
                "step_id": "step_2",
                "arguments": {"query": "SELECT COUNT(*) AS n FROM active_dataset"},
            }
            r1 = client.post(f"/api/runs/{run_id}/retry-step", json=ro_payload, headers=headers)
            r2 = client.post(f"/api/runs/{run_id}/retry-step", json=ro_payload, headers=headers)
            assert r1.status_code == 200 and r1.json()["deduplicated"] is False
            assert r2.status_code == 200 and r2.json()["deduplicated"] is True
            assert call_counter["count"] == 2
        finally:
            dataset_registry.unregister(ds_id)
            dataset_version_manager._histories.pop(ds_id, None)


def test_retry_step_adversarial_not_found_and_validation(monkeypatch):
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "ux-p4-run-ctrl-token")
    headers = {"Authorization": "Bearer ux-p4-run-ctrl-token"}

    with TestClient(app) as client:
        # Unknown run/step -> 404
        r_missing = client.post(
            "/api/runs/nonexistent-run/retry-step",
            json={"step_id": "step_99"},
            headers=headers,
        )
        assert r_missing.status_code == 404
        assert r_missing.json()["detail"]["code"] == "FAILED_STEP_NOT_FOUND"

        # Existing run with a SUCCEEDED step (not failed) -> 404
        run_id = f"run-p4-succeeded-{uuid.uuid4().hex[:8]}"
        run_execution_manager.start_run(run_id, query="List datasets", mode="act", dataset_id=None)
        run_execution_manager.emit_event(
            run_id,
            "tool_call_completed",
            status="succeeded",
            step_id="step_1",
            tool_id="list_datasets",
            payload={"ok": True},
        )
        r_not_failed = client.post(
            f"/api/runs/{run_id}/retry-step",
            json={"step_id": "step_1"},
            headers=headers,
        )
        assert r_not_failed.status_code == 404
        assert r_not_failed.json()["detail"]["code"] == "FAILED_STEP_NOT_FOUND"

        # Whitespace step_id -> 400
        r_blank = client.post(
            f"/api/runs/{run_id}/retry-step",
            json={"step_id": "   "},
            headers=headers,
        )
        assert r_blank.status_code == 400
        assert r_blank.json()["detail"]["code"] == "INVALID_RETRY_REQUEST"

        # Fresh RunExecutionManager instance recovers failed step & pause state from InvestigationStore
        rec_run_id = f"run-p4-recover-{uuid.uuid4().hex[:8]}"
        run_execution_manager.start_run(rec_run_id, query="Recover test", mode="act", dataset_id=None)
        run_execution_manager.request_pause(rec_run_id)
        run_execution_manager.emit_event(
            rec_run_id,
            "step_failed",
            status="failed",
            step_id="step_1",
            tool_id="list_datasets",
            payload={"arguments": {"include_profiles": False}, "error": "transient error"},
        )
        fresh_mgr = RunExecutionManager(store_provider=_get_investigation_store)
        assert fresh_mgr.is_paused(rec_run_id) is True
        prep = fresh_mgr.prepare_step_retry(rec_run_id, "step_1", edited_arguments={"include_profiles": True})
        assert prep["ok"] is True
        assert prep["tool_id"] == "list_datasets"
        assert prep["arguments"] == {"include_profiles": True}
        fresh_mgr.clear_pause(rec_run_id)
        assert fresh_mgr.is_paused(rec_run_id) is False


def test_connect_dataset_resolves_already_loaded_dataset_without_disk_lookup(monkeypatch):
    import backend.api.datasets as datasets_api

    ds_id = f"ds_seoul_{uuid.uuid4().hex[:8]}"
    df = pd.DataFrame({
        "hour": [0, 1, 2],
        "rented_bike_count": [254, 204, 173],
        "season": ["Winter", "Winter", "Winter"],
    })
    _register_test_dataset(ds_id, df, name="seoul_bike_for_datapilot.csv")
    # Point entry.file_path to a non-existent virtual path so disk resolution would fail if reached
    dataset_registry.get(ds_id).file_path = "/virtual/uploads/seoul_bike_for_datapilot.csv"

    try:
        def _fail_if_called(raw):
            raise AssertionError(f"sanitize_dataset_path should not be called for already-loaded dataset: {raw}")

        monkeypatch.setattr(datasets_api, "sanitize_dataset_path", _fail_if_called)

        for candidate in (
            "seoul_bike_for_datapilot.csv",
            "C:/missing_dir/SEOUL_BIKE_FOR_DATAPILOT.CSV",
            "seoul_bike_for_datapilot",
            ds_id,
        ):
            ctx = {"act_approved": True}
            obs, artifacts = copilot_tools.validate_and_execute_copilot_tool(
                "connect_dataset",
                {"file_path": candidate},
                ctx,
            )
            assert obs["ok"] is True
            assert obs["already_loaded"] is True
            assert obs["dataset_id"] == ds_id
            assert obs["dataset_name"] == "seoul_bike_for_datapilot.csv"
            assert obs["row_count"] == 3
            assert obs["column_count"] == 3
            assert obs["columns"] == ["hour", "rented_bike_count", "season"]
            assert ctx["dataset_id"] == ds_id
            assert ctx["dataset_name"] == "seoul_bike_for_datapilot.csv"
            assert ctx["df"] is not None and len(ctx["df"]) == 3
            assert artifacts["dataset_updated"] is True

        # Restore sanitize_dataset_path and verify truly missing & sensitive paths still fail closed
        monkeypatch.undo()
        obs_missing, _ = copilot_tools.validate_and_execute_copilot_tool(
            "connect_dataset",
            {"file_path": "definitely_missing_file.csv"},
            {"act_approved": True},
        )
        assert obs_missing["ok"] is False
        assert "Dataset file or data folder not found" in obs_missing["error"]

        obs_sys, _ = copilot_tools.validate_and_execute_copilot_tool(
            "connect_dataset",
            {"file_path": r"C:\Windows\System32\drivers\etc\hosts"},
            {"act_approved": True},
        )
        assert obs_sys["ok"] is False
        assert obs_sys["error_code"] == "ACCESS_DENIED"
    finally:
        dataset_registry.unregister(ds_id)
        dataset_version_manager._histories.pop(ds_id, None)


def test_query_sql_normalizes_loaded_dataset_name_and_stem():
    ds_id = f"ds_seoul_sql_{uuid.uuid4().hex[:8]}"
    df = pd.DataFrame({
        "hour": [0, 1, 2, 3],
        "rented_bike_count": [254, 204, 173, 100],
        "season": ["Winter", "Winter", "Spring", "Spring"],
        "seoul_bike_for_datapilot": ["tag_a", "tag_b", "tag_c", "tag_d"],
    })
    _register_test_dataset(ds_id, df, name="seoul_bike_for_datapilot.csv")

    try:
        # 1. End-to-end from empty context: connect_dataset -> query_sql using filename / stem / JOIN / quoted name
        ctx = {"act_approved": True}
        obs_conn, _ = copilot_tools.validate_and_execute_copilot_tool(
            "connect_dataset",
            {"file_path": "seoul_bike_for_datapilot.csv"},
            ctx,
        )
        assert obs_conn["ok"] is True and obs_conn["already_loaded"] is True

        # FROM <dataset_name>
        obs_full, art_full = copilot_tools.validate_and_execute_copilot_tool(
            "query_sql",
            {"query": "SELECT COUNT(*) AS n, SUM(rented_bike_count) AS total FROM seoul_bike_for_datapilot.csv"},
            ctx,
        )
        assert obs_full["ok"] is True, obs_full
        assert obs_full["sample_rows"][0]["n"] == 4
        assert obs_full["sample_rows"][0]["total"] == 731
        assert "FROM active_dataset" in art_full["sql"]

        # FROM <dataset_stem>
        obs_stem, art_stem = copilot_tools.validate_and_execute_copilot_tool(
            "query_sql",
            {"query": "SELECT season, SUM(rented_bike_count) AS bikes FROM seoul_bike_for_datapilot GROUP BY season ORDER BY bikes DESC"},
            ctx,
        )
        assert obs_stem["ok"] is True, obs_stem
        assert obs_stem["sample_rows"][0]["season"] == "Winter"
        assert obs_stem["sample_rows"][0]["bikes"] == 458
        assert "FROM active_dataset" in art_stem["sql"]

        # JOIN <dataset_name> and <dataset_stem>
        obs_join, art_join = copilot_tools.validate_and_execute_copilot_tool(
            "query_sql",
            {
                "query": (
                    "SELECT COUNT(*) AS matched "
                    "FROM seoul_bike_for_datapilot.csv a "
                    "JOIN seoul_bike_for_datapilot b ON a.hour = b.hour "
                    "WHERE a.season = 'Winter'"
                )
            },
            ctx,
        )
        assert obs_join["ok"] is True, obs_join
        assert obs_join["sample_rows"][0]["matched"] == 2
        assert "FROM active_dataset a JOIN active_dataset b" in art_join["sql"]

        # Quoted dataset filename + quoted column identifier & literal preservation
        obs_quoted, art_quoted = copilot_tools.validate_and_execute_copilot_tool(
            "query_sql",
            {
                "query": (
                    'SELECT "seoul_bike_for_datapilot" AS col_tag, rented_bike_count '
                    'FROM "seoul_bike_for_datapilot.csv" '
                    "WHERE season != 'seoul_bike_for_datapilot.csv' "
                    "ORDER BY hour LIMIT 1"
                )
            },
            ctx,
        )
        assert obs_quoted["ok"] is True, obs_quoted
        assert obs_quoted["sample_rows"][0]["col_tag"] == "tag_a"
        assert '"seoul_bike_for_datapilot" AS col_tag' in art_quoted["sql"]
        assert "'seoul_bike_for_datapilot.csv'" in art_quoted["sql"]

        # CTE preservation + active_dataset preservation
        obs_cte, art_cte = copilot_tools.validate_and_execute_copilot_tool(
            "query_sql",
            {
                "query": (
                    "WITH summary AS (SELECT season, rented_bike_count FROM seoul_bike_for_datapilot.csv) "
                    "SELECT COUNT(*) AS n FROM summary"
                )
            },
            ctx,
        )
        assert obs_cte["ok"] is True, obs_cte
        assert obs_cte["sample_rows"][0]["n"] == 4
        assert "FROM summary" in art_cte["sql"]

        obs_active, art_active = copilot_tools.validate_and_execute_copilot_tool(
            "query_sql",
            {"query": "SELECT COUNT(*) AS n FROM active_dataset"},
            ctx,
        )
        assert obs_active["ok"] is True
        assert obs_active["sample_rows"][0]["n"] == 4
        assert "FROM active_dataset" in art_active["sql"]

        # Unknown table must NOT be silently rewritten to active_dataset
        obs_bad_tbl, _ = copilot_tools.validate_and_execute_copilot_tool(
            "query_sql",
            {"query": "SELECT * FROM totally_unrelated_missing_table"},
            ctx,
        )
        assert obs_bad_tbl["ok"] is False
    finally:
        dataset_registry.unregister(ds_id)
        dataset_version_manager._histories.pop(ds_id, None)


def test_query_sql_normalizes_date_format_and_underscore_columns(caplog):
    ds_id = f"ds_seoul_dialect_{uuid.uuid4().hex[:8]}"
    df = pd.DataFrame({
        "Date": ["2017-12-01", "2017-12-02", "2017-12-03", "2017-12-04"],
        "Rented Bike Count": [254, 204, None, 173],
        "Functioning Day": ["Yes", "Yes", "No", "Yes"],
        "Temperature(°C)": [-5.2, -5.5, 0.0, 2.5],
        "Hour": [0, 1, 2, 3],
    })
    _register_test_dataset(ds_id, df, name="seoul_bike_for_datapilot.csv")

    try:
        ctx = {"act_approved": True, "df": df, "dataset_id": ds_id, "dataset_name": "seoul_bike_for_datapilot.csv"}
        with caplog.at_level(logging.INFO, logger="backend.agent.copilot_tools"):
            # 1. DATE_FORMAT(Date, 'DD/MM/YYYY') + IFNULL + underscore-to-space columns + table stem
            obs, art = copilot_tools.validate_and_execute_copilot_tool(
                "query_sql",
                {
                    "query": (
                        "SELECT DATE_FORMAT(Date, 'DD/MM/YYYY') AS fmt_date, "
                        "IFNULL(Rented_Bike_Count, 0) AS bikes "
                        "FROM seoul_bike_for_datapilot.csv "
                        "WHERE Functioning_Day = 'Yes' "
                        "ORDER BY Hour"
                    )
                },
                ctx,
            )
            assert obs["ok"] is True, obs
            assert obs["row_count"] == 3
            assert obs["sample_rows"][0]["fmt_date"] == "01/12/2017"
            assert obs["sample_rows"][0]["bikes"] == 254
            assert (
                "STRFTIME(COALESCE(TRY_CAST(Date AS TIMESTAMP), "
                "TRY_STRPTIME(CAST(Date AS VARCHAR), '%d/%m/%Y'), "
                "TRY_STRPTIME(CAST(Date AS VARCHAR), '%Y-%m-%d')), '%d/%m/%Y')"
            ) in art["sql"]
            assert 'COALESCE("Rented Bike Count", 0)' in art["sql"]
            assert '"Functioning Day" = \'Yes\'' in art["sql"]
            assert "[query_sql] executing:" in caplog.text

            # 2. Case-insensitive date_format with existing '%', NVL, alias qualification, and symbol column
            obs2, art2 = copilot_tools.validate_and_execute_copilot_tool(
                "query_sql",
                {
                    "query": (
                        "SELECT date_format(Date, '%Y-%m') AS ym, "
                        "NVL(b.Rented_Bike_Count, 0) AS bikes, "
                        "b.Temperature_C "
                        "FROM active_dataset b WHERE b.Hour = 2"
                    )
                },
                ctx,
            )
            assert obs2["ok"] is True, obs2
            assert obs2["sample_rows"][0]["ym"] == "2017-12"
            assert obs2["sample_rows"][0]["bikes"] == 0
            assert obs2["sample_rows"][0]["Temperature(°C)"] == 0.0
            assert (
                "STRFTIME(COALESCE(TRY_CAST(Date AS TIMESTAMP), "
                "TRY_STRPTIME(CAST(Date AS VARCHAR), '%d/%m/%Y'), "
                "TRY_STRPTIME(CAST(Date AS VARCHAR), '%Y-%m-%d')), '%Y-%m')"
            ) in art2["sql"]
            assert 'COALESCE(b."Rented Bike Count", 0)' in art2["sql"]

            # 3. Nested DATE_FORMAT + string literal preservation + keyword preservation + EXTRACT(YEAR FROM ...)
            obs3, art3 = copilot_tools.validate_and_execute_copilot_tool(
                "query_sql",
                {
                    "query": (
                        "SELECT DATE_FORMAT(IFNULL(Date, '2017-12-01'), 'YYYY-MM-DD HH:MI:SS') AS ts_str, "
                        "EXTRACT(YEAR FROM TRY_CAST(Date AS TIMESTAMP)) AS yr, "
                        "'Rented_Bike_Count' AS lit_col, "
                        "'DATE_FORMAT(Date, ''DD/MM/YYYY'')' AS lit_fn, "
                        '"Rented Bike Count" AS already_quoted '
                        "FROM active_dataset WHERE Hour = 0"
                    )
                },
                ctx,
            )
            assert obs3["ok"] is True, obs3
            assert obs3["sample_rows"][0]["ts_str"] == "2017-12-01 00:00:00"
            assert obs3["sample_rows"][0]["yr"] == 2017
            assert obs3["sample_rows"][0]["lit_col"] == "Rented_Bike_Count"
            assert obs3["sample_rows"][0]["lit_fn"] == "DATE_FORMAT(Date, 'DD/MM/YYYY')"
            assert obs3["sample_rows"][0]["already_quoted"] == 254
            assert (
                "STRFTIME(COALESCE(TRY_CAST(COALESCE(Date, '2017-12-01') AS TIMESTAMP), "
                "TRY_STRPTIME(CAST(COALESCE(Date, '2017-12-01') AS VARCHAR), '%d/%m/%Y'), "
                "TRY_STRPTIME(CAST(COALESCE(Date, '2017-12-01') AS VARCHAR), '%Y-%m-%d')), '%Y-%m-%d %H:%M:%S')"
            ) in art3["sql"]

            # 4. Function-call token( is NOT rewritten as column, and failing SQL logs warning
            obs_fn_fail, _ = copilot_tools.validate_and_execute_copilot_tool(
                "query_sql",
                {"query": "SELECT Rented_Bike_Count(Hour) FROM active_dataset"},
                ctx,
            )
            assert obs_fn_fail["ok"] is False
            assert "[query_sql] failed:" in caplog.text

            norm_fn = copilot_tools._normalize_active_dataset_sql(
                "SELECT Rented_Bike_Count(Hour) FROM active_dataset",
                df=df,
            )
            assert '"Rented Bike Count"(' not in norm_fn
            assert "Rented_Bike_Count(Hour)" in norm_fn
    finally:
        dataset_registry.unregister(ds_id)
        dataset_version_manager._histories.pop(ds_id, None)


def test_normalize_column_ambiguity_and_direct_match_safety():
    df = pd.DataFrame({
        "Col A": [1, 2],
        "Col-A": [10, 20],
        "exact_col": [100, 200],
        "Unique Space Col": [7, 8],
    })
    ctx = {"act_approved": True, "df": df, "dataset_id": "ds_ambig", "dataset_name": "ambig.csv"}

    # Direct column match stays unquoted; unique underscore->space column is quoted
    obs_ok, art_ok = copilot_tools.validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "SELECT exact_col, Unique_Space_Col FROM active_dataset ORDER BY exact_col"},
        ctx,
    )
    assert obs_ok["ok"] is True, obs_ok
    assert obs_ok["sample_rows"][0] == {"exact_col": 100, "Unique Space Col": 7}
    assert 'SELECT exact_col, "Unique Space Col"' in art_ok["sql"]

    # Ambiguous canonical match ('Col A' vs 'Col-A') must NOT silently guess
    obs_ambig, _ = copilot_tools.validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "SELECT Col_A FROM active_dataset"},
        ctx,
    )
    assert obs_ambig["ok"] is False


def test_copilot_agent_system_prompt_and_activity_logging(monkeypatch, caplog):
    prompt = _build_system_prompt("Active Columns: Date (object), Rented Bike Count (int64)")
    assert "double-quote" in prompt.lower()
    assert "backtick" in prompt.lower()
    assert "aggregate_or_group" in prompt
    assert "Rented Bike Count" in prompt
    assert "STRFTIME" in prompt
    assert "STRPTIME" in prompt
    assert "DATE_TRUNC" in prompt
    assert "DATE_FORMAT" in prompt

    df = pd.DataFrame({
        "Date": ["2017-12-01", "2017-12-01"],
        "Rented Bike Count": [254, 204],
    })
    turns = {"n": 0}

    def fake_stream(request):
        turns["n"] += 1
        if turns["n"] == 1:
            yield {
                "type": "message",
                "content": "",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_sql_1",
                        "type": "function",
                        "function": {
                            "name": "query_sql",
                            "arguments": {
                                "query": "SELECT DATE_FORMAT(Date, 'DD/MM/YYYY') AS day_str, SUM(Rented_Bike_Count) AS total FROM active_dataset GROUP BY 1"
                            },
                        },
                    }],
                },
                "metrics": {"model_used": "qwen2.5:3b-instruct", "prompt_eval_count": 20, "eval_count": 10},
            }
        else:
            yield {
                "type": "message",
                "content": "Total rented bikes on 01/12/2017 is 458.",
                "message": {"role": "assistant", "content": "Total rented bikes on 01/12/2017 is 458."},
                "metrics": {"model_used": "qwen2.5:3b-instruct", "prompt_eval_count": 25, "eval_count": 12},
            }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream)
    orig_policy = workspace_registry.get_policy()
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    try:
        with caplog.at_level(logging.INFO, logger="backend.agent.copilot_agent"):
            res = copilot_react_agent.run(
                query="Sum Rented Bike Count by Date",
                df=df,
                dataset_id="ds_log_test",
                dataset_name="seoul_bike_for_datapilot.csv",
                mode="act",
                model="qwen2.5:3b-instruct",
                task_id="task_log_1",
            )
    finally:
        workspace_registry.set_policy(orig_policy)
    assert res["status"] == "SUCCEEDED", res
    assert res["tool_calls"][0]["ok"] is True
    assert res["tool_calls"][0]["observation"]["sample_rows"][0] == {"day_str": "01/12/2017", "total": 458}
    assert "run_start" in caplog.text
    assert "turn=1/" in caplog.text
    assert "tool_name=query_sql" in caplog.text
    assert "ok=True" in caplog.text
    assert "duration_ms=" in caplog.text

    # Error logging path when stream fails
    caplog.clear()

    def fake_err_stream(request):
        yield {"type": "error", "error_code": "OLLAMA_UNAVAILABLE", "error_message": "Simulated stream failure"}

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_err_stream)
    with caplog.at_level(logging.INFO, logger="backend.agent.copilot_agent"):
        err_res = copilot_react_agent.run(
            query="Hello",
            mode="act",
            task_id="task_log_err",
        )
    assert err_res["status"] == "FAILED"
    assert "OLLAMA_UNAVAILABLE" in caplog.text
    assert "Simulated stream failure" in caplog.text


def test_query_sql_normalizes_unquoted_space_columns_backticks_and_aliases():
    from backend.sql_engine.sql_validator import (
        SQLValidator,
        mask_quoted_segments,
        remove_sql_comments_respecting_quotes,
        split_sql_statements,
    )

    df = pd.DataFrame({
        "id": [1, 2, 3],
        "Date": ["01/12/2017", "01/12/2017", "02/12/2017"],
        "Hour": [0, 1, 2],
        "Rented Bike Count": [254, 204, 173],
        "Functioning Day": ["Yes", "Yes", "No"],
        "Wind speed (m/s)": [2.2, 0.8, 1.5],
        "Temperature(°C)": [-5.2, -5.5, 0.0],
        # Adversarial columns whose names match aliases if AS-exclusion failed
        "Day Alias": ["a", "b", "c"],
        "Count": [10, 20, 30],
        "User Id": [11, 12, 13],
        "Total Rows": [99, 99, 99],
        "Delete; -- Flag": ["ok", "ok", "ok"],
    })
    ctx = {"act_approved": True, "df": df, "dataset_id": "ds_seoul_live", "dataset_name": "seoul_bike_for_datapilot.csv"}

    # 1. Unquoted multi-word + punctuation columns
    obs_avg, art_avg = copilot_tools.validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "SELECT AVG(Rented Bike Count) AS avg_bikes, AVG(Wind speed (m/s)) AS avg_wind, AVG(Temperature(°C)) AS avg_temp FROM active_dataset"},
        ctx,
    )
    assert obs_avg["ok"] is True, obs_avg
    assert round(obs_avg["sample_rows"][0]["avg_bikes"], 2) == 210.33
    assert round(obs_avg["sample_rows"][0]["avg_wind"], 2) == 1.5
    assert 'AVG("Rented Bike Count")' in art_avg["sql"]
    assert 'AVG("Wind speed (m/s)")' in art_avg["sql"]
    assert 'AVG("Temperature(°C)")' in art_avg["sql"]

    obs_sel, art_sel = copilot_tools.validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "SELECT Functioning Day, Rented Bike Count FROM active_dataset WHERE Functioning Day = 'Yes' ORDER BY Hour"},
        ctx,
    )
    assert obs_sel["ok"] is True, obs_sel
    assert obs_sel["row_count"] == 2
    assert obs_sel["sample_rows"][0] == {"Functioning Day": "Yes", "Rented Bike Count": 254}
    assert '"Functioning Day", "Rented Bike Count"' in art_sel["sql"]

    obs_cols, art_cols = copilot_tools.validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "SELECT Date, Hour, Rented Bike Count FROM active_dataset ORDER BY Hour LIMIT 1"},
        ctx,
    )
    assert obs_cols["ok"] is True, obs_cols
    assert obs_cols["sample_rows"][0] == {"Date": "01/12/2017", "Hour": 0, "Rented Bike Count": 254}
    assert '"Rented Bike Count"' in art_cols["sql"]

    # 2. MySQL backticks normalized to ANSI double quotes + validator quote masking
    obs_bq, art_bq = copilot_tools.validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "SELECT AVG(`Rented Bike Count`) AS avg_bikes FROM `active_dataset`"},
        ctx,
    )
    assert obs_bq["ok"] is True, obs_bq
    assert round(obs_bq["sample_rows"][0]["avg_bikes"], 2) == 210.33
    assert 'AVG("Rented Bike Count")' in art_bq["sql"]
    assert 'FROM "active_dataset"' in art_bq["sql"]

    clean_cmt = remove_sql_comments_respecting_quotes("SELECT `Delete; -- safe` FROM `active_dataset` -- real comment")
    assert "`Delete; -- safe`" in clean_cmt
    assert "real comment" not in clean_cmt
    stmts = split_sql_statements("SELECT `Delete; -- safe` FROM `active_dataset`; DROP TABLE active_dataset")
    assert len(stmts) == 2
    assert mask_quoted_segments("SELECT `DROP TABLE` FROM `active_dataset`").strip() == "SELECT              FROM"
    assert SQLValidator.check_forbidden_operations("SELECT `Delete; -- safe` FROM `active_dataset`") is None
    assert SQLValidator.check_forbidden_operations("SELECT `Delete; -- safe` FROM `active_dataset`; DROP TABLE active_dataset")[0] == "MUTATION_BLOCKED"

    # 3. Alias preservation (AS <alias> and implicit aliases must NOT be rewritten to columns)
    obs_alias, art_alias = copilot_tools.validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "SELECT Date AS day_alias, COUNT(*) AS count, id AS user_id, COUNT(*) AS total_rows FROM active_dataset GROUP BY Date, id ORDER BY id"},
        ctx,
    )
    assert obs_alias["ok"] is True, obs_alias
    assert obs_alias["sample_rows"][0] == {"day_alias": "01/12/2017", "count": 1, "user_id": 1, "total_rows": 1}
    assert "AS day_alias" in art_alias["sql"]
    assert "AS count" in art_alias["sql"]
    assert "AS user_id" in art_alias["sql"]
    assert "AS total_rows" in art_alias["sql"]


def test_query_sql_swaps_strftime_strptime_and_parses_ddmmyyyy_in_date_trunc():
    df = pd.DataFrame({
        "Date": ["01/12/2017", "01/12/2017", "02/12/2017"],
        "Rented Bike Count": [254, 204, 173],
        "Hour": [0, 1, 2],
    })
    ctx = {"act_approved": True, "df": df, "dataset_id": "ds_seoul_dates", "dataset_name": "seoul_bike_for_datapilot.csv"}

    # 1. DATE_TRUNC('day', STRFTIME('%d/%m/%Y', Date)) with DD/MM/YYYY strings
    obs_dt, art_dt = copilot_tools.validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "SELECT DATE_TRUNC('day', STRFTIME('%d/%m/%Y', Date)) AS day_ts, SUM(Rented Bike Count) AS total FROM active_dataset GROUP BY 1 ORDER BY 1"},
        ctx,
    )
    assert obs_dt["ok"] is True, obs_dt
    assert len(obs_dt["sample_rows"]) == 2
    assert obs_dt["sample_rows"][0]["day_ts"].startswith("2017-12-01")
    assert obs_dt["sample_rows"][0]["total"] == 458.0
    assert obs_dt["sample_rows"][1]["day_ts"].startswith("2017-12-02")
    assert obs_dt["sample_rows"][1]["total"] == 173.0
    assert "DATE_TRUNC('day', COALESCE(TRY_CAST(Date AS TIMESTAMP), TRY_STRPTIME(CAST(Date AS VARCHAR), '%d/%m/%Y')))" in art_dt["sql"]

    # 2. DATE_TRUNC('hour', STRFTIME('%d/%m/%Y', Date)) also parses cleanly
    obs_hr, _ = copilot_tools.validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "SELECT DATE_TRUNC('hour', STRFTIME('%d/%m/%Y', Date)) AS hr_ts FROM active_dataset ORDER BY Hour LIMIT 1"},
        ctx,
    )
    assert obs_hr["ok"] is True, obs_hr
    assert obs_hr["sample_rows"][0]["hr_ts"].startswith("2017-12-01")

    # 3. Swapped STRFTIME(fmt, col), swapped STRPTIME(fmt, col), and DATE_FORMAT on DD/MM/YYYY strings
    obs_fmt, art_fmt = copilot_tools.validate_and_execute_copilot_tool(
        "query_sql",
        {
            "query": (
                "SELECT STRFTIME('%Y-%m', Date) AS ym, "
                "DATE_FORMAT(Date, 'YYYY-MM-DD') AS iso_d, "
                "STRPTIME('%d/%m/%Y', Date) AS parsed_ts, "
                "STRFTIME(TRY_CAST('2017-12-01' AS TIMESTAMP), '%d/%m/%Y') AS preserved_ts "
                "FROM active_dataset ORDER BY Hour LIMIT 1"
            )
        },
        ctx,
    )
    assert obs_fmt["ok"] is True, obs_fmt
    row = obs_fmt["sample_rows"][0]
    assert row["ym"] == "2017-12"
    assert row["iso_d"] == "2017-12-01"
    assert row["parsed_ts"].startswith("2017-12-01")
    assert row["preserved_ts"] == "01/12/2017"
    assert "STRPTIME(Date, '%d/%m/%Y')" in art_fmt["sql"]
    assert "STRFTIME(TRY_CAST('2017-12-01' AS TIMESTAMP), '%d/%m/%Y')" in art_fmt["sql"]


def test_aggregate_or_group_passes_statistical_requirements_and_renders_line_chart():
    df = pd.DataFrame({
        "Date": ["01/12/2017", "01/12/2017", "01/04/2018", "01/04/2018"],
        "Hour": [0, 1, 0, 1],
        "Seasons": ["Winter", "Winter", "Spring", "Spring"],
        "Rented Bike Count": [254, 204, 500, 620],
    })
    ctx = {"df": df, "dataset_id": "ds_seoul_bike", "dataset_name": "seoul_bike_for_datapilot.csv"}

    # Reproduce exact prompt flow: Hour + Seasons mean of Rented Bike Count with line chart
    obs, art = copilot_tools.validate_and_execute_copilot_tool(
        "aggregate_or_group",
        {
            "group_by": ["Hour", "Seasons"],
            "metric": "Rented Bike Count",
            "aggregation": "mean",
            "chart_type": "line",
        },
        ctx,
    )
    assert obs["ok"] is True, obs
    assert obs["row_count"] == 4
    assert art["table"] is not None
    assert art["plotly_spec"] is not None
    assert art["plot_image"] is not None

    # Also verify "avg" alias & GroupAggregationOperator fallback on arguments["aggregation"]
    obs_avg, _ = copilot_tools.validate_and_execute_copilot_tool(
        "aggregate_or_group",
        {
            "group_by": ["Seasons"],
            "metric": "Rented Bike Count",
            "aggregation": "avg",
            "chart_type": "bar",
        },
        ctx,
    )
    assert obs_avg["ok"] is True, obs_avg
    by_season = {r["Seasons"]: r["Rented Bike Count"] for r in obs_avg["sample_rows"]}
    assert by_season["Winter"] == 229.0
    assert by_season["Spring"] == 560.0


def test_aggregate_or_group_resolves_line_chart_from_user_query_and_preserves_explicit_bar():
    df = pd.DataFrame({
        "Date": ["01/12/2017", "01/12/2017", "01/04/2018", "01/04/2018"],
        "Hour": [0, 1, 0, 1],
        "Seasons": ["Winter", "Winter", "Spring", "Spring"],
        "Rented Bike Count": [254, 204, 500, 620],
    })
    line_query = (
        "Operations needs an hourly demand profile. Parse Date as DD/MM/YYYY, "
        "then show average Rented Bike Count by Hour and Seasons with a line chart."
    )

    # 1. Explicit LLM-supplied chart_type="line" (with or without user_query) -> scatter lines+markers
    for idx, ctx in enumerate((
        {"df": df, "dataset_id": "ds_seoul_line_1", "dataset_name": "seoul_bike_for_datapilot.csv", "user_query": line_query},
        {"df": df, "dataset_id": "ds_seoul_line_2", "dataset_name": "seoul_bike_for_datapilot.csv"},
    )):
        obs_line, art_line = copilot_tools.validate_and_execute_copilot_tool(
            "aggregate_or_group",
            {
                "group_by": ["Hour", "Seasons"],
                "metric": "Rented Bike Count",
                "aggregation": "mean",
                "chart_type": "line",
            },
            ctx,
        )
        assert obs_line["ok"] is True, (idx, obs_line)
        assert art_line["plotly_spec"]["data"][0]["type"] == "scatter"
        assert art_line["plotly_spec"]["data"][0]["mode"] == "lines+markers"
        assert all(tr["type"] == "scatter" and tr["mode"] == "lines+markers" for tr in art_line["plotly_spec"]["data"])

    # 2. Explicit chart_type="bar" is respected even if user_query mentions "line chart" (no substring override)
    obs_bar_with_line_q, art_bar_with_line_q = copilot_tools.validate_and_execute_copilot_tool(
        "aggregate_or_group",
        {
            "group_by": ["Hour", "Seasons"],
            "metric": "Rented Bike Count",
            "aggregation": "mean",
            "chart_type": "bar",
        },
        {"df": df, "dataset_id": "ds_seoul_bar_override_check", "dataset_name": "seoul_bike_for_datapilot.csv", "user_query": line_query},
    )
    assert obs_bar_with_line_q["ok"] is True, obs_bar_with_line_q
    assert art_bar_with_line_q["plotly_spec"]["data"][0]["type"] == "bar"

    # 3. Omitted chart_type or explicit chart_type="none" stays "none" regardless of user_query text
    for omitted_args, ctx in (
        (
            {"group_by": ["Hour", "Seasons"], "metric": "Rented Bike Count", "aggregation": "mean"},
            {"df": df, "dataset_id": "ds_seoul_omit_1", "user_query": line_query},
        ),
        (
            {"group_by": ["Hour", "Seasons"], "metric": "Rented Bike Count", "aggregation": "mean"},
            {"df": df, "dataset_id": "ds_seoul_omit_2", "user_query": "Show hourly demand profile by Hour and Seasons"},
        ),
        (
            {"group_by": ["Hour", "Seasons"], "metric": "Rented Bike Count", "aggregation": "mean", "chart_type": "none"},
            {"df": df, "dataset_id": "ds_seoul_none_1", "user_query": line_query},
        ),
    ):
        obs_none, art_none = copilot_tools.validate_and_execute_copilot_tool(
            "aggregate_or_group",
            omitted_args,
            ctx,
        )
        assert obs_none["ok"] is True, obs_none
        assert art_none["plotly_spec"] is None
        assert art_none["plot_image"] is None

    # 4. Direct tool call with chart_type="bar" preserves "bar"
    for bar_ctx in (
        {"df": df, "dataset_id": "ds_bar_direct_1"},
        {"df": df, "dataset_id": "ds_bar_direct_2", "user_query": "Compare average Rented Bike Count by Seasons"},
    ):
        obs_bar, art_bar = copilot_tools.validate_and_execute_copilot_tool(
            "aggregate_or_group",
            {
                "group_by": ["Seasons"],
                "metric": "Rented Bike Count",
                "aggregation": "mean",
                "chart_type": "bar",
            },
            bar_ctx,
        )
        assert obs_bar["ok"] is True, obs_bar
        assert art_bar["plotly_spec"]["data"][0]["type"] == "bar"


def test_strip_placeholder_markdown_images_and_agent_runtime_cleanup(monkeypatch):
    # 1. Helper removes placeholder targets and collapses stray blank lines cleanly
    prose_with_fake = (
        "Here is the hourly demand profile across seasons:\n\n"
        "![Hourly Average Rented Bike Count by Season](plot_url)\n\n\n"
        "Peak demand occurs in Spring at hour 1."
    )
    cleaned = _strip_placeholder_markdown_images(prose_with_fake)
    assert cleaned == (
        "Here is the hourly demand profile across seasons:\n\n"
        "Peak demand occurs in Spring at hour 1."
    )
    assert "\n\n\n" not in cleaned

    # Removes empty, relative, and angle-bracket placeholders while preserving real image URLs
    mixed = (
        "Real HTTPS: ![Trend](https://cdn.example.com/chart.png \"Hourly\")\n"
        "Real HTTP: ![Local](http://localhost:8000/chart.png)\n"
        "Real DataURI: ![Inline](data:image/png;base64,iVBORw0KGgo=)\n"
        "Real Path: ![Rel](/api/artifacts/plot.png)\n"
        "Fake1: ![Fake1](plot_url)\n"
        "Fake2: ![Fake2](<fake_plot>)\n"
        "Fake3: ![Empty]()\n"
        "See ![InlineFake](placeholder_chart.png) above."
    )
    mixed_clean = _strip_placeholder_markdown_images(mixed)
    assert "![Trend](https://cdn.example.com/chart.png \"Hourly\")" in mixed_clean
    assert "![Local](http://localhost:8000/chart.png)" in mixed_clean
    assert "![Inline](data:image/png;base64,iVBORw0KGgo=)" in mixed_clean
    assert "![Rel](/api/artifacts/plot.png)" in mixed_clean
    assert "plot_url" not in mixed_clean
    assert "fake_plot" not in mixed_clean
    assert "![Empty]()" not in mixed_clean
    assert "placeholder_chart.png" not in mixed_clean
    assert "See above." in mixed_clean

    assert _strip_placeholder_markdown_images("![Only](plot_url)") == ""
    assert _strip_placeholder_markdown_images("") == ""
    assert _strip_placeholder_markdown_images(None) == ""

    # 2. System prompt encodes chart_type and anti-fake-markdown-image rules
    prompt = _build_system_prompt("Active Columns: Date (object), Hour (int64), Seasons (object), Rented Bike Count (int64)")
    assert 'chart_type="line"' in prompt
    assert "plot_url" in prompt

    # 3. End-to-end CopilotReActAgent.run generates requested chart_type and strips fake image from final answer
    df = pd.DataFrame({
        "Date": ["01/12/2017", "01/12/2017", "01/04/2018", "01/04/2018"],
        "Hour": [0, 1, 0, 1],
        "Seasons": ["Winter", "Winter", "Spring", "Spring"],
        "Rented Bike Count": [254, 204, 500, 620],
    })
    turns = {"n": 0}
    fake_answer = (
        "Average Rented Bike Count increases at Hour 1 in Spring.\n\n"
        "![Hourly Average Rented Bike Count by Season](plot_url)\n\n"
        "Winter averages 229 bikes across hours 0 and 1."
    )

    def fake_seoul_stream(request):
        turns["n"] += 1
        if turns["n"] == 1:
            yield {
                "type": "message",
                "content": "",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_agg_seoul",
                        "type": "function",
                        "function": {
                            "name": "aggregate_or_group",
                            "arguments": {
                                "group_by": ["Hour", "Seasons"],
                                "metric": "Rented Bike Count",
                                "aggregation": "mean",
                                "chart_type": "line",
                            },
                        },
                    }],
                },
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
        else:
            yield {"type": "token", "text": fake_answer}
            yield {
                "type": "message",
                "content": fake_answer,
                "message": {"role": "assistant", "content": fake_answer},
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_seoul_stream)
    orig_policy = workspace_registry.get_policy()
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    try:
        res = copilot_react_agent.run(
            query=(
                "Operations needs an hourly demand profile. Parse Date as DD/MM/YYYY, "
                "then show average Rented Bike Count by Hour and Seasons with a line chart."
            ),
            df=df,
            dataset_id="ds_seoul_e2e",
            dataset_name="seoul_bike_for_datapilot.csv",
            mode="act",
            model="qwen2.5:3b-instruct",
        )
    finally:
        workspace_registry.set_policy(orig_policy)
    assert res["status"] == "SUCCEEDED", res
    assert res["artifacts"]["plotly_spec"]["data"][0]["type"] == "scatter"
    assert res["artifacts"]["plotly_spec"]["data"][0]["mode"] == "lines+markers"
    assert "plot_url" not in res["answer"]
    assert "![" not in res["answer"]
    assert "\n\n\n" not in res["answer"]
    assert "Average Rented Bike Count increases at Hour 1 in Spring." in res["answer"]
    assert "Winter averages 229 bikes across hours 0 and 1." in res["answer"]
    assert res["response"] == res["answer"]

    # 4. Streamed-token fallback in run() must not reintroduce stripped placeholder-only output
    def fake_only_placeholder_stream(request):
        yield {"type": "token", "text": "![Hourly Average Rented Bike Count by Season](plot_url)"}
        yield {
            "type": "message",
            "content": "![Hourly Average Rented Bike Count by Season](plot_url)",
            "message": {"role": "assistant", "content": "![Hourly Average Rented Bike Count by Season](plot_url)"},
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_only_placeholder_stream)
    res_only_fake = copilot_react_agent.run(query="Hello", mode="act")
    assert res_only_fake["status"] == "SUCCEEDED"
    assert res_only_fake["answer"] == ""
    assert res_only_fake["response"] == ""


def test_language_mirroring_and_conversational_fast_path(monkeypatch):
    from backend.agent.copilot_agent import copilot_react_agent

    seen = []

    def fake_stream(request):
        seen.append({
            "tools": request.tools,
            "max_tokens": request.max_tokens,
            "system": request.messages[0]["content"],
        })
        yield {"type": "token", "text": "Main is dataset par profiling, charts, cleaning aur ML models chala sakta hoon."}
        yield {
            "type": "message",
            "content": "Main is dataset par profiling, charts, cleaning aur ML models chala sakta hoon.",
            "message": {"role": "assistant", "content": "Main is dataset par profiling, charts, cleaning aur ML models chala sakta hoon."},
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream)
    res_hi = copilot_react_agent.run(query="tu is dataset se kya kya kr skta hai jo yha connected hai", mode="act")
    assert res_hi["status"] == "SUCCEEDED"
    assert "9. Language:" in seen[0]["system"]
    assert "Hinglish" in seen[0]["system"] and "Hindi" in seen[0]["system"]
    assert seen[0]["tools"] is not None and len(seen[0]["tools"]) > 0
    assert seen[0]["max_tokens"] in (1536, 2560, 4096)
    assert "Hinglish" in seen[0]["system"]

    res_an = copilot_react_agent.run(query="average spend dikhao category ke hisab se", mode="act")
    assert res_an["status"] == "SUCCEEDED"
    assert seen[1]["tools"] is not None and len(seen[1]["tools"]) > 0
    assert seen[1]["max_tokens"] in (1536, 2560, 4096)
    assert "Hinglish" in seen[1]["system"]

