"""
DataPilot OS — Golden Multi-Tier Agent Evaluation & Integration Suite (Phase 32).

Covers independent black-box verification of:
1. Universal N-volume environment context (zero hardcoded C:/D: assumptions).
2. Model-tier adaptive behavior (3B compact vs 7B standard vs Cloud deep) +
   no small-model regex argument overrides on capable models + colon-less drive shorthand.
3. Cloud BYOK tool-calling bridge (OpenAI-compatible & Anthropic SSE streaming via local HTTP
   server + real DuckDB execution) and fail-closed Air-Gap / API-Key-Missing enforcement.
4. Actionable SQL self-correction (`similar_columns`, `available_columns`, `hint`) and
   Golden Hinglish/English prompt battery with end-to-end trace correlation & PII/secret redaction.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import backend.agent.tools as tools
from backend.agent.config import agent_config
from backend.agent.copilot_agent import (
    CopilotReActAgent,
    _build_passive_context_summary,
)
from backend.agent.copilot_tools import (
    CopilotToolContext,
    get_active_copilot_tools,
    validate_and_execute_copilot_tool,
)
from backend.agent.network_policy import NetworkPolicyManager, network_policy_manager
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.subagent_runner import resolve_model_execution_profile
from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.core.execution_trace import get_trace_request_id, trace_scope
from backend.core.run_events import dataset_version_manager
from backend.intelligence.model_gateway import ModelGatewayConfig, ProviderType, model_gateway
from backend.intelligence.ollama_service import OllamaRequest, OllamaService, ollama_service
from backend.main import app


@pytest.fixture(autouse=True)
def _isolate_global_agent_state():
    """Snapshot and restore workspace_registry, model_gateway, and ollama_service state."""
    snap_auth = list(workspace_registry._authorized_workspaces)
    snap_active = workspace_registry._active_workspace
    snap_policy = workspace_registry.get_policy()
    snap_full = workspace_registry.get_full_access()
    snap_denies = list(workspace_registry._explicit_denies)
    snap_net = workspace_registry.get_network_enabled()

    snap_gw_config = model_gateway.config.model_copy(deep=True)
    snap_ollama_active = ollama_service._active_model
    snap_ollama_cache = list(ollama_service._model_cache)

    workspace_registry.clear()
    try:
        yield
    finally:
        workspace_registry.clear()
        workspace_registry._explicit_denies = list(snap_denies)
        workspace_registry.set_network_enabled(snap_net)
        for root in snap_auth:
            if os.path.isdir(root):
                try:
                    workspace_registry.authorize_workspace(root)
                except Exception:
                    pass
        if snap_full and snap_policy == AgentPolicy.AUTONOMOUS:
            workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)
        else:
            workspace_registry.set_policy(snap_policy)
            workspace_registry.set_expanded_filesystem_scope(False)
        if snap_active and os.path.isdir(snap_active):
            try:
                workspace_registry.set_active_workspace(snap_active)
            except Exception:
                pass

        model_gateway.reset()
        model_gateway.config = snap_gw_config
        model_gateway._init_default_adapters()
        ollama_service._active_model = snap_ollama_active
        ollama_service._model_cache = snap_ollama_cache


def _make_sales_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": ["North", "South", "North", "East", "South", "North"],
            "revenue": [100.0, 250.0, 150.0, 300.0, None, 200.0],
            "units": [5, 10, 7, 12, 3, 8],
            "email": [
                "alice.hidden@example.com",
                "bob.hidden@example.com",
                "carol.hidden@example.com",
                "dave.hidden@example.com",
                "eve.hidden@example.com",
                "frank.hidden@example.com",
            ],
        }
    )


def _register_dataset(ds_id: str, df: pd.DataFrame, name: str = "golden_sales.csv") -> None:
    dataset_registry.register(
        ds_id,
        DatasetEntry(
            dataset_id=ds_id,
            name=name,
            file_path=f"/virtual/{name}",
            format="csv",
            row_count=len(df),
            column_count=len(df.columns),
            knowledge_model={"columns": list(df.columns)},
            loaded_at=datetime.now(timezone.utc).isoformat(),
            file_hash=f"hash_{ds_id}",
        ),
    )
    dataset_registry.update_dataframe(ds_id, df.copy(deep=True))
    dataset_registry.set_active(ds_id)
    dataset_version_manager._histories.pop(ds_id, None)
    dataset_version_manager.ensure_baseline(ds_id, df, dataset_name=name)


def _unregister_dataset(ds_id: str) -> None:
    dataset_registry.unregister(ds_id)
    dataset_version_manager._histories.pop(ds_id, None)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Universal N-Volume Environment Context (Zero Hardcoded C:/D:)
# ─────────────────────────────────────────────────────────────────────────────


def test_universal_n_volume_passive_context_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_home = tmp_path / "home_alice"
    (fake_home / "Desktop").mkdir(parents=True)
    (fake_home / "Documents").mkdir(parents=True)
    # Intentionally omit Downloads to confirm dynamic existence enumeration
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    df = _make_sales_df()
    ds_id = f"ds_ctx_{uuid.uuid4().hex[:6]}"
    _register_dataset(ds_id, df, name="golden_sales.csv")
    try:
        # 1-root workspace (real dir)
        ws1 = tmp_path / "ws_single"
        ws1.mkdir()
        workspace_registry.authorize_workspace(str(ws1))
        workspace_registry.set_active_workspace(str(ws1))
        workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

        profile_7b = resolve_model_execution_profile("qwen2.5:7b-instruct")
        summary_1 = _build_passive_context_summary(
            df=df,
            dataset_id=ds_id,
            dataset_name="golden_sales.csv",
            workspace_path=str(ws1),
            mode="act",
            model_profile=profile_7b,
        )
        assert f"User Home: {fake_home}" in summary_1
        assert f"Desktop={fake_home / 'Desktop'}" in summary_1
        assert f"Documents={fake_home / 'Documents'}" in summary_1
        assert "Downloads=" not in summary_1
        assert "Authorized Volumes / Roots (1):" in summary_1
        assert str(ws1) in summary_1
        assert "Active Dataset (DuckDB table 'active_dataset'): name='golden_sales.csv'" in summary_1
        assert "revenue (float64, null=16.7%)" in summary_1
        assert "Model Execution Tier: standard (active_tool_budget=16)" in summary_1

        # 2-root (C:, D:) and 4-root (C:, D:, E:, F:) dynamic scaling — zero C:/D: hardcoding
        roots_2 = [r"C:\AlphaWorkspace", r"D:\BetaWorkspace"]
        monkeypatch.setattr(workspace_registry, "get_authorized_workspaces", lambda: list(roots_2))
        monkeypatch.setattr(workspace_registry, "get_full_access", lambda: False)
        summary_2 = _build_passive_context_summary(
            df=df,
            dataset_id=ds_id,
            dataset_name="golden_sales.csv",
            workspace_path=roots_2[0],
            mode="act",
            model_profile=resolve_model_execution_profile("qwen2.5:3b-instruct"),
        )
        assert "Authorized Volumes / Roots (2):" in summary_2
        for root in roots_2:
            assert root in summary_2
        assert "Model Execution Tier: compact (active_tool_budget=8)" in summary_2

        roots_4 = [r"C:\VolC", r"D:\VolD", r"E:\VolE", r"F:\VolF"]
        monkeypatch.setattr(workspace_registry, "get_authorized_workspaces", lambda: list(roots_4))
        monkeypatch.setattr(workspace_registry, "get_full_access", lambda: True)
        summary_4 = _build_passive_context_summary(
            df=None,
            dataset_id=None,
            dataset_name=None,
            workspace_path=roots_4[2],
            mode="plan",
            model_profile=resolve_model_execution_profile("gpt-4o"),
        )
        assert "Authorized Volumes / Roots (4):" in summary_4
        for root in roots_4:
            assert root in summary_4
        assert "Full Access Scope: ON" in summary_4
        assert "Model Execution Tier: deep (active_tool_budget=28)" in summary_4
    finally:
        _unregister_dataset(ds_id)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Model-Tier Adaptive Behavior (3B compact vs 7B standard vs Cloud deep)
# ─────────────────────────────────────────────────────────────────────────────


def test_model_tier_profiles_compact_7b_and_cloud():
    p_3b = resolve_model_execution_profile("qwen2.5:3b-instruct")
    assert p_3b["tier"] == "compact"
    assert p_3b["max_active_tools"] == 8
    assert p_3b["allow_small_model_arg_overrides"] is True

    for std_name in ("qwen2.5:7b-instruct", "qwen2.5-coder:7b", "gemini-2.5-flash", "claude-3-5-haiku"):
        prof = resolve_model_execution_profile(std_name)
        assert prof["tier"] == "standard", (std_name, prof)
        assert prof["max_active_tools"] == 16
        assert prof["allow_small_model_arg_overrides"] is False

    for deep_name in ("gpt-4o", "claude-3-5-sonnet-20241022", "gemini-2.5-pro", "deepseek-r1"):
        prof = resolve_model_execution_profile(deep_name)
        assert prof["tier"] in {"standard", "deep"}, (deep_name, prof)
        assert prof["tier"] == "deep"
        assert prof["max_active_tools"] == 28
        assert prof["allow_small_model_arg_overrides"] is False


def test_standard_7b_budget_16_and_no_regex_arg_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = tmp_path / "ws_7b"
    (ws / "Desktop").mkdir(parents=True)
    (ws / "Desktop" / "desktop_only.txt").write_text("desktop file", encoding="utf-8")
    custom_dir = ws / "custom_reports"
    custom_dir.mkdir(parents=True)
    (custom_dir / "q4_revenue.csv").write_text("region,revenue\nNorth,450\n", encoding="utf-8")

    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_active_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    df = _make_sales_df()
    captured_requests: List[OllamaRequest] = []
    turns_7b = {"n": 0}

    def fake_7b_stream(request: OllamaRequest):
        captured_requests.append(request)
        turns_7b["n"] += 1
        if turns_7b["n"] == 1:
            # Query mentions "desktop", yet capable 7B explicitly targets custom_reports
            tc = [{
                "id": "call_7b_dir",
                "type": "function",
                "function": {"name": "list_directory", "arguments": {"path": "custom_reports"}},
            }]
            yield {
                "type": "message",
                "content": "",
                "message": {"role": "assistant", "content": "", "tool_calls": tc},
                "tool_calls": tc,
                "metrics": {"model_used": "qwen2.5:7b-instruct", "prompt_eval_count": 40, "eval_count": 10},
            }
        else:
            yield {"type": "token", "text": "Listed custom_reports containing q4_revenue.csv."}
            yield {
                "type": "message",
                "content": "Listed custom_reports containing q4_revenue.csv.",
                "message": {"role": "assistant", "content": "Listed custom_reports containing q4_revenue.csv."},
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:7b-instruct", "prompt_eval_count": 50, "eval_count": 12},
            }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_7b_stream)
    agent = CopilotReActAgent()
    res_7b = agent.run(
        query="Compare desktop notes with custom_reports files, search files, query SQL revenue, or run python calc",
        ctx=CopilotToolContext(
            mode="act",
            df=df,
            dataset_id="ds_7b_eval",
            dataset_name="golden_sales.csv",
            workspace_root=str(ws),
        ),
        model="qwen2.5:7b-instruct",
    )
    assert res_7b["status"] == "SUCCEEDED", res_7b
    assert len(captured_requests) >= 1
    offered_tools = {t["function"]["name"] for t in (captured_requests[0].tools or [])}
    expected_7b_tools = {s.name for s in get_active_copilot_tools(has_dataset=True, has_workspace=True)}
    assert offered_tools == expected_7b_tools
    assert len(offered_tools) > 16, offered_tools
    assert {"list_directory", "search_files", "query_sql", "run_python"} <= offered_tools
    # 7B explicit argument must NOT be overwritten to Desktop by query-regex heuristics
    assert res_7b["tool_calls"][0]["arguments"]["path"] == "custom_reports"
    listed_names = [item["name"] for item in res_7b["tool_calls"][0]["observation"]["output"]]
    assert "q4_revenue.csv" in listed_names
    assert "desktop_only.txt" not in listed_names

    # 3B also receives full active workspace tool catalog and preserves explicit '.' without rewriting to Desktop
    captured_3b_requests: List[OllamaRequest] = []
    turns_3b = {"n": 0}

    def fake_3b_stream(request: OllamaRequest):
        captured_3b_requests.append(request)
        turns_3b["n"] += 1
        if turns_3b["n"] == 1:
            tc = [{
                "id": "call_3b_dir",
                "type": "function",
                "function": {"name": "list_directory", "arguments": {"path": "."}},
            }]
            yield {
                "type": "message",
                "content": "",
                "message": {"role": "assistant", "content": "", "tool_calls": tc},
                "tool_calls": tc,
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
        else:
            yield {
                "type": "message",
                "content": "Workspace root has Desktop and custom_reports.",
                "message": {"role": "assistant", "content": "Workspace root has Desktop and custom_reports."},
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_3b_stream)
    res_3b = agent.run(
        query="check my desktop folder",
        ctx=CopilotToolContext(mode="act", workspace_root=str(ws)),
        model="qwen2.5:3b-instruct",
    )
    assert res_3b["status"] == "SUCCEEDED", res_3b
    assert len(captured_3b_requests) >= 1
    offered_3b_tools = {t["function"]["name"] for t in (captured_3b_requests[0].tools or [])}
    expected_3b_tools = {s.name for s in get_active_copilot_tools(has_dataset=False, has_workspace=True)}
    assert offered_3b_tools == expected_3b_tools
    assert len(offered_3b_tools) > 8, offered_3b_tools
    assert res_3b["tool_calls"][0]["arguments"]["path"] == "."
    listed_3b_names = {item["name"] for item in res_3b["tool_calls"][0]["observation"]["output"]}
    assert {"Desktop", "custom_reports"} <= listed_3b_names


def test_tools_accepts_colonless_drive_shorthand_and_relative_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = tmp_path / "ws_shorthand"
    ws.mkdir()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_active_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    # 1. When E:\ is NOT authorized:
    #    - If E:\ does not physically exist on host, it stays scoped inside ws (PATH_NOT_FOUND)
    #    - If a drive root exists on host (e.g. D:\ on Windows or simulated E:\), it MUST fail closed with PATH_NOT_AUTHORIZED
    res_unauth_e = tools.list_directory("e\\data", workspace_path=str(ws))
    assert res_unauth_e.success is False
    assert res_unauth_e.error_code in {"PATH_NOT_AUTHORIZED", "PATH_NOT_FOUND"}

    real_isdir = os.path.isdir
    monkeypatch.setattr(
        os.path,
        "isdir",
        lambda p: True if os.path.normcase(str(p)) == os.path.normcase("E:\\") else real_isdir(p),
    )
    res_denied = tools.list_directory("e\\data", workspace_path=str(ws))
    assert res_denied.success is False
    assert res_denied.error_code == "PATH_NOT_AUTHORIZED"
    monkeypatch.setattr(os.path, "isdir", real_isdir)

    if Path("D:\\").is_dir():
        res_denied_d = tools.list_directory("d\\projects", workspace_path=str(ws))
        assert res_denied_d.success is False
        assert res_denied_d.error_code == "PATH_NOT_AUTHORIZED"

    # 2. When E:\ and D:\ ARE authorized roots, tools._resolve_workspace_scoped_path accepts e\data & d\projects
    monkeypatch.setattr(
        workspace_registry,
        "get_authorized_workspaces",
        lambda: [str(ws), "D:\\", "E:\\"],
    )
    resolved_e, _ = tools._resolve_workspace_scoped_path("e\\data", workspace_path=str(ws))
    resolved_d, _ = tools._resolve_workspace_scoped_path("d\\projects", workspace_path=str(ws))
    assert os.path.normcase(resolved_e) == os.path.normcase("E:\\data")
    assert os.path.normcase(resolved_d) == os.path.normcase("D:\\projects")

    # 3. Real workspace-relative "e/data" wins cleanly when it actually exists inside workspace
    rel_e_data = ws / "e" / "data"
    rel_e_data.mkdir(parents=True)
    (rel_e_data / "ledger.csv").write_text("id\n1\n", encoding="utf-8")
    listed = tools.list_directory("e\\data", workspace_path=str(ws))
    assert listed.success is True
    assert any(item["name"] == "ledger.csv" for item in listed.output)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Cloud BYOK Tool-Calling Bridge + Air-Gap Fail-Closed
# ─────────────────────────────────────────────────────────────────────────────


class _CloudStubState:
    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []


def _start_cloud_sse_server(state: _CloudStubState, provider_kind: str):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                body = json.dumps({"data": [{"id": "gpt-4o"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw_body = self.rfile.read(length).decode("utf-8")
            parsed = json.loads(raw_body)
            state.requests.append(
                {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": parsed,
                }
            )
            turn = len(state.requests)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            if provider_kind == "openai":
                if turn == 1:
                    chunks = [
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_byok_sql_1",
                                                "type": "function",
                                                "function": {"name": "query_sql", "arguments": '{"query": '},
                                            }
                                        ],
                                    },
                                }
                            ]
                        },
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "function": {
                                                    "arguments": json.dumps(
                                                        "SELECT region, SUM(revenue) AS rev "
                                                        "FROM active_dataset GROUP BY region ORDER BY rev DESC"
                                                    )
                                                    + "}"
                                                },
                                            }
                                        ]
                                    },
                                }
                            ]
                        },
                        {"usage": {"prompt_tokens": 120, "completion_tokens": 22}},
                    ]
                else:
                    chunks = [
                        {"choices": [{"index": 0, "delta": {"content": "North leads total revenue at 450.0."}}]},
                        {"usage": {"prompt_tokens": 180, "completion_tokens": 14}},
                    ]
                for item in chunks:
                    self.wfile.write(f"data: {json.dumps(item)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            # Anthropic SSE protocol
            if turn == 1:
                events = [
                    {"type": "message_start", "message": {"usage": {"input_tokens": 110}}},
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "tool_use", "id": "toolu_ant_1", "name": "query_sql", "input": {}},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps(
                                {
                                    "query": (
                                        "SELECT region, SUM(revenue) AS rev "
                                        "FROM active_dataset GROUP BY region ORDER BY rev DESC"
                                    )
                                }
                            ),
                        },
                    },
                    {"type": "message_delta", "usage": {"output_tokens": 25}},
                    {"type": "message_stop"},
                ]
            else:
                events = [
                    {"type": "message_start", "message": {"usage": {"input_tokens": 160}}},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "Anthropic confirmed North leads at 450.0."},
                    },
                    {"type": "message_delta", "usage": {"output_tokens": 12}},
                    {"type": "message_stop"},
                ]
            for ev in events:
                self.wfile.write(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode("utf-8"))
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_cloud_byok_openai_compatible_sse_with_real_duckdb():
    state = _CloudStubState()
    server, thread = _start_cloud_sse_server(state, "openai")
    port = server.server_address[1]
    ds_id = f"ds_byok_oai_{uuid.uuid4().hex[:6]}"
    df = _make_sales_df()
    _register_dataset(ds_id, df)
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    try:
        model_gateway.set_active_provider(
            ProviderType.OPENAI_COMPATIBLE,
            model="gpt-4o",
            endpoint_url=f"http://127.0.0.1:{port}/v1",
            api_key="sk-byok-openai-local-test",
            verify_health=True,
        )
        agent = CopilotReActAgent()
        stream_events = list(
            agent.run_stream(
                query="Top regions by revenue",
                df=df,
                dataset_id=ds_id,
                dataset_name="golden_sales.csv",
                mode="act",
                model="gpt-4o",
            )
        )
        final_evt = next(ev for ev in stream_events if ev.get("type") == "final")
        final_res = final_evt["result"]
        assert final_res["status"] == "SUCCEEDED", final_res
        assert final_res["tool_calls"][0]["tool"] == "query_sql"
        assert final_res["tool_calls"][0]["ok"] is True
        assert final_res["artifacts"]["table"]["rows"][0]["region"] == "North"
        assert final_res["artifacts"]["table"]["rows"][0]["rev"] == 450.0
        assert "North leads total revenue at 450.0" in final_res["answer"]
        assert any(ev.get("type") == "token" and "North leads" in ev.get("text", "") for ev in stream_events)

        assert len(state.requests) == 2
        assert state.requests[0]["headers"].get("authorization") == "Bearer sk-byok-openai-local-test"
        assert state.requests[0]["body"]["stream"] is True
        assert len(state.requests[0]["body"]["tools"]) > 8
        tool_msgs = [m for m in state.requests[1]["body"]["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "North" in tool_msgs[0]["content"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        _unregister_dataset(ds_id)


def test_cloud_byok_anthropic_sse_with_real_duckdb():
    state = _CloudStubState()
    server, thread = _start_cloud_sse_server(state, "anthropic")
    port = server.server_address[1]
    ds_id = f"ds_byok_ant_{uuid.uuid4().hex[:6]}"
    df = _make_sales_df()
    _register_dataset(ds_id, df)
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    try:
        model_gateway.set_active_provider(
            ProviderType.ANTHROPIC,
            model="claude-3-5-sonnet-20241022",
            endpoint_url=f"http://127.0.0.1:{port}/v1",
            api_key="sk-ant-local-test-key",
            verify_health=False,
        )
        res = CopilotReActAgent().run(
            query="Top regions by revenue",
            df=df,
            dataset_id=ds_id,
            dataset_name="golden_sales.csv",
            mode="act",
            model="claude-3-5-sonnet-20241022",
        )
        assert res["status"] == "SUCCEEDED", res
        assert res["tool_calls"][0]["ok"] is True
        assert res["artifacts"]["table"]["rows"][0]["region"] == "North"
        assert "Anthropic confirmed North leads at 450.0" in res["answer"]
        assert len(state.requests) == 2
        assert state.requests[0]["headers"].get("x-api-key") == "sk-ant-local-test-key"
        assert state.requests[0]["headers"].get("anthropic-version") == "2023-06-01"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        _unregister_dataset(ds_id)


def test_cloud_byok_airgap_and_missing_key_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    policy_file = tmp_path / "network_policy.json"
    policy_file.write_text(
        json.dumps(
            {
                "air_gap_mode": True,
                "allow_web_search": False,
                "allow_network_mcp": False,
                "allowed_domains": [],
                "pii_redact_outbound": True,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DATAPILOT_NETWORK_POLICY_FILE", str(policy_file))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    # Configure external HTTPS endpoint with verify_health=False BEFORE placing urlopen trap
    model_gateway.set_active_provider(
        ProviderType.OPENAI_COMPATIBLE,
        model="gpt-4o",
        endpoint_url="https://api.openai.com/v1",
        api_key="sk-valid-looking-key-123456",
        verify_health=False,
    )

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("External network socket must NEVER open while Air-Gap Mode is enabled!")

    monkeypatch.setattr("urllib.request.urlopen", _forbid_network)

    readiness = ollama_service.verify_ready()
    assert readiness.ready is False
    assert readiness.error_code == "EXTERNAL_LLM_DISABLED"

    res = CopilotReActAgent().run(
        query="Top regions by revenue",
        df=_make_sales_df(),
        mode="act",
        model="gpt-4o",
    )
    assert res["status"] == "FAILED"
    assert res["error_code"] == "EXTERNAL_LLM_DISABLED"

    # Now enable online access in network policy but clear API key -> must fail closed with API_KEY_MISSING
    policy_file.write_text(
        json.dumps(
            {
                "air_gap_mode": False,
                "allow_web_search": True,
                "allow_network_mcp": False,
                "allowed_domains": ["api.openai.com"],
                "pii_redact_outbound": True,
            }
        ),
        encoding="utf-8",
    )
    adapter = model_gateway.get_adapter(ProviderType.OPENAI_COMPATIBLE)
    adapter.api_key = ""
    model_gateway.config.api_keys[ProviderType.OPENAI_COMPATIBLE.value] = ""

    readiness_nokey = ollama_service.verify_ready()
    assert readiness_nokey.ready is False
    assert readiness_nokey.error_code == "API_KEY_MISSING"

    events = list(
        ollama_service.chat_with_tools_stream(
            OllamaRequest(messages=[{"role": "user", "content": "hi"}], model="gpt-4o")
        )
    )
    assert events[-1]["type"] == "error"
    assert events[-1]["error_code"] == "API_KEY_MISSING"


# ─────────────────────────────────────────────────────────────────────────────
# 4. Actionable SQL Self-Correction & Golden Hinglish/English Battery
# ─────────────────────────────────────────────────────────────────────────────


def test_sql_typo_returns_similar_columns_and_self_corrects_turn2(monkeypatch: pytest.MonkeyPatch):
    ds_id = f"ds_sql_fix_{uuid.uuid4().hex[:6]}"
    df = _make_sales_df()
    _register_dataset(ds_id, df)
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    try:
        # Direct DuckDB tool boundary check with typo column 'reveneu'
        obs_err, _ = validate_and_execute_copilot_tool(
            "query_sql",
            {"query": "SELECT region, SUM(reveneu) AS total_rev FROM active_dataset GROUP BY region"},
            {"df": df, "dataset_id": ds_id, "dataset_name": "golden_sales.csv"},
        )
        assert obs_err["ok"] is False
        assert obs_err["available_columns"] == ["region", "revenue", "units", "email"]
        assert "revenue" in (obs_err.get("similar_columns") or [])
        assert obs_err.get("hint")

        # End-to-end Turn-1 typo -> Turn-2 self-correction -> SUCCEEDED
        turns = {"n": 0}
        seen_msgs: List[List[Dict[str, Any]]] = []

        def fake_repair_stream(request: OllamaRequest):
            seen_msgs.append(request.messages or [])
            turns["n"] += 1
            if turns["n"] == 1:
                tc = [{
                    "id": "sql_t1",
                    "type": "function",
                    "function": {
                        "name": "query_sql",
                        "arguments": {"query": "SELECT region, SUM(reveneu) AS total_rev FROM active_dataset GROUP BY region"},
                    },
                }]
                yield {
                    "type": "message",
                    "content": "",
                    "message": {"role": "assistant", "content": "", "tool_calls": tc},
                    "tool_calls": tc,
                    "metrics": {"model_used": "qwen2.5:7b-instruct"},
                }
            elif turns["n"] == 2:
                tc = [{
                    "id": "sql_t2",
                    "type": "function",
                    "function": {
                        "name": "query_sql",
                        "arguments": {
                            "query": "SELECT region, SUM(revenue) AS total_rev FROM active_dataset GROUP BY region ORDER BY total_rev DESC"
                        },
                    },
                }]
                yield {
                    "type": "message",
                    "content": "",
                    "message": {"role": "assistant", "content": "", "tool_calls": tc},
                    "tool_calls": tc,
                    "metrics": {"model_used": "qwen2.5:7b-instruct"},
                }
            else:
                yield {
                    "type": "message",
                    "content": "Corrected column to revenue: North leads at 450.0.",
                    "message": {"role": "assistant", "content": "Corrected column to revenue: North leads at 450.0."},
                    "tool_calls": [],
                    "metrics": {"model_used": "qwen2.5:7b-instruct"},
                }

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_repair_stream)
        res = CopilotReActAgent().run(
            query="top regions by revenue",
            df=df,
            dataset_id=ds_id,
            dataset_name="golden_sales.csv",
            mode="act",
            model="qwen2.5:7b-instruct",
        )
        assert res["status"] == "SUCCEEDED", res
        assert len(res["tool_calls"]) == 2
        assert res["tool_calls"][0]["ok"] is False
        assert "revenue" in (res["tool_calls"][0]["observation"].get("similar_columns") or [])
        assert res["tool_calls"][1]["ok"] is True
        assert res["artifacts"]["table"]["rows"][0]["region"] == "North"
        assert res["artifacts"]["table"]["rows"][0]["total_rev"] == 450.0
        # Confirm Turn-2 received similar_columns in the tool observation message
        turn2_tool_msgs = [m["content"] for m in seen_msgs[1] if m.get("role") == "tool"]
        assert any("similar_columns" in content and "revenue" in content for content in turn2_tool_msgs)
    finally:
        _unregister_dataset(ds_id)


def _trace_lines(records: List[logging.LogRecord]) -> List[str]:
    return [r.getMessage() for r in records if r.name == "datapilot.trace" or r.getMessage().startswith("TRACE |")]


def test_golden_hinglish_and_english_battery_trace_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    ws = tmp_path / "golden_ws"
    reports = ws / "e" / "reports"
    reports.mkdir(parents=True)
    (reports / "q1_sales.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (reports / "notes.txt").write_text("summary", encoding="utf-8")

    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_active_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    ds_id = f"ds_battery_{uuid.uuid4().hex[:6]}"
    df = _make_sales_df()
    _register_dataset(ds_id, df, name="golden_sales.csv")

    secret_tok = "sk-goldenbattery987654321"
    secret_email = "alice.hidden@example.com"

    try:
        agent = CopilotReActAgent()

        # Prompt 1: Hinglish colon-less relative folder query
        t1 = {"n": 0}
        seen_t1_msgs: List[List[Dict[str, Any]]] = []

        def stream_hinglish_reports(request: OllamaRequest):
            seen_t1_msgs.append(request.messages or [])
            t1["n"] += 1
            if t1["n"] == 1:
                tc = [{"id": "g1", "type": "function", "function": {"name": "list_directory", "arguments": {"path": "e\\reports"}}}]
                yield {"type": "message", "content": "", "message": {"role": "assistant", "content": "", "tool_calls": tc}, "tool_calls": tc, "metrics": {"model_used": "qwen2.5:7b-instruct"}}
            else:
                yield {"type": "message", "content": "e\\reports mein 2 files hain.", "message": {"role": "assistant", "content": "e\\reports mein 2 files hain."}, "tool_calls": [], "metrics": {"model_used": "qwen2.5:7b-instruct"}}

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", stream_hinglish_reports)
        caplog.clear()
        with trace_scope("req-golden-hinglish"):
            with caplog.at_level(logging.INFO):
                r1 = agent.run(
                    query="mere e\\reports ma kya hai",
                    ctx=CopilotToolContext(mode="act", workspace_root=str(ws), task_id="req-golden-hinglish"),
                    model="qwen2.5:7b-instruct",
                )
        assert r1["status"] == "SUCCEEDED", r1
        assert r1["tool_calls"][0]["tool"] == "list_directory"
        assert r1["tool_calls"][0]["ok"] is True
        listed_r1 = {item["name"] for item in r1["tool_calls"][0]["observation"]["output"]}
        assert {"q1_sales.csv", "notes.txt"} <= listed_r1
        t1_tool_msgs = [m["content"] for m in seen_t1_msgs[1] if m.get("role") == "tool"]
        assert any("q1_sales.csv" in msg and "notes.txt" in msg for msg in t1_tool_msgs)
        assert r1["answer"] == "e\\reports mein 2 files hain."
        traces_1 = _trace_lines(caplog.records)
        assert traces_1 and all("req=req-golden-hinglish" in line for line in traces_1)
        assert any("hop=tool.dispatch" in line for line in traces_1)
        assert any("hop=tool.delegate" in line for line in traces_1)
        assert any("hop=run.complete" in line for line in traces_1)

        # Prompt 2: English SQL aggregation with PII & secret in query + email column in dataset
        t2 = {"n": 0}

        def stream_top_regions(request: OllamaRequest):
            t2["n"] += 1
            if t2["n"] == 1:
                tc = [{
                    "id": "g2",
                    "type": "function",
                    "function": {
                        "name": "query_sql",
                        "arguments": {
                            "query": (
                                "SELECT region, email, SUM(revenue) AS rev "
                                "FROM active_dataset GROUP BY region, email ORDER BY rev DESC LIMIT 2"
                            )
                        },
                    },
                }]
                yield {"type": "message", "content": "", "message": {"role": "assistant", "content": "", "tool_calls": tc}, "tool_calls": tc, "metrics": {"model_used": "qwen2.5:7b-instruct"}}
            else:
                yield {"type": "message", "content": "Top region is East/North.", "message": {"role": "assistant", "content": "Top region is East/North."}, "tool_calls": [], "metrics": {"model_used": "qwen2.5:7b-instruct"}}

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", stream_top_regions)
        caplog.clear()
        with trace_scope("req-golden-sql"):
            with caplog.at_level(logging.INFO):
                r2 = agent.run(
                    query=f"top regions by revenue for {secret_email} key {secret_tok}",
                    ctx=CopilotToolContext(
                        mode="act",
                        df=df,
                        dataset_id=ds_id,
                        dataset_name="golden_sales.csv",
                        task_id="req-golden-sql",
                    ),
                    model="qwen2.5:7b-instruct",
                )
        assert r2["status"] == "SUCCEEDED", r2
        all_logs_2 = "\n".join(rec.getMessage() for rec in caplog.records)
        assert secret_tok not in all_logs_2
        assert secret_email not in all_logs_2
        assert secret_email not in json.dumps(r2["tool_calls"][0]["observation"])
        traces_2 = _trace_lines(caplog.records)
        assert traces_2 and all("req=req-golden-sql" in line for line in traces_2)

        # Prompt 3: Missing folder fails cleanly with PATH_NOT_FOUND + trace correlation
        t3 = {"n": 0}

        def stream_missing_folder(request: OllamaRequest):
            t3["n"] += 1
            if t3["n"] == 1:
                tc = [{"id": "g3", "type": "function", "function": {"name": "list_directory", "arguments": {"path": "missing_folder_xyz"}}}]
                yield {"type": "message", "content": "", "message": {"role": "assistant", "content": "", "tool_calls": tc}, "tool_calls": tc, "metrics": {"model_used": "qwen2.5:7b-instruct"}}
            else:
                yield {"type": "message", "content": "Folder missing_folder_xyz does not exist.", "message": {"role": "assistant", "content": "Folder missing_folder_xyz does not exist."}, "tool_calls": [], "metrics": {"model_used": "qwen2.5:7b-instruct"}}

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", stream_missing_folder)
        caplog.clear()
        with trace_scope("req-golden-missing"):
            with caplog.at_level(logging.INFO):
                r3 = agent.run(
                    query=f"missing folder xyz token={secret_tok}",
                    ctx=CopilotToolContext(mode="act", workspace_root=str(ws), task_id="req-golden-missing"),
                    model="qwen2.5:7b-instruct",
                )
        assert r3["status"] == "FAILED"
        assert r3["tool_calls"][0]["ok"] is False
        assert r3["tool_calls"][0]["observation"]["error_code"] == "PATH_NOT_FOUND"
        traces_3 = _trace_lines(caplog.records)
        assert traces_3 and all("req=req-golden-missing" in line for line in traces_3)
        assert any("hop=tool.handler_error" in line and re.search(r"origin=backend/[^\s|]+:\d+", line) for line in traces_3)
        all_logs_3 = "\n".join(rec.getMessage() for rec in caplog.records)
        assert secret_tok not in all_logs_3
    finally:
        _unregister_dataset(ds_id)
        assert get_trace_request_id() == "ephemeral"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Phase 33 — 7B Default & Privacy-First Remote Ollama Cloud Eval
# ─────────────────────────────────────────────────────────────────────────────


def test_default_model_upgraded_to_qwen_7b(monkeypatch: pytest.MonkeyPatch):
    has_env_override = bool(os.getenv("OLLAMA_PLANNER_MODEL") or os.getenv("OLLAMA_MODEL"))
    monkeypatch.delenv("OLLAMA_PLANNER_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)

    fresh_gateway_cfg = ModelGatewayConfig()
    assert fresh_gateway_cfg.active_model == "qwen2.5:7b-instruct"

    if not has_env_override:
        fresh_ollama = OllamaService()
        assert fresh_ollama.DEFAULT_MODEL == "qwen2.5:7b-instruct"
        assert ollama_service.DEFAULT_MODEL == "qwen2.5:7b-instruct"
        assert agent_config.PLANNER_MODEL == "qwen2.5:7b-instruct"
        assert model_gateway.config.active_model == "qwen2.5:7b-instruct"

    for default_model in (
        fresh_gateway_cfg.active_model,
        ollama_service.DEFAULT_MODEL if not has_env_override else "qwen2.5:7b-instruct",
        agent_config.PLANNER_MODEL if not has_env_override else "qwen2.5:7b-instruct",
    ):
        prof = resolve_model_execution_profile(default_model)
        assert prof["tier"] == "standard", (default_model, prof)
        assert prof["max_active_tools"] == 16, (default_model, prof)
        assert prof["allow_small_model_arg_overrides"] is False, (default_model, prof)


class _RemoteOllamaStubState:
    def __init__(self) -> None:
        self.all_hits: List[Dict[str, Any]] = []
        self.tag_requests: List[Dict[str, Any]] = []
        self.chat_requests: List[Dict[str, Any]] = []


def _start_remote_ollama_server(state: _RemoteOllamaStubState):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            headers = {k.lower(): v for k, v in self.headers.items()}
            rec = {"method": "GET", "path": self.path, "headers": headers}
            state.all_hits.append(rec)
            if self.path.endswith("/api/tags"):
                state.tag_requests.append(rec)
                body = json.dumps(
                    {"models": [{"name": "qwen2.5:7b-instruct", "size": 4700000000}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw_body = self.rfile.read(length).decode("utf-8")
            parsed = json.loads(raw_body) if raw_body.strip() else {}
            headers = {k.lower(): v for k, v in self.headers.items()}
            rec = {"method": "POST", "path": self.path, "headers": headers, "body": parsed}
            state.all_hits.append(rec)

            if not self.path.endswith("/api/chat"):
                self.send_response(404)
                self.end_headers()
                return

            state.chat_requests.append(rec)
            messages = parsed.get("messages") or []
            has_tool_result = any(isinstance(m, dict) and m.get("role") == "tool" for m in messages)
            user_text = " ".join(
                str(m.get("content") or "")
                for m in messages
                if isinstance(m, dict) and m.get("role") == "user"
            ).lower()
            model_name = str(parsed.get("model") or "qwen2.5:7b-instruct")

            if parsed.get("tools") and "top regions by revenue" in user_text and not has_tool_result:
                chunks = [
                    {
                        "model": model_name,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_remote_ollama_sql_1",
                                    "type": "function",
                                    "function": {
                                        "name": "query_sql",
                                        "arguments": {
                                            "query": (
                                                "SELECT region, SUM(revenue) AS rev "
                                                "FROM active_dataset GROUP BY region ORDER BY rev DESC"
                                            )
                                        },
                                    },
                                }
                            ],
                        },
                        "done": True,
                        "prompt_eval_count": 64,
                        "eval_count": 18,
                    }
                ]
            else:
                chunks = [
                    {
                        "model": model_name,
                        "message": {
                            "role": "assistant",
                            "content": "North leads total revenue at 450.0.",
                        },
                        "done": False,
                    },
                    {
                        "model": model_name,
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "prompt_eval_count": 96,
                        "eval_count": 12,
                    },
                ]

            if parsed.get("stream", True):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for item in chunks:
                    self.wfile.write((json.dumps(item) + "\n").encode("utf-8"))
                self.wfile.flush()
            else:
                final_obj = chunks[-1] if len(chunks) == 1 else {
                    **chunks[-1],
                    "message": {
                        "role": "assistant",
                        "content": "".join(c["message"].get("content", "") for c in chunks),
                    },
                }
                body = json.dumps(final_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_privacy_first_remote_ollama_cloud_bearer_and_pii_scrubbing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    state = _RemoteOllamaStubState()
    server, thread = _start_remote_ollama_server(state)
    port = server.server_address[1]
    mock_origin = f"http://127.0.0.1:{port}"
    ds_id = f"ds_remote_ollama_{uuid.uuid4().hex[:6]}"
    df = _make_sales_df()
    _register_dataset(ds_id, df)
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    policy_file = tmp_path / "network_policy_remote_ollama.json"
    policy_file.write_text(
        json.dumps(
            {
                "air_gap_mode": True,
                "allow_web_search": False,
                "allow_network_mcp": False,
                "allowed_domains": [],
                "pii_redact_outbound": True,
            }
        ),
        encoding="utf-8",
    )

    try:
        monkeypatch.setenv("DATAPILOT_NETWORK_POLICY_FILE", str(policy_file))
        monkeypatch.delenv("DATAPILOT_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("OLLAMA_PLANNER_MODEL", raising=False)
        monkeypatch.delenv("OLLAMA_MODEL", raising=False)
        monkeypatch.setenv("OLLAMA_URL", mock_origin)
        monkeypatch.setenv("OLLAMA_API_KEY", "ol_test_secret_key")
        monkeypatch.setattr(ollama_service, "OLLAMA_URL", mock_origin)
        monkeypatch.setattr(ollama_service, "OLLAMA_API_KEY", "ol_test_secret_key", raising=False)
        monkeypatch.setattr(ollama_service, "_active_model", None)
        monkeypatch.setattr(ollama_service, "_model_cache", [])

        model_gateway.config.active_provider = ProviderType.OLLAMA
        model_gateway.config.active_model = "qwen2.5:7b-instruct"
        model_gateway.config.provider_endpoints[ProviderType.OLLAMA.value] = mock_origin
        ollama_adapter = model_gateway.get_adapter(ProviderType.OLLAMA)
        ollama_adapter.endpoint_url = mock_origin
        ollama_adapter.api_key = "ol_test_secret_key"

        orig_is_local = OllamaService._is_local_endpoint

        def _patched_is_local(endpoint_url: str) -> bool:
            cleaned = str(endpoint_url or "").strip().rstrip("/")
            if cleaned == mock_origin or cleaned.startswith(mock_origin + "/"):
                return False
            return orig_is_local(endpoint_url)

        monkeypatch.setattr(OllamaService, "_is_local_endpoint", staticmethod(_patched_is_local))

        # 1) Air-Gap ON -> fail closed with EXTERNAL_LLM_DISABLED and zero HTTP hits
        readiness_blocked = ollama_service.verify_ready()
        assert readiness_blocked.ready is False
        assert readiness_blocked.error_code == "EXTERNAL_LLM_DISABLED"

        res_blocked = CopilotReActAgent().run(
            query="Top regions by revenue",
            df=df,
            dataset_id=ds_id,
            dataset_name="golden_sales.csv",
            mode="act",
            model="qwen2.5:7b-instruct",
        )
        assert res_blocked["status"] == "FAILED"
        assert res_blocked["error_code"] == "EXTERNAL_LLM_DISABLED"
        assert len(state.all_hits) == 0

        # 2) Online allowed + OLLAMA_API_KEY -> Bearer auth + mandatory PII/secret scrubbing + clean SUCCEEDED
        policy_file.write_text(
            json.dumps(
                {
                    "air_gap_mode": False,
                    "allow_web_search": True,
                    "allow_network_mcp": False,
                    "allowed_domains": [],
                    "pii_redact_outbound": True,
                }
            ),
            encoding="utf-8",
        )

        readiness_ok = ollama_service.verify_ready()
        assert readiness_ok.ready is True, readiness_ok
        assert readiness_ok.model == "qwen2.5:7b-instruct"

        sensitive_email = "alice.secret@corp.com"
        sensitive_phone = "+1-555-019-8877"
        sensitive_key = "sk-livesecret123456789"

        res_ok = CopilotReActAgent().run(
            query=(
                f"Top regions by revenue for {sensitive_email} "
                f"phone {sensitive_phone} key {sensitive_key}"
            ),
            df=df,
            dataset_id=ds_id,
            dataset_name="golden_sales.csv",
            mode="act",
            model="qwen2.5:7b-instruct",
        )
        assert res_ok["status"] == "SUCCEEDED", res_ok
        assert res_ok["tool_calls"][0]["tool"] == "query_sql"
        assert res_ok["tool_calls"][0]["ok"] is True
        assert res_ok["artifacts"]["table"]["rows"][0]["region"] == "North"
        assert res_ok["artifacts"]["table"]["rows"][0]["rev"] == 450.0
        assert "North leads total revenue at 450.0" in res_ok["answer"]

        # Also exercise direct ollama_service outbound scrubbing without CopilotReActAgent pre-tokenization
        direct_events = list(
            ollama_service.chat_with_tools_stream(
                OllamaRequest(
                    prompt="",
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f"Direct payload check: {sensitive_email}, "
                                f"{sensitive_phone}, {sensitive_key}"
                            ),
                        }
                    ],
                    model="qwen2.5:7b-instruct",
                )
            )
        )
        assert direct_events[-1]["type"] == "message"
        assert "North leads total revenue at 450.0" in direct_events[-1]["content"]

        assert len(state.chat_requests) >= 3
        for hit in state.all_hits:
            assert hit["headers"].get("authorization") == "Bearer ol_test_secret_key"

        for chat_req in state.chat_requests:
            serialized = json.dumps(chat_req["body"], ensure_ascii=False)
            assert sensitive_email not in serialized
            assert sensitive_phone not in serialized
            assert "555-019-8877" not in serialized
            assert sensitive_key not in serialized

        direct_serialized = json.dumps(state.chat_requests[-1]["body"], ensure_ascii=False)
        assert "PII_EMAIL_" in direct_serialized
        assert "PII_PHONE_" in direct_serialized
        assert "[REDACTED_SECRET]" in direct_serialized
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        _unregister_dataset(ds_id)


def test_network_policy_allow_cloud_llm_independent_from_web_and_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    policy_file = tmp_path / "network_policy_cloud_qwen.json"
    monkeypatch.setenv("DATAPILOT_NETWORK_POLICY_FILE", str(policy_file))
    monkeypatch.setattr(network_policy_manager, "_policy_file_override", None)

    mgr = NetworkPolicyManager(policy_file=policy_file)

    default_pol = mgr.get_policy()
    assert default_pol["air_gap_mode"] is True
    assert default_pol["allow_cloud_llm"] is False
    assert default_pol["allow_web_search"] is False
    assert default_pol["allow_network_mcp"] is False
    assert mgr.can_call_external_llm() is False
    assert mgr.is_air_gapped() is True
    assert network_policy_manager.can_call_external_llm() is False

    with pytest.raises(ValueError, match="allow_cloud_llm"):
        mgr.update_policy(allow_cloud_llm="yes")  # type: ignore[arg-type]

    cloud_pol = mgr.update_policy(allow_cloud_llm=True)
    assert cloud_pol["allow_cloud_llm"] is True
    assert cloud_pol["air_gap_mode"] is False
    assert cloud_pol["allow_web_search"] is False
    assert cloud_pol["allow_network_mcp"] is False
    assert mgr.can_call_external_llm() is True
    assert network_policy_manager.can_call_external_llm() is True

    reloaded_pol = NetworkPolicyManager(policy_file=policy_file).get_policy()
    assert reloaded_pol == cloud_pol

    # Web search stays blocked independently when only allow_cloud_llm is enabled
    web_obs, _ = validate_and_execute_copilot_tool("web_search", {"query": "test"}, {})
    assert web_obs["ok"] is False

    reset_pol = mgr.update_policy(air_gap_mode=True)
    assert reset_pol["air_gap_mode"] is True
    assert reset_pol["allow_cloud_llm"] is False
    assert reset_pol["allow_web_search"] is False
    assert reset_pol["allow_network_mcp"] is False
    assert mgr.can_call_external_llm() is False


class _MockTagHTTPResponse:
    def __init__(self, payload: Dict[str, Any], status: int = 200) -> None:
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._raw if n is None or n < 0 else self._raw[:n]

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> "_MockTagHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return False


def test_api_models_active_enforces_airgap_and_ssrf_and_allows_cloud_qwen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    policy_file = tmp_path / "network_policy_api_models.json"
    monkeypatch.setenv("DATAPILOT_NETWORK_POLICY_FILE", str(policy_file))
    monkeypatch.setattr(network_policy_manager, "_policy_file_override", None)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)

    token = "cloud-qwen-api-test-token"
    monkeypatch.setenv("DATAPILOT_API_TOKEN", token)
    headers = {"Authorization": f"Bearer {token}"}
    secret_key = "ol_live_qwen_secret_987654321"

    urlopen_calls: List[str] = []

    def _forbid_urlopen(req: Any, *_args: Any, **_kwargs: Any):
        url = getattr(req, "full_url", str(req))
        urlopen_calls.append(url)
        raise AssertionError(f"urllib.request.urlopen must NOT be called when blocked: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_urlopen)

    with TestClient(app) as client:
        try:
            # 1. Air-Gap active -> block external cloud Ollama & SSRF metadata with 403 and zero sockets
            r_cloud = client.post(
                "/api/models/active",
                json={
                    "provider": "ollama",
                    "model": "qwen3-coder:480b-cloud",
                    "endpoint_url": "https://ollama.com",
                    "api_key": secret_key,
                    "verify_health": True,
                },
                headers=headers,
            )
            assert r_cloud.status_code == 403
            assert r_cloud.json()["detail"]["code"] == "EXTERNAL_LLM_DISABLED"
            assert secret_key not in r_cloud.text
            assert urlopen_calls == []

            r_ssrf = client.post(
                "/api/models/active",
                json={
                    "provider": "ollama",
                    "model": "qwen3-coder:480b-cloud",
                    "endpoint_url": "http://169.254.169.254/latest/meta-data",
                    "api_key": secret_key,
                    "verify_health": True,
                },
                headers=headers,
            )
            assert r_ssrf.status_code == 403
            assert r_ssrf.json()["detail"]["code"] == "EXTERNAL_LLM_DISABLED"
            assert secret_key not in r_ssrf.text
            assert urlopen_calls == []

            r_ping_blocked = client.post(
                "/api/models/ping",
                json={"provider": "ollama", "endpoint_url": "https://ollama.com"},
                headers=headers,
            )
            assert r_ping_blocked.status_code == 403
            assert r_ping_blocked.json()["detail"]["code"] == "EXTERNAL_LLM_DISABLED"
            assert urlopen_calls == []

            # 2. Enable allow_cloud_llm=True via /api/copilot/network-policy
            pol_resp = client.post(
                "/api/copilot/network-policy",
                json={"allow_cloud_llm": True},
                headers=headers,
            )
            assert pol_resp.status_code == 200
            pol_json = pol_resp.json()
            assert pol_json["allow_cloud_llm"] is True
            assert pol_json["air_gap_mode"] is False
            assert pol_json["allow_web_search"] is False
            assert pol_json["allow_network_mcp"] is False

            # 3. SSRF metadata URL STILL fails closed with 403 even with allow_cloud_llm=True
            for verify_flag in (True, False):
                r_ssrf_open = client.post(
                    "/api/models/active",
                    json={
                        "provider": "ollama",
                        "model": "qwen3-coder:480b-cloud",
                        "endpoint_url": "http://169.254.169.254/latest/meta-data",
                        "api_key": secret_key,
                        "verify_health": verify_flag,
                    },
                    headers=headers,
                )
                assert r_ssrf_open.status_code == 403
                assert r_ssrf_open.json()["detail"]["code"] == "EXTERNAL_LLM_DISABLED"
                assert secret_key not in r_ssrf_open.text

            r_ping_ssrf = client.post(
                "/api/models/ping",
                json={"provider": "ollama", "endpoint_url": "http://169.254.169.254/latest/meta-data"},
                headers=headers,
            )
            assert r_ping_ssrf.status_code == 403
            assert r_ping_ssrf.json()["detail"]["code"] == "EXTERNAL_LLM_DISABLED"
            assert urlopen_calls == []

            # 4. Missing API key for Ollama Cloud fails closed before socket
            r_nokey = client.post(
                "/api/models/active",
                json={
                    "provider": "ollama",
                    "model": "qwen3-coder:480b-cloud",
                    "endpoint_url": "https://ollama.com",
                    "api_key": "",
                    "verify_health": True,
                },
                headers=headers,
            )
            assert r_nokey.status_code == 400
            assert r_nokey.json()["detail"]["code"] == "API_KEY_MISSING"
            assert urlopen_calls == []

            # 5. Mock https://ollama.com/api/tags -> switch succeeds with 200 & zero key leakage
            captured_tags_reqs: List[Dict[str, Any]] = []

            def _mock_ollama_cloud_urlopen(req: Any, *_args: Any, **_kwargs: Any):
                req_url = getattr(req, "full_url", str(req))
                req_headers = {k.lower(): v for k, v in req.header_items()}
                captured_tags_reqs.append({"url": req_url, "headers": req_headers})
                if req_url == "https://ollama.com/api/tags":
                    return _MockTagHTTPResponse(
                        {"models": [{"name": "qwen3-coder:480b-cloud", "size": 0}]},
                        status=200,
                    )
                raise AssertionError(f"Unexpected mocked URL: {req_url}")

            monkeypatch.setattr(urllib.request, "urlopen", _mock_ollama_cloud_urlopen)

            ok_resp = client.post(
                "/api/models/active",
                json={
                    "provider": "ollama",
                    "model": "qwen3-coder:480b-cloud",
                    "endpoint_url": "https://ollama.com",
                    "api_key": secret_key,
                    "verify_health": True,
                },
                headers=headers,
            )
            assert ok_resp.status_code == 200, ok_resp.text
            ok_data = ok_resp.json()
            assert ok_data["active_provider"] == "ollama"
            assert ok_data["active_model"] == "qwen3-coder:480b-cloud"
            assert ok_data["is_available"] is True
            assert ok_data["endpoint_url"] == "https://ollama.com"
            assert secret_key not in ok_resp.text
            assert len(captured_tags_reqs) == 1
            assert captured_tags_reqs[0]["url"] == "https://ollama.com/api/tags"
            assert captured_tags_reqs[0]["headers"].get("authorization") == f"Bearer {secret_key}"

            ping_ok = client.post(
                "/api/models/ping",
                json={"provider": "ollama", "endpoint_url": "https://ollama.com"},
                headers=headers,
            )
            assert ping_ok.status_code == 200, ping_ok.text
            assert ping_ok.json()["is_available"] is True
            assert secret_key not in ping_ok.text
        finally:
            reset_resp = client.post(
                "/api/models/active",
                json={
                    "provider": "ollama",
                    "endpoint_url": "http://localhost:11434",
                    "model": "qwen2.5:7b-instruct",
                    "api_key": "",
                    "verify_health": False,
                },
                headers=headers,
            )
            assert reset_resp.status_code == 200


