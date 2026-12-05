"""
Independent Adversarial QA & Integration Tests for Phase 30:
Clean Structured Execution Trace & Noise-Free Console Logs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.agent import copilot_tools
from backend.agent.copilot_agent import copilot_react_agent
from backend.agent.copilot_tools import CopilotToolContext
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.core.execution_trace import (
    HealthProbeAccessFilter,
    attach_uvicorn_access_filter,
    configure_root_logging,
    get_trace_request_id,
    resolve_origin,
    sanitize_for_trace,
    trace_event,
    trace_scope,
)
from backend.core.run_events import dataset_version_manager
from backend.governance.pii_sanitizer import pii_vault
from backend.intelligence.ollama_service import ollama_service
from backend.main import app


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _clean_subproc_env(extra: Dict[str, str]) -> Dict[str, str]:
    env = dict(os.environ)
    for k in ("DATAPILOT_LOG_FILE", "DATAPILOT_NO_CONSOLE_LOG", "DATAPILOT_SESSION_LOG"):
        env.pop(k, None)
    env.update(extra)
    return env


def _register_test_dataset(ds_id: str, df: pd.DataFrame, name: str = "trace_test.csv") -> None:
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


def _unregister_test_dataset(ds_id: str) -> None:
    dataset_registry.unregister(ds_id)
    dataset_version_manager._histories.pop(ds_id, None)


def test_startup_hygiene_main_single_emission_and_propagation(tmp_path: Path):
    log_file = tmp_path / "backend_startup.log"
    script = """
import json, logging
import backend.main
import modules.capability_registry
import modules.planning_agent
import modules.execution_engine

root = logging.getLogger()
mod_names = [
    "modules.capability_registry",
    "modules.planning_agent",
    "modules.execution_engine",
]
mod_state = {
    name: {
        "propagate": logging.getLogger(name).propagate,
        "handlers": [type(h).__name__ for h in logging.getLogger(name).handlers],
    }
    for name in mod_names
}
root_handlers = [type(h).__name__ for h in root.handlers]
print(json.dumps({"root_handlers": root_handlers, "modules": mod_state}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(WORKSPACE_ROOT),
        env=_clean_subproc_env({"DATAPILOT_LOG_FILE": str(log_file)}),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])

    assert info["root_handlers"].count("RotatingFileHandler") == 1
    assert info["root_handlers"].count("StreamHandler") == 1

    for mod_name, state in info["modules"].items():
        assert state["propagate"] is True, f"{mod_name} must retain propagate=True"
        assert state["handlers"] == [], f"{mod_name} must not attach module handlers: {state['handlers']}"

    log_lines = log_file.read_text(encoding="utf-8").splitlines()
    ready_lines = [line for line in log_lines if "CapabilityRegistry ready:" in line]
    assert len(ready_lines) == 1, f"Expected exactly 1 CapabilityRegistry ready line, got: {ready_lines}"

    # No duplicate log lines emitted for capability_registry or planning_agent startup
    cap_lines = [line for line in log_lines if " - modules.capability_registry - INFO - " in line]
    plan_lines = [line for line in log_lines if " - modules.planning_agent - INFO - " in line]
    assert len(cap_lines) == len(set(cap_lines)), f"Duplicate capability_registry INFO lines: {cap_lines}"
    assert len(plan_lines) == len(set(plan_lines)), f"Duplicate planning_agent INFO lines: {plan_lines}"

    # Verify stdout doesn't get double-emitted CapabilityRegistry lines either
    stdout_ready = [line for line in proc.stdout.splitlines() if "CapabilityRegistry ready:" in line]
    assert len(stdout_ready) <= 1, f"Duplicate stdout CapabilityRegistry ready lines: {stdout_ready}"


def test_startup_hygiene_production_entry_file_only_no_console_stream(tmp_path: Path):
    log_file = tmp_path / "prod_startup.log"
    script = """
import json, logging
import backend.production_entry

root = logging.getLogger()
rotating = [
    type(h).__name__
    for h in root.handlers
    if isinstance(h, logging.handlers.RotatingFileHandler)
]
console_streams = [
    type(h).__name__
    for h in root.handlers
    if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
]
print(json.dumps({"rotating": rotating, "console_streams": console_streams}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(WORKSPACE_ROOT),
        env=_clean_subproc_env({"DATAPILOT_LOG_FILE": str(log_file)}),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len(info["rotating"]) == 1, f"Expected 1 RotatingFileHandler, got {info['rotating']}"
    assert len(info["console_streams"]) == 0, f"Expected 0 console StreamHandlers, got {info['console_streams']}"
    assert log_file.exists()
    assert "CapabilityRegistry ready:" in log_file.read_text(encoding="utf-8")


def test_configure_root_logging_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log_file = tmp_path / "idempotent.log"
    monkeypatch.setenv("DATAPILOT_LOG_FILE", str(log_file))
    monkeypatch.delenv("DATAPILOT_NO_CONSOLE_LOG", raising=False)
    root = logging.getLogger()
    before_files = [
        h for h in root.handlers
        if isinstance(h, RotatingFileHandler)
        and os.path.normcase(os.path.abspath(h.baseFilename)) == os.path.normcase(os.path.abspath(log_file))
    ]
    assert len(before_files) == 0

    try:
        configure_root_logging()
        configure_root_logging()
        after_files = [
            h for h in root.handlers
            if isinstance(h, RotatingFileHandler)
            and os.path.normcase(os.path.abspath(h.baseFilename)) == os.path.normcase(os.path.abspath(log_file))
        ]
        assert len(after_files) == 1
    finally:
        for h in list(root.handlers):
            if isinstance(h, RotatingFileHandler) and os.path.normcase(os.path.abspath(h.baseFilename)) == os.path.normcase(os.path.abspath(log_file)):
                root.removeHandler(h)
                h.close()


def _make_access_record(msg: str, args: Any = ()) -> logging.LogRecord:
    rec = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="uvicorn/protocols/http/h11_impl.py",
        lineno=478,
        msg=msg,
        args=(),
        exc_info=None,
    )
    rec.args = args
    return rec


def test_health_probe_access_filter_suppression_and_visibility():
    flt = HealthProbeAccessFilter()

    # 1. Suppressed via 5-tuple uvicorn args
    suppressed_tuples = [
        ("127.0.0.1:5000", "GET", "/health", "1.1", 200),
        ("127.0.0.1:5000", "GET", "/livez?check=1", "1.1", 200),
        ("127.0.0.1:5000", "HEAD", "/api/v2/health", "1.1", 204),
        ("127.0.0.1:5000", "GET", "/favicon.ico", "1.1", 304),
        ("127.0.0.1:5000", "get", "/livez?check=1&ts=9", "1.1", "200"),
    ]
    for args in suppressed_tuples:
        rec = _make_access_record('%s - "%s %s HTTP/%s" %s', args)
        assert flt.filter(rec) is False, f"Expected suppression for tuple args {args}"

    # 2. Suppressed via formatted message
    suppressed_msgs = [
        '127.0.0.1:51234 - "GET /health HTTP/1.1" 200',
        '127.0.0.1:51234 - "GET /livez?check=1 HTTP/1.1" 200',
        '127.0.0.1:51234 - "HEAD /api/v2/health HTTP/1.1" 204',
        '127.0.0.1:51234 - "GET /favicon.ico HTTP/1.1" 304',
    ]
    for msg in suppressed_msgs:
        rec = _make_access_record(msg)
        assert flt.filter(rec) is False, f"Expected suppression for formatted msg {msg}"

    # 3. Passed via 5-tuple uvicorn args (errors & real endpoints)
    passed_tuples = [
        ("127.0.0.1:5000", "GET", "/health", "1.1", 503),
        ("127.0.0.1:5000", "GET", "/livez", "1.1", 500),
        ("127.0.0.1:5000", "POST", "/api/datasets/authorize-source", "1.1", 404),
        ("127.0.0.1:5000", "POST", "/api/chat/stream", "1.1", 200),
        ("127.0.0.1:5000", "POST", "/health", "1.1", 200),
        ("127.0.0.1:5000", "GET", "/health/details", "1.1", 200),
    ]
    for args in passed_tuples:
        rec = _make_access_record('%s - "%s %s HTTP/%s" %s', args)
        assert flt.filter(rec) is True, f"Expected pass-through for tuple args {args}"

    # 4. Passed via formatted message
    passed_msgs = [
        '127.0.0.1:51234 - "GET /health HTTP/1.1" 503',
        '127.0.0.1:51234 - "GET /livez HTTP/1.1" 500',
        '127.0.0.1:51234 - "POST /api/datasets/authorize-source HTTP/1.1" 404',
        '127.0.0.1:51234 - "POST /api/chat/stream HTTP/1.1" 200',
    ]
    for msg in passed_msgs:
        rec = _make_access_record(msg)
        assert flt.filter(rec) is True, f"Expected pass-through for formatted msg {msg}"

    # 5. Hostile / malformed records must fail open (return True, never crash)
    weird_records = [
        _make_access_record("", ()),
        _make_access_record("%s %s", ("only_one",)),
        _make_access_record('%s - "%s %s HTTP/%s" %s', ("a", "GET", "/health", "1.1", "not_a_number")),
        _make_access_record("arbitrary log message", {"unexpected": "dict"}),
        _make_access_record("GET /health", ("extra",)),
    ]
    for rec in weird_records:
        assert flt.filter(rec) is True

    # 6. TestClient(app) lifespan attaches HealthProbeAccessFilter idempotently on uvicorn.access
    uv_logger = logging.getLogger("uvicorn.access")
    with TestClient(app) as client:
        res = client.get("/livez")
        assert res.status_code == 200
        filters = [f for f in uv_logger.filters if isinstance(f, HealthProbeAccessFilter)]
        assert len(filters) == 1
        assert attach_uvicorn_access_filter() is False
        assert len([f for f in uv_logger.filters if isinstance(f, HealthProbeAccessFilter)]) == 1


def test_sanitize_for_trace_side_effect_free_redaction_and_hostile_shapes():
    audit_len_before = len(pii_vault._audit_log)
    counters_before = dict(pii_vault._counters)

    jwt_bearer = (
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    )
    raw_secrets_and_pii = [
        "alice.corp@example.com",
        "ABCDE1234F",
        "234123412346",
        "123-45-6789",
        "192.168.42.77",
        "+1 (415) 555-0199",
        "415-555-0199",
        jwt_bearer,
        "sk-1234567890abcdef",
        "postgresql://admin:SecretPass123!@db.local/prod",
        "hi\nTRACE | req=fake",
        "line1\r\nTRACE | req=forged\tcol",
    ]

    sanitized_samples = [sanitize_for_trace(val, max_len=500) for val in raw_secrets_and_pii]
    joined = " | ".join(str(x) for x in sanitized_samples)

    forbidden_leaks = [
        "alice.corp@example.com",
        "ABCDE1234F",
        "234123412346",
        "123-45-6789",
        "192.168.42.77",
        "415) 555-0199",
        "415-555-0199",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        "sk-1234567890abcdef",
        "SecretPass123!",
    ]
    for leak in forbidden_leaks:
        assert leak not in joined, f"Leak detected in sanitized output: {leak} -> {joined}"

    assert "\n" not in sanitized_samples[-2] and "\r" not in sanitized_samples[-2]
    assert "\n" not in sanitized_samples[-1] and "\r" not in sanitized_samples[-1]
    assert "\t" not in sanitized_samples[-1]

    # Nested sensitive keys, omitted binary payloads, circular references, and >5 nesting depth
    cyclic_dict: Dict[str, Any] = {"ok": "val"}
    cyclic_dict["self"] = cyclic_dict
    cyclic_list: List[Any] = [1]
    cyclic_list.append(cyclic_list)

    deep_obj: Dict[str, Any] = {"leaf": "sk-1234567890abcdef"}
    for lvl in range(6):
        deep_obj = {f"lvl_{lvl}": deep_obj}

    complex_payload = {
        "password": "my-real-password-123",
        "api_key": "sk-9999999999999999",
        "Authorization": jwt_bearer,
        "image_base64": "data:image/png;base64," + ("A" * 500),
        "cycle_d": cyclic_dict,
        "cycle_l": cyclic_list,
        "deep": deep_obj,
    }
    sanitized_complex = sanitize_for_trace(complex_payload)
    assert sanitized_complex["password"] == "[REDACTED]"
    assert sanitized_complex["api_key"] == "[REDACTED]"
    assert sanitized_complex["Authorization"] == "[REDACTED]"
    assert sanitized_complex["image_base64"] == "<omitted>"
    assert sanitized_complex["cycle_d"]["self"] == "<cycle>"
    assert sanitized_complex["cycle_l"][1] == "<cycle>"
    rendered_complex = json.dumps(sanitized_complex)
    assert "my-real-password-123" not in rendered_complex
    assert "sk-9999999999999999" not in rendered_complex
    assert "sk-1234567890abcdef" not in rendered_complex
    assert "<dict len=" in rendered_complex

    # Adversarial log injection inside trace_scope / req_id must also stay single-line
    with trace_scope("req-bad\nTRACE | req=fake\r\n"):
        line = trace_event("test.hop", msg="hello\nTRACE | req=forged")
        assert "\n" not in line and "\r" not in line
        assert len(line.splitlines()) == 1
        assert line.startswith("TRACE | req=req-bad")

    assert len(pii_vault._audit_log) == audit_len_before
    assert dict(pii_vault._counters) == counters_before


def _parse_trace_records(records: List[logging.LogRecord]) -> List[str]:
    return [
        r.getMessage()
        for r in records
        if r.name == "datapilot.trace" or r.getMessage().startswith("TRACE |")
    ]


def test_end_to_end_correlated_trace_and_sanitization_success_and_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "trace-e2e-secret-token")
    monkeypatch.delenv("DATAPILOT_DATA_DIR", raising=False)
    headers = {"Authorization": "Bearer trace-e2e-secret-token"}

    ds_id = f"ds_trace_{uuid.uuid4().hex[:8]}"
    df = pd.DataFrame({"region": ["US", "EU"], "revenue": [100, 250]})
    _register_test_dataset(ds_id, df, name="sales_trace.csv")
    orig_policy = workspace_registry.get_policy()

    secret_token = "sk-1234567890abcdef"
    secret_email = "alice.audit@example.com"
    secret_jwt = (
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiJ0ZXN0In0."
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    )

    try:
        workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
        # --- Scenario 1: /api/chat/stream SUCCEEDING query_sql with PII & secret in query + SQL ---
        turns_ok = {"n": 0}

        def fake_stream_ok(request):
            turns_ok["n"] += 1
            if turns_ok["n"] == 1:
                yield {
                    "type": "message",
                    "content": "",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_sql_ok",
                            "type": "function",
                            "function": {
                                "name": "query_sql",
                                "arguments": {
                                    "query": (
                                        f"SELECT region, revenue, '{secret_email}' AS tag, "
                                        f"'{secret_token}' AS tok FROM active_dataset ORDER BY revenue DESC"
                                    )
                                },
                            },
                        }],
                    },
                    "metrics": {"model_used": "qwen2.5:3b-instruct", "prompt_eval_count": 30, "eval_count": 12},
                }
            else:
                yield {"type": "token", "text": "Top region is EU with 250."}
                yield {
                    "type": "message",
                    "content": "Top region is EU with 250.",
                    "message": {"role": "assistant", "content": "Top region is EU with 250."},
                    "metrics": {"model_used": "qwen2.5:3b-instruct", "prompt_eval_count": 40, "eval_count": 8},
                }

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream_ok)
        caplog.clear()
        with TestClient(app) as client:
            with caplog.at_level(logging.INFO):
                resp = client.post(
                    "/api/chat/stream",
                    json={
                        "query": f"Summarize revenue for {secret_email} using {secret_token} and {secret_jwt}",
                        "dataset_id": ds_id,
                        "mode": "act",
                    },
                    headers=headers,
                )
        assert resp.status_code == 200
        assert "run_completed" in resp.text

        trace_lines = _parse_trace_records(caplog.records)
        assert trace_lines, "Expected TRACE | lines from /api/chat/stream"
        reqs = set()
        hops = []
        for line in trace_lines:
            assert "\n" not in line and "\r" not in line
            m_req = re.search(r"TRACE \| req=([^\s|]+)", line)
            m_hop = re.search(r"\| hop=([^\s|]+)", line)
            assert m_req and m_hop, f"Malformed TRACE line: {line}"
            reqs.add(m_req.group(1))
            hops.append(m_hop.group(1))

        assert len(reqs) == 1, f"All hops must share ONE correlation ID, got: {reqs}\nLines:\n" + "\n".join(trace_lines)
        corr_id = next(iter(reqs))
        assert corr_id.startswith("req-"), f"Expected req-... ID, got {corr_id}"

        expected_hops = [
            "api.enter",
            "router.decision",
            "agent.tools",
            "llm.turn",
            "tool.dispatch",
            "tool.delegate",
            "tool.result",
            "run.complete",
            "api.exit",
        ]
        for h in expected_hops:
            assert h in hops, f"Missing hop {h!r} in trace hops {hops}"

        all_log_text = "\n".join(r.getMessage() for r in caplog.records)
        # Preserve legacy log contracts
        assert "[copilot] run_start" in all_log_text
        assert "turn=1/" in all_log_text
        assert "tool_name=query_sql" in all_log_text
        assert "ok=True" in all_log_text
        assert "[query_sql] executing:" in all_log_text

        # Redaction across ALL emitted logs ([copilot], [query_sql], TRACE |)
        for leak in (secret_token, secret_email, "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"):
            assert leak not in all_log_text, f"Secret/PII {leak!r} leaked in logs:\n{all_log_text}"

        # --- Scenario 2: /api/chat/stream FAILING query_sql (DuckDB literal error quoting secret + invalid col) ---
        turns_fail = {"n": 0}

        def fake_stream_fail(request):
            turns_fail["n"] += 1
            if turns_fail["n"] == 1:
                yield {
                    "type": "message",
                    "content": "",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_sql_fail",
                            "type": "function",
                            "function": {
                                "name": "query_sql",
                                "arguments": {
                                    "query": (
                                        f"SELECT CAST('{secret_token}' AS INT) AS bad, "
                                        f"'{secret_email}' AS tag FROM active_dataset"
                                    )
                                },
                            },
                        }],
                    },
                    "metrics": {"model_used": "qwen2.5:3b-instruct"},
                }
            else:
                yield {"type": "token", "text": "SQL query failed."}
                yield {
                    "type": "message",
                    "content": "SQL query failed.",
                    "message": {"role": "assistant", "content": "SQL query failed."},
                    "metrics": {"model_used": "qwen2.5:3b-instruct"},
                }

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream_fail)
        caplog.clear()
        with TestClient(app) as client:
            with caplog.at_level(logging.INFO):
                fail_resp = client.post(
                    "/api/chat/stream",
                    json={
                        "query": f"Filter by secret {secret_token} and {secret_email}",
                        "dataset_id": ds_id,
                        "mode": "act",
                    },
                    headers=headers,
                )
        assert fail_resp.status_code == 200
        fail_traces = _parse_trace_records(caplog.records)
        fail_reqs = {re.search(r"TRACE \| req=([^\s|]+)", l).group(1) for l in fail_traces}
        assert len(fail_reqs) == 1
        assert next(iter(fail_reqs)).startswith("req-")
        assert any(
            re.search(r"origin=(backend|modules)/[^\s|]+:\d+", line)
            for line in fail_traces
        ), "Failure trace must include origin=relpath:line:\n" + "\n".join(fail_traces)

        fail_log_text = "\n".join(r.getMessage() for r in caplog.records)
        assert "[query_sql] failed:" in fail_log_text
        assert "[copilot] run_failed" in fail_log_text
        for leak in (secret_token, secret_email):
            assert leak not in fail_log_text, f"Secret/PII {leak!r} leaked in failure logs:\n{fail_log_text}"

        # --- Scenario 3: CopilotReActAgent.run with invalid column AND raised tool handler exception ---
        turns_exc = {"n": 0}

        def fake_stream_invalid_col(request):
            turns_exc["n"] += 1
            if turns_exc["n"] == 1:
                yield {
                    "type": "message",
                    "content": "",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_invalid_col",
                            "type": "function",
                            "function": {
                                "name": "query_sql",
                                "arguments": {
                                    "query": f"SELECT missing_col FROM active_dataset WHERE region = '{secret_email}'"
                                },
                            },
                        }],
                    },
                    "metrics": {"model_used": "qwen2.5:3b-instruct"},
                }
            else:
                yield {
                    "type": "message",
                    "content": "Column missing_col does not exist.",
                    "message": {"role": "assistant", "content": "Column missing_col does not exist."},
                    "metrics": {"model_used": "qwen2.5:3b-instruct"},
                }

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream_invalid_col)
        caplog.clear()
        with trace_scope("req-agent-colfail"):
            with caplog.at_level(logging.INFO):
                agent_res = copilot_react_agent.run(
                    query=f"Run SQL for {secret_email} with {secret_token}",
                    ctx=CopilotToolContext(
                        mode="act",
                        dataset_id=ds_id,
                        df=df,
                        dataset_name="sales_trace.csv",
                        task_id="req-agent-colfail",
                    ),
                )
        assert agent_res["status"] == "FAILED"
        colfail_traces = _parse_trace_records(caplog.records)
        assert all("req=req-agent-colfail" in line for line in colfail_traces)
        assert any("hop=tool.handler_error" in line and re.search(r"origin=backend/[^\s|]+:\d+", line) for line in colfail_traces)
        colfail_text = "\n".join(r.getMessage() for r in caplog.records)
        assert secret_token not in colfail_text
        assert secret_email not in colfail_text

        # Raised exception from handler captures exact exception origin=relpath:line
        def raising_sql_handler(args, context):
            raise RuntimeError(f"boom for {secret_email} token={secret_token}")

        spec = copilot_tools.COPILOT_TOOL_CATALOG["query_sql"]
        monkeypatch.setattr(spec, "handler", raising_sql_handler)
        turns_raise = {"n": 0}

        def fake_stream_raise(request):
            turns_raise["n"] += 1
            if turns_raise["n"] == 1:
                yield {
                    "type": "message",
                    "content": "",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_raise",
                            "type": "function",
                            "function": {
                                "name": "query_sql",
                                "arguments": {"query": "SELECT region FROM active_dataset"},
                            },
                        }],
                    },
                    "metrics": {"model_used": "qwen2.5:3b-instruct"},
                }
            else:
                yield {
                    "type": "message",
                    "content": "Tool raised an exception.",
                    "message": {"role": "assistant", "content": "Tool raised an exception."},
                    "metrics": {"model_used": "qwen2.5:3b-instruct"},
                }

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream_raise)
        caplog.clear()
        with trace_scope("req-agent-boom"):
            with caplog.at_level(logging.INFO):
                boom_res = copilot_react_agent.run(
                    query="Trigger tool exception",
                    ctx=CopilotToolContext(
                        mode="act",
                        dataset_id=ds_id,
                        df=df,
                        dataset_name="sales_trace.csv",
                        task_id="req-agent-boom",
                    ),
                )
        assert boom_res["status"] == "FAILED"
        boom_traces = _parse_trace_records(caplog.records)
        exc_lines = [l for l in boom_traces if "hop=tool.exception" in l]
        assert exc_lines, f"Expected tool.exception trace line, got:\n{boom_traces}"
        assert any(re.search(r"origin=(?:backend|tests)/[^\s|]+:\d+", l) for l in exc_lines), exc_lines
        boom_text = caplog.text + "\n" + "\n".join(r.getMessage() for r in caplog.records)
        assert secret_token not in boom_text, f"Secret leaked in exception logs:\n{boom_text}"
        assert secret_email not in boom_text, f"Email leaked in exception logs:\n{boom_text}"
    finally:
        workspace_registry.set_policy(orig_policy)
        _unregister_test_dataset(ds_id)
        assert get_trace_request_id() == "ephemeral"


def test_operator_exec_trace_hop_on_typed_operator():
    from backend.ds_engine.intent_schema import AnalysisIntentV2, TaskFamily
    from backend.ds_engine.operators.registry import TypedOperatorRegistry

    df = pd.DataFrame({"grp": ["A", "B", "A"], "val": [10.0, 20.0, 30.0]})
    cap_records: List[str] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            cap_records.append(record.getMessage())

    handler = _Collector()
    trace_logger = logging.getLogger("datapilot.trace")
    trace_logger.addHandler(handler)
    try:
        with trace_scope("req-op-check"):
            out = TypedOperatorRegistry.execute_intent(
                df=df,
                intent=AnalysisIntentV2(
                    task_family=TaskFamily.GROUP_AGGREGATION,
                    operations=["aggregate"],
                    grouping=["grp"],
                    subjects=["val"],
                    arguments={"aggregation": "sum"},
                ),
            )
            assert out.status == "SUCCEEDED"
            bad_out = TypedOperatorRegistry.execute_tool(df=df, tool_name="nonexistent_operator_xyz")
            assert bad_out.status == "FAILED"
    finally:
        trace_logger.removeHandler(handler)

    assert any("req=req-op-check | hop=operator.exec" in m and "status=SUCCEEDED" in m for m in cap_records)
    assert any(
        "req=req-op-check | hop=operator.exec" in m
        and "status=FAILED" in m
        and "origin=backend/ds_engine/operators/registry.py:" in m
        for m in cap_records
    )


def test_resolve_origin_returns_workspace_relpath_line():
    origin = resolve_origin(target=trace_event)
    assert origin is not None
    assert re.match(r"^backend/core/execution_trace\.py:\d+$", origin)


def test_electron_main_log_python_lines_handles_crlf_and_multiline():
    node_script = """
const fs = require('fs');
const assert = require('assert');
const vm = require('vm');
const src = fs.readFileSync('electron/main.cjs', 'utf8');
const match = src.match(/const logPythonLines = \\(chunk\\) => \\{[\\s\\S]*?\\n    \\};/);
assert(match, 'logPythonLines definition not found in electron/main.cjs');

const captured = [];
const sandbox = {
  console: {
    log: (...args) => captured.push(args.join(' ')),
  },
};
vm.runInNewContext(match[0] + '\\nthis.logPythonLines = logPythonLines;', sandbox);

sandbox.logPythonLines(Buffer.from('line one\\r\\n\\r\\nTRACE | req=req-1 | hop=api.enter\\nTRACE | req=req-1 | hop=api.exit\\r\\n'));
assert.deepStrictEqual(captured, [
  '[Python] line one',
  '[Python] TRACE | req=req-1 | hop=api.enter',
  '[Python] TRACE | req=req-1 | hop=api.exit',
]);
console.log('OK');
"""
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Node verification failed:\n{proc.stderr}\n{proc.stdout}"
    assert "OK" in proc.stdout
