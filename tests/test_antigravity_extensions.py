"""
DataPilot OS — Wave 1 Antigravity Extensions Verification & Adversarial Test Suite.
Covers:
1. TaskChecklistManager dynamic 1..N checklists & validation
2. BackgroundTaskManager authorized execution, polling, clean stop, & fail-closed boundaries
3. SkillRegistry & PluginManager discovery, frontmatter loading, & persistent toggling
4. MCPBridgeManager real stdio JSON-RPC 2.0 server lifecycle & AIRGAP_BLOCKED enforcement
5. resolve_model_execution_profile scaling across 3b / 7b / 32b models
6. SubagentRunner concurrent parallel worker isolation & scope guards
7. FastAPI /api/copilot/* endpoints & token authentication
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.agent.background_tasks import BackgroundTaskManager, background_task_manager
from backend.agent.mcp_bridge import MCPBridgeError, MCPBridgeManager, mcp_bridge
from backend.agent.permissions import workspace_registry
from backend.agent.plugin_manager import PluginManager
from backend.agent.skills_loader import SkillRegistry
from backend.agent.subagent_runner import SubagentRunner, resolve_model_execution_profile
from backend.agent.task_checklist import TaskChecklistManager
from backend.agent.windows_sandbox import sandbox_runner
from backend.intelligence.ollama_service import ollama_service
from backend.main import app


@pytest.fixture(autouse=True)
def _clean_workspace_registry():
    workspace_registry.clear()
    yield
    workspace_registry.clear()


def _wait_until(predicate, timeout_sec: float = 8.0, interval_sec: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_sec)
    return bool(predicate())


def _write_real_mcp_server_script(script_path: Path) -> None:
    """Write a standalone stdio JSON-RPC 2.0 MCP server in Python."""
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

    # Notifications have no id and must not receive a response
    if req_id is None:
        continue

    if method == "initialize":
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "local-test-mcp", "version": "1.0.0"},
            },
        })
    elif method == "tools/list":
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "echo",
                        "description": "Echo a message verbatim",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"message": {"type": "string"}},
                            "required": ["message"],
                        },
                    },
                    {
                        "name": "add_numbers",
                        "description": "Add two integers",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "number"},
                                "b": {"type": "number"},
                            },
                            "required": ["a", "b"],
                        },
                    },
                ]
            },
        })
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "echo":
            msg = str(args.get("message", ""))
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"echo:{msg}"}],
                    "isError": False,
                },
            })
        elif name == "add_numbers":
            total = float(args.get("a", 0)) + float(args.get("b", 0))
            if total.is_integer():
                total = int(total)
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": str(total)}],
                    "structuredContent": {"sum": total},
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
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resources": [
                    {
                        "uri": "datapilot://notes/readme",
                        "name": "readme",
                        "description": "Test MCP resource",
                        "mimeType": "text/plain",
                    }
                ]
            },
        })
    elif method == "resources/read":
        uri = params.get("uri")
        if uri == "datapilot://notes/readme":
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "text/plain",
                            "text": "DataPilot MCP resource payload OK",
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


# ---------------------------------------------------------------------------
# 1. TaskChecklistManager (Dynamic 1..N stages)
# ---------------------------------------------------------------------------

def test_task_checklist_manager_dynamic_steps_and_validation():
    mgr = TaskChecklistManager()

    for count in (2, 7, 10):
        steps = [
            {
                "title": f"Stage {i + 1}: Dynamic step",
                "status": "done" if i == 0 else ("in_progress" if i == 1 else "pending"),
            }
            for i in range(count)
        ]
        stored = mgr.set_steps("run-dynamic", steps)
        assert len(stored) == count
        fetched = mgr.get_steps("run-dynamic")
        assert len(fetched) == count
        assert [s["title"] for s in fetched] == [f"Stage {i + 1}: Dynamic step" for i in range(count)]

    # Defensive copy guarantee
    fetched_copy = mgr.get_steps("run-dynamic")
    fetched_copy[0]["title"] = "CORRUPTED"
    assert mgr.get_steps("run-dynamic")[0]["title"] == "Stage 1: Dynamic step"

    # Run isolation & clear
    mgr.set_steps("run-other", [{"title": "Keep me", "status": "pending"}])
    mgr.clear_steps("run-dynamic")
    assert mgr.get_steps("run-dynamic") == []
    assert len(mgr.get_steps("run-other")) == 1

    # Hostile inputs fail loudly
    with pytest.raises(ValueError):
        mgr.set_steps("   ", [{"title": "Step", "status": "pending"}])
    with pytest.raises(ValueError):
        mgr.set_steps("run-bad", [{"title": "   ", "status": "pending"}])
    with pytest.raises(ValueError):
        mgr.set_steps("run-bad", [{"title": "Valid", "status": "invalid_state"}])


# ---------------------------------------------------------------------------
# 2. BackgroundTaskManager (Authorized execution, polling, stop, containment)
# ---------------------------------------------------------------------------

def test_background_task_manager_lifecycle_and_fail_closed_security(tmp_path: Path):
    ws = tmp_path / "workspace"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    workspace_registry.authorize_workspace(str(ws))

    short_script = ws / "short_job.py"
    short_script.write_text(
        "import sys\nprint('line-one', flush=True)\nprint('line-two', flush=True)\n",
        encoding="utf-8",
    )

    sleep_script = ws / "sleep_job.py"
    sleep_script.write_text(
        "import time\nprint('sleeper-ready', flush=True)\n"
        "for _ in range(200):\n    time.sleep(0.1)\n",
        encoding="utf-8",
    )

    mgr = BackgroundTaskManager()
    started_ids: List[str] = []
    try:
        # Fail closed when AppContainer is unavailable and reduced isolation is not explicitly approved
        if not sandbox_runner.appcontainer_available():
            res_unapproved = mgr.start(
                f'"{sys.executable}" "{short_script}"',
                workspace_path=str(ws),
                label="unapproved-python-job",
            )
            assert res_unapproved["ok"] is False
            assert res_unapproved["error_code"] == "REDUCED_ISOLATION_APPROVAL_REQUIRED"

        # Start and poll short script to completion
        res_short = mgr.start(
            f'"{sys.executable}" "{short_script}"',
            workspace_path=str(ws),
            label="short-python-job",
            reduced_isolation_approved=True,
        )
        assert res_short["ok"] is True
        short_id = res_short["task_id"]
        started_ids.append(short_id)

        assert _wait_until(lambda: (mgr.status(short_id) or {}).get("status") == "completed", timeout_sec=8.0)
        st_short = mgr.status(short_id)
        assert st_short is not None
        assert st_short["exit_code"] == 0
        assert "line-one" in st_short["output"]
        assert "line-two" in st_short["output"]

        # Start sleeping script and stop cleanly
        res_sleep = mgr.start(
            f'"{sys.executable}" "{sleep_script}"',
            workspace_path=str(ws),
            label="sleeping-python-job",
            reduced_isolation_approved=True,
        )
        assert res_sleep["ok"] is True
        sleep_id = res_sleep["task_id"]
        started_ids.append(sleep_id)

        assert _wait_until(
            lambda: "sleeper-ready" in ((mgr.status(sleep_id) or {}).get("output") or ""),
            timeout_sec=8.0,
        )
        running_st = mgr.status(sleep_id)
        assert running_st is not None
        assert running_st["status"] == "running"

        stop_res = mgr.stop(sleep_id)
        assert stop_res["ok"] is True
        assert stop_res["status"] == "stopped"
        assert stop_res["already_stopped"] is False

        stop_again = mgr.stop(sleep_id)
        assert stop_again["ok"] is True
        assert stop_again["already_stopped"] is True

        # Fail-closed outside workspace
        res_outside = mgr.start(
            f'"{sys.executable}" "{short_script}"',
            workspace_path=str(outside),
            label="outside-attempt",
            reduced_isolation_approved=True,
        )
        assert res_outside["ok"] is False
        assert res_outside["error_code"] == "PATH_NOT_AUTHORIZED"

        # Fail-closed on blocked shell operators, interpreters, and destructive commands
        for blocked_cmd in (
            f'"{sys.executable}" "{short_script}" & echo injected',
            f'"{sys.executable}" "{short_script}" | findstr line',
            "cmd.exe /c dir",
            "powershell -Command Get-Date",
            "rm -rf /tmp/nonexistent",
            "",
        ):
            res_blocked = mgr.start(
                blocked_cmd,
                workspace_path=str(ws),
                reduced_isolation_approved=True,
            )
            assert res_blocked["ok"] is False
            assert res_blocked["error_code"] in {
                "UNTRUSTED_SHELL_OPERATOR",
                "COMMAND_BLOCKED",
                "BUILTIN_DISALLOWED",
                "EMPTY_COMMAND",
            }
    finally:
        for tid in started_ids:
            mgr.stop(tid)


# ---------------------------------------------------------------------------
# 3. SkillRegistry & PluginManager
# ---------------------------------------------------------------------------

def test_skill_registry_and_plugin_manager_discovery_and_toggle(tmp_path: Path):
    builtin_dir = tmp_path / "builtin_skills"
    ws_skills_dir = tmp_path / "workspace_skills"
    plugins_dir = tmp_path / "plugins"
    state_file = plugins_dir / "state.json"

    (builtin_dir / "csv-profiler").mkdir(parents=True)
    (builtin_dir / "csv-profiler" / "SKILL.md").write_text(
        "---\nname: csv-profiler\ndescription: Profile tabular CSV columns.\n---\n# Instructions\nRun summary stats.\n",
        encoding="utf-8",
    )

    (ws_skills_dir / "domain-eda").mkdir(parents=True)
    (ws_skills_dir / "domain-eda" / "SKILL.md").write_text(
        "---\nname: domain-eda\ndescription: Workspace EDA playbook.\n---\nCheck nulls and outliers.\n",
        encoding="utf-8",
    )

    plugin_dir = plugins_dir / "cohort_pack"
    (plugin_dir / "skills" / "cohort-retention").mkdir(parents=True)
    (plugin_dir / "skills" / "cohort-retention" / "SKILL.md").write_text(
        "---\nname: cohort-retention\ndescription: Analyze user cohort retention.\n---\nGroup users by signup month.\n",
        encoding="utf-8",
    )
    (plugin_dir / "plugin.json").write_text(
        json.dumps(
            {
                "id": "cohort_pack",
                "name": "Cohort Retention Pack",
                "version": "1.2.0",
                "description": "Adds cohort retention skills",
                "enabled": True,
            }
        ),
        encoding="utf-8",
    )

    # Path-escaping plugin skills_dir must fail closed
    escape_plugin = plugins_dir / "escape_pack"
    escape_plugin.mkdir(parents=True)
    (escape_plugin / "plugin.json").write_text(
        json.dumps(
            {
                "id": "escape_pack",
                "name": "Escape Attempt",
                "skills_dir": "../../outside_skills",
            }
        ),
        encoding="utf-8",
    )

    pm = PluginManager(plugins_dir=plugins_dir, state_file=state_file)
    registry = SkillRegistry(builtin_dir=builtin_dir, workspace_dirs=[ws_skills_dir], plugin_manager=pm)

    plugins = {p["id"]: p for p in pm.list_plugins()}
    assert plugins["cohort_pack"]["enabled"] is True
    assert plugins["escape_pack"]["skills_dir"] is None

    initial_names = {s["name"] for s in registry.list_skills()}
    assert {"csv-profiler", "domain-eda", "cohort-retention"}.issubset(initial_names)

    loaded = registry.load_skill("cohort-retention")
    assert loaded is not None
    assert loaded["source"] == "plugin"
    assert "Group users by signup month." in loaded["instructions"]
    assert registry.load_skill("nonexistent-skill") is None

    # Disable plugin -> plugin skill vanishes and state persists
    toggle_off = pm.toggle_plugin("cohort_pack", False)
    assert toggle_off["ok"] is True
    assert toggle_off["enabled"] is False
    assert state_file.is_file()
    assert "cohort-retention" not in {s["name"] for s in registry.list_skills()}

    # Re-enable plugin -> plugin skill returns
    toggle_on = pm.toggle_plugin("cohort_pack", True)
    assert toggle_on["ok"] is True
    assert toggle_on["enabled"] is True
    assert "cohort-retention" in {s["name"] for s in registry.list_skills()}

    # Adversarial invalid/missing plugin IDs
    bad_id = pm.toggle_plugin("../evil", False)
    assert bad_id["ok"] is False
    assert bad_id["error_code"] == "INVALID_PLUGIN_ID"
    missing_id = pm.toggle_plugin("does_not_exist", False)
    assert missing_id["ok"] is False
    assert missing_id["error_code"] == "PLUGIN_NOT_FOUND"


# ---------------------------------------------------------------------------
# 4. MCPBridgeManager (Real stdio Python MCP server + Air-gap fail-closed)
# ---------------------------------------------------------------------------

def test_mcp_bridge_real_stdio_server_and_airgap_block(tmp_path: Path):
    proj_dir = tmp_path / "mcp_project"
    proj_dir.mkdir()
    server_script = proj_dir / "mcp_echo_server.py"
    _write_real_mcp_server_script(server_script)

    plugins_dir = tmp_path / "empty_plugins"
    plugins_dir.mkdir()
    pm = PluginManager(plugins_dir=plugins_dir, state_file=plugins_dir / "state.json")

    mcp_cfg = proj_dir / "mcp_servers.json"
    mcp_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "local_stdio": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": [str(server_script)],
                        "cwd": str(proj_dir),
                    },
                    "remote_http": {
                        "transport": "http",
                        "url": "https://mcp.remote.invalid/rpc",
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    bridge = MCPBridgeManager(
        config_path=mcp_cfg,
        plugin_manager=pm,
        project_root=proj_dir,
    )
    try:
        servers = {s["name"]: s for s in bridge.list_servers()}
        assert servers["local_stdio"]["transport"] == "stdio"
        assert servers["local_stdio"]["allowed"] is False
        assert servers["local_stdio"]["blocked_reason"] == "MCP_ISOLATION_APPROVAL_REQUIRED"
        assert len(servers["local_stdio"]["manifest_hash"]) == 64
        assert servers["remote_http"]["transport"] == "remote"
        assert servers["remote_http"]["allowed"] is False
        assert servers["remote_http"]["blocked_reason"] == "AIRGAP_BLOCKED"

        # AppContainer is unavailable in this build, so local stdio must not
        # launch without a separately hash-bound reduced-isolation grant.
        with pytest.raises(MCPBridgeError) as local_exc:
            bridge.list_tools("local_stdio")
        assert local_exc.value.code == "MCP_ISOLATION_UNAVAILABLE"

        # Remote HTTP server must fail closed with AIRGAP_BLOCKED
        with pytest.raises(MCPBridgeError) as list_exc:
            bridge.list_tools("remote_http")
        assert list_exc.value.code == "AIRGAP_BLOCKED"

        with pytest.raises(MCPBridgeError) as call_exc:
            bridge.call_tool("remote_http", "echo", {"message": "blocked"})
        assert call_exc.value.code == "AIRGAP_BLOCKED"

        # Aggregated discovery skips both unapproved local and air-gapped remote servers.
        all_tools = bridge.list_tools()
        assert all_tools == []
    finally:
        bridge.close_all()


# ---------------------------------------------------------------------------
# 5. Model Capability Scaling
# ---------------------------------------------------------------------------

def test_resolve_model_execution_profile_scaling(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("COPILOT_MAX_TURNS", raising=False)
    monkeypatch.delenv("COPILOT_MAX_ACTIVE_TOOLS", raising=False)

    p3 = resolve_model_execution_profile("qwen2.5:3b-instruct")
    p7 = resolve_model_execution_profile("qwen2.5:7b-instruct")
    p32 = resolve_model_execution_profile("qwen2.5:32b-coder")

    assert p3["tier"] == "compact"
    assert p3["parameter_billions"] == 3.0
    assert p3["speed_tier"] == "fast"
    assert p3["thinking_mode"] is False

    assert p7["tier"] == "standard"
    assert p7["parameter_billions"] == 7.0
    assert p7["speed_tier"] == "standard"
    assert p7["long_context"] is True

    assert p32["tier"] == "deep"
    assert p32["parameter_billions"] == 32.0
    assert p32["speed_tier"] == "reasoning"
    assert p32["thinking_mode"] is True
    assert p32["long_context"] is True

    for metric in ("max_turns", "max_active_tools", "max_parallel_workers", "history_keep_turns", "max_tokens"):
        assert p3[metric] < p7[metric] < p32[metric]


# ---------------------------------------------------------------------------
# 6. SubagentRunner Concurrent Parallel Execution & Isolation
# ---------------------------------------------------------------------------

def test_subagent_runner_parallel_workers_and_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = tmp_path / "subagent_ws"
    dir_a = ws / "module_a"
    dir_b = ws / "module_b"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    (dir_a / "notes_a.txt").write_text("alpha-secret-note", encoding="utf-8")
    (dir_b / "notes_b.txt").write_text("beta-secret-note", encoding="utf-8")
    workspace_registry.authorize_workspace(str(ws))

    df = pd.DataFrame({"region": ["north", "north", "south"], "sales": [100, 200, 50]})
    barrier = threading.Barrier(2, timeout=5.0)
    seen_threads: set[int] = set()
    state_lock = threading.Lock()
    worker_turns: Dict[str, int] = {}

    def fake_stream(request):
        prompt_text = "\n".join(str(m.get("content", "")) for m in (request.messages or []))
        if "Worker ID: alpha" in prompt_text:
            wid = "alpha"
            sql = "SELECT SUM(sales) AS total FROM active_dataset WHERE region = 'north'"
            answer = "North sales total is 300."
        elif "Worker ID: beta" in prompt_text:
            wid = "beta"
            sql = "SELECT COUNT(*) AS cnt FROM active_dataset WHERE region = 'south'"
            answer = "South row count is 1."
        else:
            wid = "unknown"
            sql = "SELECT COUNT(*) AS cnt FROM active_dataset"
            answer = "Unknown worker completed."

        with state_lock:
            seen_threads.add(threading.get_ident())
            turn_num = worker_turns.get(wid, 0) + 1
            worker_turns[wid] = turn_num

        if turn_num == 1:
            # Proves both workers execute simultaneously across two threads
            barrier.wait()
            yield {
                "type": "message",
                "content": "",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{wid}",
                            "type": "function",
                            "function": {
                                "name": "query_sql",
                                "arguments": {"query": sql},
                            },
                        }
                    ],
                },
                "metrics": {"model_used": "qwen2.5:7b-instruct"},
            }
        else:
            yield {"type": "token", "text": answer}
            yield {
                "type": "message",
                "content": answer,
                "message": {"role": "assistant", "content": answer},
                "metrics": {"model_used": "qwen2.5:7b-instruct"},
            }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream)

    runner = SubagentRunner()
    events: List[Dict[str, Any]] = []
    result = runner.run_parallel(
        tasks=[
            {
                "worker_id": "alpha",
                "role": "north_analyst",
                "objective": "Compute north total sales",
                "scoped_paths": [str(dir_a)],
                "allow_mutations": False,
            },
            {
                "worker_id": "beta",
                "role": "south_analyst",
                "objective": "Count south records",
                "scoped_paths": [str(dir_b)],
                "allow_mutations": False,
            },
        ],
        parent_mode="act",
        df=df,
        dataset_id="sales_ds",
        dataset_name="sales.csv",
        workspace_path=str(ws),
        model="qwen2.5:7b-instruct",
        on_worker_event=events.append,
    )

    assert result["ok"] is True
    assert result["status"] == "SUCCEEDED"
    assert len(seen_threads) == 2
    assert len(result["workers"]) == 2

    by_id = {w["worker_id"]: w for w in result["workers"]}
    assert by_id["alpha"]["ok"] is True
    assert by_id["alpha"]["mode"] == "plan"  # allow_mutations=False forces read-only plan mode
    assert by_id["alpha"]["answer"] == "North sales total is 300."
    assert by_id["alpha"]["tool_calls_count"] == 1
    assert by_id["alpha"]["tool_calls"][0]["observation"]["sample_rows"][0]["total"] == 300

    assert by_id["beta"]["ok"] is True
    assert by_id["beta"]["mode"] == "plan"
    assert by_id["beta"]["answer"] == "South row count is 1."
    assert by_id["beta"]["tool_calls_count"] == 1
    assert by_id["beta"]["tool_calls"][0]["observation"]["sample_rows"][0]["cnt"] == 1
    assert df["sales"].tolist() == [100, 200, 50]

    # Verify overlapping mutating scopes fail closed
    overlap_res = runner.run_parallel(
        tasks=[
            {"worker_id": "w1", "role": "editor1", "objective": "Edit A", "scoped_paths": [str(dir_a)], "allow_mutations": True},
            {"worker_id": "w2", "role": "editor2", "objective": "Edit A too", "scoped_paths": [str(dir_a)], "allow_mutations": True},
        ],
        parent_mode="act",
        workspace_path=str(ws),
        model="qwen2.5:7b-instruct",
    )
    assert overlap_res["ok"] is False
    assert overlap_res["error_code"] == "OVERLAPPING_MUTATION_SCOPE"

    # Verify workspace escape in scoped_paths fails closed
    escape_res = runner.run_parallel(
        tasks=[
            {"worker_id": "esc", "role": "escaper", "objective": "Escape", "scoped_paths": [str(tmp_path / "outside")]},
        ],
        parent_mode="plan",
        workspace_path=str(ws),
        model="qwen2.5:7b-instruct",
    )
    assert escape_res["ok"] is False
    assert escape_res["error_code"] == "WORKSPACE_ESCAPE"


# ---------------------------------------------------------------------------
# 7. FastAPI /api/copilot/* Endpoints + Auth via TestClient
# ---------------------------------------------------------------------------

def test_copilot_extensions_api_endpoints_and_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    token = "ext-api-secret-token"
    monkeypatch.setenv("DATAPILOT_API_TOKEN", token)
    headers = {"Authorization": f"Bearer {token}"}

    builtin_skills = tmp_path / "api_builtin_skills"
    agent_skills = tmp_path / "api_agent_skills"
    plugins_dir = tmp_path / "api_plugins"
    ws_dir = tmp_path / "api_workspace"
    for d in (builtin_skills / "sql-guide", agent_skills, plugins_dir / "demo_plugin" / "skills" / "plugin-helper", ws_dir):
        d.mkdir(parents=True, exist_ok=True)

    (builtin_skills / "sql-guide" / "SKILL.md").write_text(
        "---\nname: sql-guide\ndescription: DuckDB SQL reference.\n---\nUse double quotes for spaced identifiers.\n",
        encoding="utf-8",
    )
    (plugins_dir / "demo_plugin" / "skills" / "plugin-helper" / "SKILL.md").write_text(
        "---\nname: plugin-helper\ndescription: Plugin provided skill.\n---\nInspect plugin diagnostics.\n",
        encoding="utf-8",
    )
    (plugins_dir / "demo_plugin" / "plugin.json").write_text(
        json.dumps({"id": "demo_plugin", "name": "Demo Plugin", "version": "1.0.0", "enabled": True}),
        encoding="utf-8",
    )

    mcp_script = ws_dir / "api_mcp_server.py"
    _write_real_mcp_server_script(mcp_script)
    mcp_cfg = tmp_path / "api_mcp_servers.json"
    mcp_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "api_local_mcp": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": [str(mcp_script)],
                        "cwd": str(ws_dir),
                    },
                    "api_remote_mcp": {
                        "transport": "https",
                        "url": "https://blocked.example.com/mcp",
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    sleep_script = ws_dir / "api_bg_sleep.py"
    sleep_script.write_text(
        "import time\nprint('api-bg-started', flush=True)\n"
        "for _ in range(200):\n    time.sleep(0.1)\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("DATAPILOT_SKILLS_DIR", str(builtin_skills))
    monkeypatch.setenv("DATAPILOT_AGENT_SKILLS_DIR", str(agent_skills))
    monkeypatch.setenv("DATAPILOT_PLUGINS_DIR", str(plugins_dir))
    monkeypatch.setenv("DATAPILOT_MCP_CONFIG", str(mcp_cfg))
    workspace_registry.authorize_workspace(str(ws_dir))

    started_task_id: str | None = None
    try:
        with TestClient(app) as client:
            # Auth check: missing token fails closed with 401
            unauth = client.get("/api/copilot/skills")
            assert unauth.status_code == 401

            # GET /api/copilot/skills
            skills_res = client.get("/api/copilot/skills", headers=headers)
            assert skills_res.status_code == 200
            skills_data = skills_res.json()
            skill_names = {s["name"] for s in skills_data["skills"]}
            assert {"sql-guide", "plugin-helper"}.issubset(skill_names)

            # GET /api/copilot/skills/{name}
            skill_detail = client.get("/api/copilot/skills/sql-guide", headers=headers)
            assert skill_detail.status_code == 200
            assert "Use double quotes for spaced identifiers." in skill_detail.json()["instructions"]

            missing_skill = client.get("/api/copilot/skills/unknown-skill", headers=headers)
            assert missing_skill.status_code == 404

            # GET /api/copilot/plugins
            plugins_res = client.get("/api/copilot/plugins", headers=headers)
            assert plugins_res.status_code == 200
            plugins_list = plugins_res.json()["plugins"]
            assert any(p["id"] == "demo_plugin" and p["enabled"] is True for p in plugins_list)

            # POST /api/copilot/plugins/{plugin_id}/toggle
            toggle_off = client.post(
                "/api/copilot/plugins/demo_plugin/toggle",
                json={"enabled": False},
                headers=headers,
            )
            assert toggle_off.status_code == 200
            assert toggle_off.json()["enabled"] is False

            skills_after_off = client.get("/api/copilot/skills", headers=headers).json()["skills"]
            assert "plugin-helper" not in {s["name"] for s in skills_after_off}

            toggle_on = client.post(
                "/api/copilot/plugins/demo_plugin/toggle",
                json={"enabled": True},
                headers=headers,
            )
            assert toggle_on.status_code == 200
            assert toggle_on.json()["enabled"] is True

            missing_toggle = client.post(
                "/api/copilot/plugins/no_such_plugin/toggle",
                json={"enabled": False},
                headers=headers,
            )
            assert missing_toggle.status_code == 404

            # GET /api/copilot/mcp/servers & /api/copilot/mcp/tools
            mcp_servers_res = client.get("/api/copilot/mcp/servers", headers=headers)
            assert mcp_servers_res.status_code == 200
            srv_map = {s["name"]: s for s in mcp_servers_res.json()["servers"]}
            assert srv_map["api_local_mcp"]["allowed"] is False
            assert srv_map["api_local_mcp"]["blocked_reason"] == "MCP_ISOLATION_APPROVAL_REQUIRED"
            assert srv_map["api_remote_mcp"]["blocked_reason"] == "AIRGAP_BLOCKED"

            mcp_tools_res = client.get("/api/copilot/mcp/tools", headers=headers)
            assert mcp_tools_res.status_code == 200
            tools_list = mcp_tools_res.json()["tools"]
            assert tools_list == []

            remote_tools_res = client.get("/api/copilot/mcp/tools?server=api_remote_mcp", headers=headers)
            assert remote_tools_res.status_code == 403

            unknown_srv_res = client.get("/api/copilot/mcp/tools?server=missing_srv", headers=headers)
            assert unknown_srv_res.status_code == 404

            # GET /api/copilot/tasks & POST /api/copilot/tasks/{task_id}/stop
            if not sandbox_runner.appcontainer_available():
                denied_bg = background_task_manager.start(
                    f'"{sys.executable}" "{sleep_script}"',
                    workspace_path=str(ws_dir),
                    label="api-bg-task-unapproved",
                )
                assert denied_bg["ok"] is False
                assert denied_bg["error_code"] == "REDUCED_ISOLATION_APPROVAL_REQUIRED"

            start_bg = background_task_manager.start(
                f'"{sys.executable}" "{sleep_script}"',
                workspace_path=str(ws_dir),
                label="api-bg-task",
                reduced_isolation_approved=True,
            )
            assert start_bg["ok"] is True
            started_task_id = start_bg["task_id"]

            tasks_res = client.get("/api/copilot/tasks", headers=headers)
            assert tasks_res.status_code == 200
            assert any(t["task_id"] == started_task_id for t in tasks_res.json()["tasks"])

            stop_res = client.post(f"/api/copilot/tasks/{started_task_id}/stop", headers=headers)
            assert stop_res.status_code == 200
            assert stop_res.json()["ok"] is True
            assert stop_res.json()["status"] == "stopped"

            stop_missing = client.post("/api/copilot/tasks/nonexistent_bg_id/stop", headers=headers)
            assert stop_missing.status_code == 404
    finally:
        mcp_bridge.close_all()
        if started_task_id:
            background_task_manager.stop(started_task_id)
            with background_task_manager._lock:
                background_task_manager._tasks.pop(started_task_id, None)
