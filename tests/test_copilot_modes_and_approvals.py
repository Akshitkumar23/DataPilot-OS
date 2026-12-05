from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

import backend.agent.copilot_agent as copilot_agent_module
from backend.agent.copilot_agent import CopilotReActAgent
from backend.agent.copilot_tools import CopilotToolContext
from backend.agent.execution_context import ApprovalOutcome, classify_tool_approval
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.core.run_events import run_execution_manager
from backend.intelligence.ollama_service import ollama_service
from backend.main import app


def _parse_sse(raw: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for block in raw.strip().split("\n\n"):
        line = next((ln for ln in block.splitlines() if ln.startswith("data: ")), None)
        if line:
            events.append(json.loads(line[6:]))
    return events


@pytest.fixture(autouse=True)
def _isolated_workspace_and_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path / "data"))
    old_roots = workspace_registry.get_authorized_workspaces()
    old_active = workspace_registry.get_active_workspace()
    old_policy = workspace_registry.get_policy()
    old_expanded = workspace_registry.get_expanded_filesystem_scope()
    old_network = workspace_registry.get_network_enabled()
    workspace_registry.clear()
    yield
    workspace_registry.clear()
    for root in old_roots:
        if Path(root).is_dir():
            workspace_registry.authorize_workspace(root)
    if old_active and Path(old_active).is_dir():
        workspace_registry.set_active_workspace(old_active)
    workspace_registry.set_policy(old_policy)
    workspace_registry.set_expanded_filesystem_scope(old_expanded)
    workspace_registry.set_network_enabled(old_network)


def _tool_then_final_stream(tool_calls: List[Dict[str, Any]], final_text: str = "Done."):
    def _stream(request):
        if any(msg.get("role") == "tool" for msg in (request.messages or [])):
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": final_text},
                "content": final_text,
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:7b-instruct"},
            }
            return
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": "", "tool_calls": tool_calls},
            "content": "",
            "tool_calls": tool_calls,
            "metrics": {"model_used": "qwen2.5:7b-instruct"},
        }

    return _stream


# ---------------------------------------------------------------------------
# 1. review vs auto_edit vs autonomous for execute_command & run_verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", [AgentPolicy.REVIEW, AgentPolicy.AUTO_EDIT])
@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("execute_command", {"command": "python --version"}),
        ("execute_command", {"command": "shutdown /s"}),
        ("run_verification", {"checks": [{"type": "command_exit_zero", "command": "pytest"}]}),
        ("run_verification", {"checks": [{"type": "command_exit_zero", "command": "format D:"}]}),
    ],
)
def test_review_and_auto_edit_require_approval_for_all_commands(
    policy: AgentPolicy,
    tool_name: str,
    arguments: Dict[str, Any],
):
    decision = classify_tool_approval(policy, tool_name, arguments, side_effect_level="mutating")
    assert decision.outcome is ApprovalOutcome.REQUIRE_APPROVAL
    assert decision.requires_approval is True


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("execute_command", {"command": "python --version"}),
        ("execute_command", {"command": "git status"}),
        ("execute_command", {"command": "python", "args": ["-c", "print('hello')"]}),
        ("run_verification", {"checks": [{"type": "command_exit_zero", "command": "pytest"}]}),
        ("run_verification", {"checks": [{"type": "file_exists", "path": "output.txt"}]}),
    ],
)
def test_autonomous_allows_non_system_level_commands(tool_name: str, arguments: Dict[str, Any]):
    decision = classify_tool_approval(
        AgentPolicy.AUTONOMOUS,
        tool_name,
        arguments,
        side_effect_level="mutating",
        expanded_scope=True,
    )
    assert decision.outcome is ApprovalOutcome.ALLOW
    assert decision.requires_approval is False


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("execute_command", {"command": "shutdown /s"}),
        ("execute_command", {"command": "format D:"}),
        ("execute_command", {"command": "taskkill /IM python.exe"}),
        ("execute_command", {"command": "echo hi && shutdown /s /t 0"}),
        ("execute_command", {"command": "python -c \"import os; os.system('shutdown /s')\""}),
        ("execute_command", {"command": "python", "args": ["-c", "import shutil; shutil.rmtree('C:/Users')"]}),
        ("execute_command", {"command": "python --version", "allow_reduced_isolation": True}),
        ("run_verification", {"checks": [{"type": "command_exit_zero", "command": "shutdown /s"}]}),
        ("run_verification", {"checks": [{"type": "command_exit_zero", "command": "pytest"}, {"type": "command_exit_zero", "command": "format D:"}]}),
        ("run_verification", {"checks": [{"type": "command_exit_zero", "command": "pytest", "allow_reduced_isolation": True}]}),
        ("restart_backend", {"reason": "reload"}),
        ("fetch_web_page", {"url": "https://example.invalid"}),
        ("delete_file", {"path": "important.csv"}),
    ],
)
def test_autonomous_still_requires_approval_for_system_level_and_high_risk_actions(
    tool_name: str,
    arguments: Dict[str, Any],
):
    decision = classify_tool_approval(
        AgentPolicy.AUTONOMOUS,
        tool_name,
        arguments,
        side_effect_level="mutating",
        expanded_scope=True,
    )
    assert decision.outcome is ApprovalOutcome.REQUIRE_APPROVAL
    assert decision.requires_approval is True


def test_copilot_execute_command_e2e_across_access_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_active_workspace(str(ws))

    safe_cmd = "echo NON_DESTRUCTIVE_OK"
    sys_cmd = "python -c \"import os; os.system('shutdown /s /t 0')\""

    # review and auto_edit pause with approval_required for non-destructive execute_command
    for policy in (AgentPolicy.REVIEW, AgentPolicy.AUTO_EDIT):
        workspace_registry.set_policy(policy)
        monkeypatch.setattr(
            ollama_service,
            "chat_with_tools_stream",
            _tool_then_final_stream(
                [{"id": f"cmd_{policy.value}", "type": "function", "function": {"name": "execute_command", "arguments": {"command": safe_cmd}}}]
            ),
        )
        events = list(CopilotReActAgent(max_turns=2).run_stream(
            query="run echo check",
            ctx=CopilotToolContext(mode="act", workspace_root=str(ws), task_id=f"e2e-{policy.value}"),
        ))
        assert any(ev.get("type") == "approval_required" for ev in events)
        assert not any(ev.get("type") == "tool_result" for ev in events)
        final_ev = next(ev for ev in events if ev.get("type") == "final")
        assert final_ev["status"] == "AWAITING_APPROVAL"

    # autonomous executes non-destructive command without pausing for approval
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream(
            [{"id": "cmd_auto_safe", "type": "function", "function": {"name": "execute_command", "arguments": {"command": safe_cmd}}}],
            final_text="Executed command.",
        ),
    )
    auto_events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="run echo check",
        ctx=CopilotToolContext(mode="act", workspace_root=str(ws), task_id="e2e-autonomous-safe"),
    ))
    assert not any(ev.get("type") == "approval_required" for ev in auto_events)
    tool_res = next(ev for ev in auto_events if ev.get("type") == "tool_result")
    assert tool_res["ok"] is True
    assert "NON_DESTRUCTIVE_OK" in str(tool_res["observation"].get("stdout") or "")
    final_auto = next(ev for ev in auto_events if ev.get("type") == "final")
    assert final_auto["status"] == "SUCCEEDED"

    # autonomous still requires approval for system-level commands
    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream(
            [{"id": "cmd_auto_sys", "type": "function", "function": {"name": "execute_command", "arguments": {"command": sys_cmd}}}]
        ),
    )
    sys_events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="shut down machine",
        ctx=CopilotToolContext(mode="act", workspace_root=str(ws), task_id="e2e-autonomous-sys"),
    ))
    assert any(ev.get("type") == "approval_required" for ev in sys_events)
    assert not any(ev.get("type") == "tool_result" for ev in sys_events)
    final_sys = next(ev for ev in sys_events if ev.get("type") == "final")
    assert final_sys["status"] == "AWAITING_APPROVAL"


# ---------------------------------------------------------------------------
# 2. /api/chat/stream approved_tool_calls without approval_id + awaiting_approval task_status
# ---------------------------------------------------------------------------


def test_chat_stream_awaiting_approval_emits_task_status_and_resumes_without_approval_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    ws = tmp_path / "stream_ws"
    ws.mkdir()
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "copilot-modes-token")
    headers = {"Authorization": "Bearer copilot-modes-token"}

    emitted_calls: List[Dict[str, Any]] = []
    orig_emit = run_execution_manager.emit_event

    def _spy_emit(run_id, event_type, *, status, step_id=None, tool_id=None, artifact_id=None, payload=None, task_status=None):
        emitted_calls.append({
            "run_id": run_id,
            "event_type": event_type,
            "status": status,
            "task_status": task_status,
        })
        return orig_emit(
            run_id,
            event_type,
            status=status,
            step_id=step_id,
            tool_id=tool_id,
            artifact_id=artifact_id,
            payload=payload,
            task_status=task_status,
        )

    monkeypatch.setattr(run_execution_manager, "emit_event", _spy_emit)

    with TestClient(app) as client:
        workspace_registry.clear()
        workspace_registry.authorize_workspace(str(ws))
        workspace_registry.set_active_workspace(str(ws))
        workspace_registry.set_policy(AgentPolicy.REVIEW)

        monkeypatch.setattr(
            ollama_service,
            "chat_with_tools_stream",
            _tool_then_final_stream(
                [{
                    "id": "call_create_1",
                    "type": "function",
                    "function": {
                        "name": "create_file",
                        "arguments": {"path": "resumed.txt", "content": "approved-without-id"},
                    },
                }]
            ),
        )

        # Turn 1: Plan/Review pauses with AWAITING_APPROVAL
        plan_resp = client.post(
            "/api/chat/stream",
            json={
                "query": "create resumed.txt",
                "mode": "plan",
                "request_id": "run-no-apr-id-1",
                "context": {"workspace_path": str(ws)},
            },
            headers=headers,
        )
        assert plan_resp.status_code == 200
        plan_events = _parse_sse(plan_resp.text)
        apr_ev = next(e for e in plan_events if (e.get("event_type") or e.get("type")) == "approval_required")
        proposed_calls = apr_ev["payload"]["proposed_tool_calls"]
        assert len(proposed_calls) == 1
        assert not (ws / "resumed.txt").exists()

        # Verify run_completed emitted task_status="awaiting_approval" (never "succeeded")
        run_completed_ev = next(e for e in plan_events if (e.get("event_type") or e.get("type")) == "run_completed")
        assert run_completed_ev["status"] == "awaiting_approval"
        recorded_done = [c for c in emitted_calls if c["run_id"] == "run-no-apr-id-1" and c["event_type"] == "run_completed"]
        assert recorded_done and recorded_done[-1]["task_status"] == "awaiting_approval"

        # Turn 2: Resume via approved_tool_calls WITHOUT approval_id (matching request_id)
        monkeypatch.setattr(
            ollama_service,
            "chat_with_tools_stream",
            lambda _req: iter([{
                "type": "message",
                "message": {"role": "assistant", "content": "Created resumed.txt."},
                "content": "Created resumed.txt.",
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:7b-instruct"},
            }]),
        )
        resume_resp = client.post(
            "/api/chat/stream",
            json={
                "query": "create resumed.txt",
                "mode": "plan",
                "request_id": "run-no-apr-id-1",
                "approved_tool_calls": proposed_calls,
                "context": {"workspace_path": str(ws)},
            },
            headers=headers,
        )
        assert resume_resp.status_code == 200
        resume_events = _parse_sse(resume_resp.text)
        assert any(
            (e.get("event_type") or e.get("type")) == "tool_call_completed" and e.get("tool_id") == "create_file"
            for e in resume_events
        )
        assert (ws / "resumed.txt").read_text(encoding="utf-8") == "approved-without-id"

        # Turn 3 (adversarial replay): re-using the same approved_tool_calls without approval_id must fail closed
        (ws / "resumed.txt").unlink()
        replay_resp = client.post(
            "/api/chat/stream",
            json={
                "query": "create resumed.txt",
                "mode": "act",
                "request_id": "run-no-apr-id-1",
                "approved_tool_calls": proposed_calls,
                "context": {"workspace_path": str(ws)},
            },
            headers=headers,
        )
        assert replay_resp.status_code == 200
        replay_events = _parse_sse(replay_resp.text)
        assert not (ws / "resumed.txt").exists()
        assert any(
            (e.get("event_type") or e.get("type")) == "step_failed"
            and e.get("payload", {}).get("error_code") == "APPROVAL_BINDING_MISMATCH"
            for e in replay_events
        )


def test_chat_stream_approved_tool_calls_with_plan_id_and_rejects_forged_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    ws = tmp_path / "plan_ws"
    ws.mkdir()
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "copilot-modes-token-2")
    headers = {"Authorization": "Bearer copilot-modes-token-2"}

    with TestClient(app) as client:
        workspace_registry.clear()
        workspace_registry.authorize_workspace(str(ws))
        workspace_registry.set_active_workspace(str(ws))
        workspace_registry.set_policy(AgentPolicy.REVIEW)

        # Turn 1 without client request_id: server assigns run_id
        monkeypatch.setattr(
            ollama_service,
            "chat_with_tools_stream",
            _tool_then_final_stream(
                [{
                    "id": "call_plan_2",
                    "type": "function",
                    "function": {
                        "name": "create_file",
                        "arguments": {"path": "via_plan_id.txt", "content": "plan-id-ok"},
                    },
                }]
            ),
        )
        plan_resp = client.post(
            "/api/chat/stream",
            json={
                "query": "create via_plan_id.txt",
                "mode": "act",
                "context": {"workspace_path": str(ws)},
            },
            headers=headers,
        )
        assert plan_resp.status_code == 200
        plan_events = _parse_sse(plan_resp.text)
        apr_ev = next(e for e in plan_events if (e.get("event_type") or e.get("type")) == "approval_required")
        server_run_id = apr_ev["run_id"]
        proposed_calls = apr_ev["payload"]["proposed_tool_calls"]

        # Turn 2 passes plan_id=server_run_id without request_id and without approval_id
        monkeypatch.setattr(
            ollama_service,
            "chat_with_tools_stream",
            lambda _req: iter([{
                "type": "message",
                "message": {"role": "assistant", "content": "Done."},
                "content": "Done.",
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:7b-instruct"},
            }]),
        )
        resume_resp = client.post(
            "/api/chat/stream",
            json={
                "query": "create via_plan_id.txt",
                "mode": "act",
                "plan_id": server_run_id,
                "approved_tool_calls": proposed_calls,
                "context": {"workspace_path": str(ws)},
            },
            headers=headers,
        )
        assert resume_resp.status_code == 200
        assert (ws / "via_plan_id.txt").read_text(encoding="utf-8") == "plan-id-ok"

        # Adversarial forgery: sending arbitrary approved_tool_calls without approval_id or server proposal must fail closed
        forged_resp = client.post(
            "/api/chat/stream",
            json={
                "query": "forged write",
                "mode": "act",
                "approved_tool_calls": [{
                    "id": "forged_call",
                    "name": "create_file",
                    "arguments": {"path": "pwned.txt", "content": "evil"},
                }],
                "context": {"workspace_path": str(ws)},
            },
            headers=headers,
        )
        assert forged_resp.status_code == 200
        forged_events = _parse_sse(forged_resp.text)
        assert not (ws / "pwned.txt").exists()
        assert any(
            (e.get("event_type") or e.get("type")) == "step_failed"
            and e.get("payload", {}).get("error_code") == "APPROVAL_BINDING_MISMATCH"
            for e in forged_events
        )


# ---------------------------------------------------------------------------
# 3. Empty fn_name guard in CopilotReActAgent tool loop
# ---------------------------------------------------------------------------


def test_empty_fn_name_is_logged_and_skipped_without_calling_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    ws = tmp_path / "empty_fn_ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("hi", encoding="utf-8")
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_active_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    policy_calls: List[str] = []
    orig_policy_fn = copilot_agent_module._policy_requires_approval

    def _spy_policy(tool_name: str, arguments: Dict[str, Any], *, mutating: bool) -> bool:
        policy_calls.append(tool_name)
        return orig_policy_fn(tool_name, arguments, mutating=mutating)

    monkeypatch.setattr(copilot_agent_module, "_policy_requires_approval", _spy_policy)

    recorded_requests: List[Any] = []
    turns = {"n": 0}

    def _empty_then_valid_stream(request):
        recorded_requests.append(request)
        turns["n"] += 1
        if turns["n"] == 1:
            malformed_calls = [
                {"id": "c_empty", "type": "function", "function": {"name": "", "arguments": {}}},
                {"id": "c_ws", "type": "function", "function": {"name": "   ", "arguments": "{}"}},
                {"id": "c_none", "type": "function", "function": {"name": None, "arguments": {}}},
            ]
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": "", "tool_calls": malformed_calls},
                "content": "",
                "tool_calls": malformed_calls,
                "metrics": {"model_used": "qwen2.5:7b-instruct"},
            }
            return
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": "Recovered cleanly."},
            "content": "Recovered cleanly.",
            "tool_calls": [],
            "metrics": {"model_used": "qwen2.5:7b-instruct"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _empty_then_valid_stream)

    with caplog.at_level(logging.WARNING, logger="backend.agent.copilot_agent"):
        events = list(CopilotReActAgent(max_turns=3).run_stream(
            query="say hello",
            ctx=CopilotToolContext(mode="act", workspace_root=str(ws), task_id="empty-fn-guard"),
        ))

    assert policy_calls == []
    assert not any(ev.get("type") == "approval_required" for ev in events)
    assert not any(ev.get("type") == "tool_call" for ev in events)
    assert any("empty fn_name" in rec.message for rec in caplog.records)
    final_ev = next(ev for ev in events if ev.get("type") == "final")
    assert final_ev["status"] == "SUCCEEDED"
    assert final_ev["response"] == "Recovered cleanly."
    # Turn 2 must not receive dangling empty-name tool_calls in assistant history
    assert len(recorded_requests) == 2
    assert not any(msg.get("role") == "assistant" and msg.get("tool_calls") for msg in recorded_requests[1].messages)


def test_mixed_empty_and_valid_tool_call_skips_empty_and_runs_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    ws = tmp_path / "mixed_fn_ws"
    ws.mkdir()
    (ws / "real.txt").write_text("data", encoding="utf-8")
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_active_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    policy_calls: List[str] = []
    orig_policy_fn = copilot_agent_module._policy_requires_approval

    def _spy_policy(tool_name: str, arguments: Dict[str, Any], *, mutating: bool) -> bool:
        policy_calls.append(tool_name)
        return orig_policy_fn(tool_name, arguments, mutating=mutating)

    monkeypatch.setattr(copilot_agent_module, "_policy_requires_approval", _spy_policy)

    mixed_calls = [
        {"id": "c_empty", "type": "function", "function": {"name": "", "arguments": {}}},
        {"id": "c_list", "type": "function", "function": {"name": "list_directory", "arguments": {"path": "."}}},
    ]
    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream(mixed_calls, final_text="Found real.txt."),
    )

    events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="list workspace files",
        ctx=CopilotToolContext(mode="act", workspace_root=str(ws), task_id="mixed-fn-guard"),
    ))

    assert policy_calls == ["list_directory"]
    tool_calls_emitted = [ev for ev in events if ev.get("type") == "tool_call"]
    assert [ev["tool"] for ev in tool_calls_emitted] == ["list_directory"]
    final_ev = next(ev for ev in events if ev.get("type") == "final")
    assert final_ev["status"] == "SUCCEEDED"
    assert "real.txt" in final_ev["answer"]
