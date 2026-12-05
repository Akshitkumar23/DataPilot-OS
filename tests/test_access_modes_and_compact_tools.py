from __future__ import annotations

from pathlib import Path

import pytest

from backend.agent.copilot_agent import CopilotReActAgent
from backend.agent.copilot_tools import CopilotToolContext, compact_observation_json, select_copilot_tools
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.security import is_path_contained
from backend.agent.subagent_runner import resolve_model_execution_profile
from backend.intelligence.ollama_service import ollama_service


@pytest.fixture(autouse=True)
def _restore_access_policy():
    old_policy = workspace_registry.get_policy()
    old_expanded = workspace_registry.get_full_access()
    old_active = workspace_registry.get_active_workspace()
    yield
    workspace_registry.set_policy(old_policy)
    workspace_registry.set_expanded_filesystem_scope(old_expanded)
    if old_active:
        workspace_registry.set_active_workspace(old_active)


def test_compact_model_budget_is_safe_and_selector_honors_it():
    profile = resolve_model_execution_profile("qwen2.5:3b-instruct")
    assert profile["max_active_tools"] == 8

    selected = select_copilot_tools(
        query="mere desktop pr kon kon si files hai",
        has_dataset=False,
        has_workspace=True,
        max_tools=profile["max_active_tools"],
    )
    assert len(selected) <= 8
    assert "list_directory" in {spec.name for spec in selected}


def test_compact_directory_observation_keeps_real_names_within_budget():
    entries = [
        {
            "name": f"real-item-{index}.csv",
            "path": f"C:/Users/Test/Desktop/real-item-{index}.csv",
            "is_dir": False,
            "size": index,
            "mtime": 1_700_000_000 + index,
        }
        for index in range(60)
    ]
    encoded = compact_observation_json({
        "ok": True,
        "tool": "list_directory",
        "path": "C:/Users/Test/Desktop",
        "output": entries,
        "metadata": {"total_count": len(entries), "is_truncated": False},
    })

    assert len(encoded) <= 4500
    assert '"real-item-0.csv"' in encoded
    assert '"real-item-59.csv"' in encoded
    assert '"output_compacted_for_context": true' in encoded
    assert '"path": "C:/Users/Test/Desktop/real-item-0.csv"' not in encoded


def test_hinglish_standard_folder_hint_is_applied_to_empty_directory_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    (desktop / "actual.csv").write_text("x\n1\n", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream("list_directory", {"path": ""}),
    )

    events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="mere desktop pr kon kon si files hai",
        model="qwen2.5:3b-instruct",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="desktop-hint"),
    ))
    result = next(event for event in events if event.get("type") == "tool_result")
    assert result["ok"] is True
    assert result["observation"]["path"] == str(desktop.resolve())
    assert any(item["name"] == "actual.csv" for item in result["observation"]["output"])


@pytest.mark.parametrize("path_kind", ["child", "empty", "standard", "invented_absolute", "traversal"])
def test_hinglish_nested_desktop_folder_is_scoped_and_case_resolved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path_kind: str,
):
    nested = tmp_path / "Desktop" / "DropPrint"
    nested.mkdir(parents=True)
    (nested / "actual-print.txt").write_text("real", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    tool_paths = {
        "child": "dropprint",
        "empty": "",
        "standard": "Desktop",
        "invented_absolute": str(tmp_path / "DropPrint"),
        "traversal": "Desktop/../outside",
    }
    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream("list_directory", {"path": tool_paths[path_kind]}),
    )

    events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="mere desktop pr dropprint naam ka folder h wo usme kya h bta",
        model="qwen2.5:3b-instruct",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="nested-desktop"),
    ))
    call = next(event for event in events if event.get("type") == "tool_call")
    result = next(event for event in events if event.get("type") == "tool_result")
    assert Path(call["arguments"]["path"]).parts == ("Desktop", "DropPrint")
    assert result["ok"] is True
    assert result["observation"]["path"] == str(nested.resolve())
    assert [item["name"] for item in result["observation"]["output"]] == ["actual-print.txt"]
    assert ".." not in Path(call["arguments"]["path"]).parts


def test_successful_directory_result_replaces_contradictory_model_prose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    (desktop / "actual.txt").write_text("real", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    def _contradictory_stream(request):
        if any(message.get("role") == "tool" for message in (request.messages or [])):
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": "The folder is empty."},
                "content": "The folder is empty.",
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
            return
        yield from _tool_then_final_stream("list_directory", {"path": "Desktop"})(request)

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _contradictory_stream)
    events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="mere desktop me kya hai",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="grounded-directory"),
    ))
    final = next(event for event in events if event.get("type") == "final")
    assert final["status"] == "SUCCEEDED"
    assert "actual.txt" in final["answer"]
    assert "folder is empty" not in final["answer"].lower()


def test_unrepaired_directory_failure_cannot_finish_as_succeeded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream("list_directory", {"path": "missing-folder"}),
    )

    events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="missing-folder ke andar kya hai",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="failed-directory"),
    ))
    result = next(event for event in events if event.get("type") == "final")
    assert result["status"] == "FAILED"
    assert result["error_code"] == "PATH_NOT_FOUND"


def test_full_access_adds_and_revokes_expanded_roots_without_losing_explicit_workspace(tmp_path: Path):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    desktop = Path.home() / "Desktop"

    workspace_registry.set_expanded_filesystem_scope(True)
    expanded = workspace_registry.get_authorized_workspaces()
    assert any(is_path_contained(str(desktop), root) for root in expanded)

    workspace_registry.set_expanded_filesystem_scope(False)
    reduced = workspace_registry.get_authorized_workspaces()
    assert str(tmp_path.resolve()) in reduced
    if not is_path_contained(str(desktop), str(tmp_path.resolve())):
        assert not any(is_path_contained(str(desktop), root) for root in reduced)


def _tool_then_final_stream(tool_name: str, arguments: dict):
    def _stream(request):
        if any(message.get("role") == "tool" for message in (request.messages or [])):
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": "Verified result."},
                "content": "Verified result.",
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
            return
        yield {
            "type": "message",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_mode_test",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": arguments},
                }],
            },
            "content": "",
            "tool_calls": [{
                "id": "call_mode_test",
                "type": "function",
                "function": {"name": tool_name, "arguments": arguments},
            }],
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    return _stream


def test_review_mode_asks_before_file_edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.REVIEW)
    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream("create_file", {"path": "review.txt", "content": "no"}),
    )

    events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="create review.txt",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="review-mode"),
    ))
    assert any(event.get("type") == "approval_required" for event in events)
    assert not (tmp_path / "review.txt").exists()


def test_auto_edit_mode_edits_files_but_asks_for_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream("create_file", {"path": "auto.txt", "content": "ok"}),
    )
    edit_events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="create auto.txt",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="auto-edit"),
    ))
    assert (tmp_path / "auto.txt").read_text(encoding="utf-8") == "ok"
    assert not any(event.get("type") == "approval_required" for event in edit_events)

    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream("execute_command", {"command": "python --version"}),
    )
    command_events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="run python version",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="auto-command"),
    ))
    assert any(event.get("type") == "approval_required" for event in command_events)


def test_full_access_act_plan_and_delete_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace_registry.set_full_access(True)
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    assert workspace_registry.get_policy() == AgentPolicy.AUTONOMOUS
    assert workspace_registry.get_full_access() is True

    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream("create_file", {"path": "act.txt", "content": "created"}),
    )
    act_events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="create act.txt",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="full-act-create"),
    ))
    assert (tmp_path / "act.txt").read_text(encoding="utf-8") == "created"
    assert not any(event.get("type") == "approval_required" for event in act_events)

    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream("create_file", {"path": "plan.txt", "content": "blocked"}),
    )
    plan_events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="create plan.txt",
        ctx=CopilotToolContext(mode="plan", workspace_root=str(tmp_path), task_id="full-plan-create"),
    ))
    assert any(event.get("type") == "approval_required" for event in plan_events)
    assert not (tmp_path / "plan.txt").exists()

    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream("delete_file", {"path": "act.txt"}),
    )
    delete_events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="delete act.txt",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="full-act-delete"),
    ))
    assert any(event.get("type") == "approval_required" for event in delete_events)
    assert (tmp_path / "act.txt").exists()


def test_approved_call_id_cannot_be_reused_for_changed_destructive_action(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    create_call = {"name": "create_file", "arguments": {"path": "created.txt", "content": "keep"}}
    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_final_stream(create_call["name"], create_call["arguments"]),
    )
    proposal_events = list(CopilotReActAgent(max_turns=1).run_stream(
        query="create created.txt",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="approval-id-reuse"),
    ))
    approval_event = next(event for event in proposal_events if event.get("type") == "approval_required")
    approved_calls = approval_event["proposed_tool_calls"]
    assert len(approved_calls) == 1
    assert approved_calls[0]["name"] == create_call["name"]
    assert approved_calls[0]["arguments"] == create_call["arguments"]
    assert approved_calls[0]["side_effect_level"] == "mutating"
    assert approved_calls[0]["destructive"] is False
    assert approved_calls[0]["policy"] == "review"
    approved_id = approved_calls[0]["id"]
    assert not (tmp_path / "created.txt").exists()

    def _reuse_approved_id(_request):
        tool_call = {
            "id": approved_id,
            "type": "function",
            "function": {"name": "delete_file", "arguments": {"path": "created.txt"}},
        }
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": "", "tool_calls": [tool_call]},
            "content": "",
            "tool_calls": [tool_call],
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _reuse_approved_id)
    events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="create the file only",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="approval-id-reuse"),
        approved_tool_calls=approved_calls,
    ))
    assert (tmp_path / "created.txt").read_text(encoding="utf-8") == "keep"
    assert any(event.get("type") == "approval_required" for event in events)
    assert not any(
        event.get("type") == "tool_result" and event.get("tool") == "delete_file" and event.get("ok")
        for event in events
    )


def test_empty_large_tool_completion_retries_once_with_safe_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    (desktop / "real.txt").write_text("real", encoding="utf-8")
    tool_counts: list[int] = []

    def _stream(request):
        tool_counts.append(len(request.tools or []))
        if len(request.tools or []) > 8:
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": ""},
                "content": "",
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
            return
        if any(message.get("role") == "tool" for message in (request.messages or [])):
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": "real.txt"},
                "content": "real.txt",
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
            return
        yield from _tool_then_final_stream("list_directory", {"path": "."})(request)

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _stream)
    events = list(CopilotReActAgent(max_turns=3, max_active_tools=14).run_stream(
        query="mere desktop pr kon kon si files hai",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="empty-retry"),
    ))
    final = next(event for event in events if event.get("type") == "final")
    assert final["status"] == "SUCCEEDED"
    assert tool_counts[0] > 8
    assert tool_counts[1] <= 8

