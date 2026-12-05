from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from backend.agent.copilot_agent import CopilotReActAgent
from backend.agent.copilot_tools import CopilotToolContext
import backend.agent.execution_context as execution_context
from backend.agent.execution_context import (
    ApprovalOutcome,
    ExternalToolSource,
    classify_tool_approval,
    make_execution_context,
)
from backend.agent.permissions import (
    AgentPolicy,
    BoundApproval,
    CapabilityGrant,
    CapabilityType,
    PermissionDeniedError,
    hash_tool_arguments,
    workspace_registry,
)
from backend.agent.registry import agent_tool_registry
from backend.agent.orchestrator import task_orchestrator
from backend.api.agent import ToolInvokeRequest, invoke_tool
from backend.api.chat import preview_workspace_file
from backend.intelligence.ollama_service import ollama_service


def _outcome(decision) -> str:
    value = getattr(decision, "outcome", decision)
    return str(getattr(value, "value", value)).upper()


def _body(response) -> dict:
    if isinstance(response, JSONResponse):
        return json.loads(response.body.decode("utf-8"))
    if isinstance(response, dict):
        return response
    if hasattr(response, "model_dump"):
        return response.model_dump()
    raise AssertionError(f"Unexpected response type: {type(response)!r}")


def _pending_token(body: dict) -> str:
    details = body.get("approval_required") if isinstance(body.get("approval_required"), dict) else {}
    token = body.get("approval_token") or body.get("approval_id") or details.get("approval_token") or details.get("approval_id")
    assert isinstance(token, str) and len(token) >= 16
    assert "read_file" not in token and "\\" not in token and "/" not in token
    return token


def _preview_call(**kwargs) -> dict:
    try:
        return _body(preview_workspace_file(**kwargs))
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        return {"status_code": exc.status_code, **detail}


@pytest.fixture(autouse=True)
def _isolated_access_state():
    old_roots = workspace_registry.get_authorized_workspaces()
    old_active = workspace_registry.get_active_workspace()
    old_policy = workspace_registry.get_policy()
    old_full = workspace_registry.get_full_access()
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
    workspace_registry.set_expanded_filesystem_scope(old_full)
    workspace_registry.set_network_enabled(old_network)


@pytest.mark.parametrize(
    "tool_name",
    [
        "list_directory",
        "read_file",
        "read_document",
        "search_files",
        "search_file_contents",
        "get_file_metadata",
        "get_system_info",
    ],
)
def test_review_requires_approval_for_every_inspection(tool_name: str):
    decision = classify_tool_approval(
        AgentPolicy.REVIEW,
        tool_name,
        {},
        side_effect_level="read_only",
    )
    assert _outcome(decision) == ApprovalOutcome.REQUIRE_APPROVAL.value.upper()
    assert getattr(decision, "side_effect_level", "read_only") == "read_only"


@pytest.mark.parametrize("policy", [AgentPolicy.AUTO_EDIT, AgentPolicy.AUTONOMOUS])
def test_approve_and_full_auto_run_safe_reads_and_ordinary_edits(policy: AgentPolicy):
    expanded = policy == AgentPolicy.AUTONOMOUS
    for tool_name, arguments, side_effect in [
        ("read_file", {"path": "notes.txt"}, "read_only"),
        ("list_directory", {"path": "."}, "read_only"),
        ("create_file", {"path": "new.txt", "content": "ok", "overwrite": False}, "mutating"),
        ("move_file", {"source_path": "a.txt", "target_path": "b.txt"}, "mutating"),
    ]:
        decision = classify_tool_approval(
            policy,
            tool_name,
            arguments,
            side_effect_level=side_effect,
            expanded_scope=expanded,
        )
        assert _outcome(decision) == ApprovalOutcome.ALLOW.value.upper(), (policy, tool_name, decision)


@pytest.mark.parametrize("policy", [AgentPolicy.AUTO_EDIT, AgentPolicy.AUTONOMOUS])
@pytest.mark.parametrize(
    ("tool_name", "arguments", "side_effect", "destructive"),
    [
        ("create_file", {"path": "exists.txt", "content": "replace", "overwrite": True}, "mutating", False),
        ("execute_command", {"command": "python --version"}, "mutating", False),
        ("execute_command", {"command": "python --version", "allow_reduced_isolation": True}, "mutating", False),
        ("fetch_web_page", {"url": "https://example.invalid"}, "external", False),
        ("delete_file", {"path": "victim.txt"}, "mutating", True),
    ],
)
def test_approve_and_full_still_pause_for_unsafe_actions(
    policy: AgentPolicy,
    tool_name: str,
    arguments: dict,
    side_effect: str,
    destructive: bool,
):
    decision = classify_tool_approval(
        policy,
        tool_name,
        arguments,
        side_effect_level=side_effect,
        destructive=destructive,
        expanded_scope=policy == AgentPolicy.AUTONOMOUS,
    )
    assert _outcome(decision) == ApprovalOutcome.REQUIRE_APPROVAL.value.upper()


def test_internal_trusted_identity_cannot_be_deserialized_or_forged():
    assert "internal_trusted" not in {str(item.value) for item in ExternalToolSource}
    with pytest.raises((TypeError, ValueError, PermissionError)):
        make_execution_context(source="internal_trusted", task_id="forged")
    assert not hasattr(execution_context, "trusted_internal_context")


def test_registry_dispatch_fails_closed_without_execution_context(tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text("must not be disclosed", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    result = agent_tool_registry.dispatch("read_file", {"path": str(secret)}, task_id="missing-context")

    assert result.success is False
    assert result.error_code in {"EXECUTION_CONTEXT_REQUIRED", "APPROVAL_REQUIRED"}
    assert "must not be disclosed" not in str(result.output)


def test_registry_governed_move_fails_closed_without_execution_context(tmp_path: Path):
    source = tmp_path / "source.txt"
    target = tmp_path / "target.txt"
    source.write_text("keep", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    result = agent_tool_registry.dispatch(
        "move_file",
        {"source_path": str(source), "target_path": str(target)},
        task_id="missing-move-context",
    )

    assert result.success is False
    assert result.error_code == "EXECUTION_CONTEXT_REQUIRED"
    assert source.exists() and not target.exists()


def test_direct_invoke_and_file_preview_cannot_forge_trusted_read(tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text("classified-content", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.REVIEW, False)

    direct = _body(invoke_tool(ToolInvokeRequest(
        tool_name="read_file",
        arguments={"path": str(secret), "source": "internal_trusted"},
    )))
    assert direct.get("status") == "AWAITING_APPROVAL" or direct.get("code") == "APPROVAL_REQUIRED"
    assert "classified-content" not in json.dumps(direct)

    preview = _body(preview_workspace_file(path=str(secret), line_start=1, line_end=20))
    assert preview.get("status") == "AWAITING_APPROVAL" or preview.get("code") == "APPROVAL_REQUIRED"
    assert "classified-content" not in json.dumps(preview)


def test_direct_and_preview_pending_approval_is_exact_one_use_and_opaque(tmp_path: Path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("FIRST_APPROVED_CONTENT", encoding="utf-8")
    second.write_text("SECOND_MUST_NOT_LEAK", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.REVIEW, False)

    direct_args = {"path": str(first)}
    direct_pending = _body(invoke_tool(ToolInvokeRequest(
        tool_name="read_file",
        arguments=direct_args,
        request_id="direct-exact-1",
    )))
    assert direct_pending["status"] == "AWAITING_APPROVAL"
    assert direct_pending["proposed_tool_calls"][0]["arguments"] == direct_args
    direct_token = _pending_token(direct_pending)

    direct_exact = _body(invoke_tool(ToolInvokeRequest(
        tool_name="read_file",
        arguments=direct_args,
        approval_token=direct_token,
        request_id="direct-exact-1",
    )))
    assert direct_exact.get("success") is True
    assert "FIRST_APPROVED_CONTENT" in json.dumps(direct_exact)

    direct_replay = _body(invoke_tool(ToolInvokeRequest(
        tool_name="read_file",
        arguments=direct_args,
        approval_token=direct_token,
        request_id="direct-exact-1",
    )))
    assert direct_replay.get("success") is not True
    assert direct_replay.get("code") in {"INVALID_APPROVAL", "APPROVAL_REPLAYED", "APPROVAL_REQUIRED"}

    substitution_pending = _body(invoke_tool(ToolInvokeRequest(
        tool_name="read_file",
        arguments=direct_args,
        request_id="direct-substitution",
    )))
    substitution_token = _pending_token(substitution_pending)
    direct_substitution = _body(invoke_tool(ToolInvokeRequest(
        tool_name="read_file",
        arguments={"path": str(second)},
        approval_token=substitution_token,
        request_id="direct-substitution",
    )))
    assert direct_substitution.get("success") is not True
    assert "SECOND_MUST_NOT_LEAK" not in json.dumps(direct_substitution)
    assert direct_substitution.get("code") in {"APPROVAL_BINDING_MISMATCH", "INVALID_APPROVAL", "APPROVAL_REQUIRED"}

    preview_args = {"path": str(first), "line_start": 1, "line_end": 20}
    preview_pending = _preview_call(**preview_args)
    assert preview_pending["status"] == "AWAITING_APPROVAL"
    assert preview_pending["proposed_tool_calls"][0]["arguments"] == preview_args
    preview_token = _pending_token(preview_pending)

    preview_exact = _preview_call(**preview_args, approval_token=preview_token)
    assert preview_exact.get("ok") is True
    assert "FIRST_APPROVED_CONTENT" in preview_exact.get("content", "")

    preview_replay = _preview_call(**preview_args, approval_token=preview_token)
    assert preview_replay.get("ok") is not True
    assert preview_replay.get("code") in {"INVALID_APPROVAL", "APPROVAL_REPLAYED", "APPROVAL_REQUIRED"}

    preview_sub_pending = _preview_call(**preview_args)
    preview_sub_token = _pending_token(preview_sub_pending)
    preview_substitution = _preview_call(
        path=str(second),
        line_start=1,
        line_end=20,
        approval_token=preview_sub_token,
    )
    assert preview_substitution.get("ok") is not True
    assert "SECOND_MUST_NOT_LEAK" not in json.dumps(preview_substitution)
    assert preview_substitution.get("code") in {"APPROVAL_BINDING_MISMATCH", "INVALID_APPROVAL", "APPROVAL_REQUIRED"}


def test_legacy_orchestrator_dispatch_cannot_bypass_review(tmp_path: Path):
    target = tmp_path / "legacy.txt"
    target.write_text("legacy-secret", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.REVIEW, False)

    result = task_orchestrator._dispatch_tool("read_file", {"path": str(target)}, task_id="legacy-plan")

    assert result.success is False
    assert result.error_code in {"EXECUTION_CONTEXT_REQUIRED", "APPROVAL_REQUIRED"}
    assert "legacy-secret" not in str(result.output)


def _tool_then_empty(tool_name: str, arguments: dict):
    def _stream(request):
        if any(message.get("role") == "tool" for message in (request.messages or [])):
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": "", "tool_calls": []},
                "content": "",
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
            return
        call = {
            "id": "call-read-policy",
            "type": "function",
            "function": {"name": tool_name, "arguments": arguments},
        }
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": "", "tool_calls": [call]},
            "content": "",
            "tool_calls": [call],
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    return _stream


def _approval_proposal_for_move(
    monkeypatch: pytest.MonkeyPatch,
    workspace: Path,
    *,
    source: str,
    target: str,
    task_id: str,
) -> list[dict]:
    monkeypatch.setattr(
        ollama_service,
        "chat_with_tools_stream",
        _tool_then_empty("move_file", {"source_path": source, "target_path": target}),
    )
    events = list(CopilotReActAgent(max_turns=1).run_stream(
        query=f"move {source} to {target}",
        ctx=CopilotToolContext(mode="act", workspace_root=str(workspace), task_id=task_id),
    ))
    approval = next(event for event in events if event.get("type") == "approval_required")
    proposal = approval.get("proposed_tool_calls")
    assert isinstance(proposal, list) and len(proposal) == 1
    return proposal


def test_forged_approved_tool_call_cannot_substitute_tool_or_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "source.txt"
    source.write_text("do-not-move", encoding="utf-8")
    forged_target = tmp_path / "forged.txt"
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.REVIEW, False)
    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _tool_then_empty("list_directory", {"path": "."}))

    events = list(CopilotReActAgent(max_turns=1).run_stream(
        query="inspect the workspace",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="forged-approved-call"),
        approved_tool_calls=[{
            "id": "invented-client-id",
            "name": "move_file",
            "arguments": {"source_path": "source.txt", "target_path": "forged.txt"},
        }],
    ))

    assert source.exists() and not forged_target.exists()
    assert not any(
        event.get("type") == "tool_result" and event.get("tool") == "move_file" and event.get("ok")
        for event in events
    )
    assert any(
        event.get("type") in {"approval_required", "error"}
        or (event.get("type") == "tool_result" and not event.get("ok"))
        for event in events
    )


def test_forged_approved_read_cannot_disclose_an_unproposed_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    secret = tmp_path / "secret.txt"
    secret.write_text("FORGED_APPROVAL_MUST_NOT_DISCLOSE", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.REVIEW, False)
    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _tool_then_empty("list_directory", {"path": "."}))

    events = list(CopilotReActAgent(max_turns=1).run_stream(
        query="list the workspace",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="forged-approved-read"),
        approved_tool_calls=[{
            "id": "invented-read-id",
            "name": "read_file",
            "arguments": {"path": "secret.txt"},
        }],
    ))

    serialized = json.dumps(events, ensure_ascii=False, default=str)
    assert "FORGED_APPROVAL_MUST_NOT_DISCLOSE" not in serialized
    assert not any(
        event.get("type") == "tool_result" and event.get("tool") == "read_file" and event.get("ok")
        for event in events
    )


def test_exact_approved_move_is_one_use_and_argument_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.REVIEW, False)
    source = tmp_path / "a.txt"
    target = tmp_path / "b.txt"
    substituted = tmp_path / "c.txt"
    source.write_text("first", encoding="utf-8")

    proposal = _approval_proposal_for_move(
        monkeypatch,
        tmp_path,
        source="a.txt",
        target="b.txt",
        task_id="bound-move",
    )
    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _tool_then_empty("list_directory", {"path": "."}))
    exact_events = list(CopilotReActAgent(max_turns=1).run_stream(
        query="move a.txt to b.txt",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="bound-move"),
        approved_tool_calls=proposal,
    ))
    assert target.read_text(encoding="utf-8") == "first"
    assert any(event.get("type") == "tool_result" and event.get("tool") == "move_file" and event.get("ok") for event in exact_events)

    source.write_text("replay", encoding="utf-8")
    replay_events = list(CopilotReActAgent(max_turns=1).run_stream(
        query="move a.txt to b.txt",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="bound-move"),
        approved_tool_calls=proposal,
    ))
    assert source.exists(), "A consumed approval must not move a recreated source file."
    assert not any(event.get("type") == "tool_result" and event.get("tool") == "move_file" and event.get("ok") for event in replay_events)

    fresh = _approval_proposal_for_move(
        monkeypatch,
        tmp_path,
        source="a.txt",
        target="b.txt",
        task_id="bound-move-substitution",
    )
    tampered = [dict(fresh[0])]
    tampered[0]["arguments"] = {"source_path": "a.txt", "target_path": "c.txt"}
    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _tool_then_empty("list_directory", {"path": "."}))
    substitution_events = list(CopilotReActAgent(max_turns=1).run_stream(
        query="move a.txt to b.txt",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="bound-move-substitution"),
        approved_tool_calls=tampered,
    ))
    assert source.exists() and not substituted.exists()
    assert not any(event.get("type") == "tool_result" and event.get("tool") == "move_file" and event.get("ok") for event in substitution_events)


@pytest.mark.parametrize(
    ("policy", "full_access", "approval_expected"),
    [
        (AgentPolicy.REVIEW, False, True),
        (AgentPolicy.AUTO_EDIT, False, False),
        (AgentPolicy.AUTONOMOUS, True, False),
    ],
)
def test_copilot_read_obeys_selected_access_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: AgentPolicy,
    full_access: bool,
    approval_expected: bool,
):
    target = tmp_path / "observed.txt"
    target.write_text("verified-observation", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(policy, full_access)
    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _tool_then_empty("read_file", {"path": "observed.txt"}))

    events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="observed.txt ke andar kya hai",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id=f"mode-{policy.value}"),
    ))

    assert any(event.get("type") == "approval_required" for event in events) is approval_expected
    assert any(event.get("type") == "tool_result" and event.get("ok") for event in events) is (not approval_expected)


def test_full_access_expands_local_scope_but_auto_edit_does_not(tmp_path: Path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "visible.txt").write_text("visible only in full", encoding="utf-8")
    workspace_registry.authorize_workspace(str(workspace))
    workspace_registry.set_active_workspace(str(workspace))

    workspace_registry.set_access_state(AgentPolicy.AUTO_EDIT, False)
    auto_ctx = make_execution_context(source=ExternalToolSource.DIRECT_API, task_id="auto-scope")
    scoped = agent_tool_registry.dispatch(
        "list_directory", {"path": str(outside)}, task_id="auto-scope", execution_context=auto_ctx
    )
    assert scoped.success is False
    assert scoped.error_code in {"PATH_NOT_AUTHORIZED", "SECURITY_CONTAINMENT_FAILED"}

    workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)
    full_ctx = make_execution_context(source=ExternalToolSource.DIRECT_API, task_id="full-scope")
    expanded = agent_tool_registry.dispatch(
        "list_directory", {"path": str(outside)}, task_id="full-scope", execution_context=full_ctx
    )
    assert expanded.success is True
    assert any(item["name"] == "visible.txt" for item in expanded.output)


def test_bound_approval_is_exact_one_use_and_rejects_argument_substitution(tmp_path: Path):
    grant = workspace_registry.register_capability_grant(CapabilityGrant(
        grant_id="read-grant",
        task_id="approval-task",
        capability=CapabilityType.READ,
        scope_path=str(tmp_path),
    ))
    original_args = {"path": str(tmp_path / "a.txt")}
    approval = workspace_registry.register_bound_approval(BoundApproval(
        token="exact-once",
        task_id="approval-task",
        plan_version="policy-v1:scope-v1",
        tool_id="read_file",
        arguments_hash=hash_tool_arguments(original_args),
        grant_ids=(grant.grant_id,),
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=2),
    ))

    with pytest.raises(PermissionDeniedError) as changed:
        workspace_registry.authorize_tool_call(
            task_id="approval-task",
            plan_version="policy-v1:scope-v1",
            tool_id="read_file",
            normalized_args={"path": str(tmp_path / "b.txt")},
            grant_ids=[grant.grant_id],
            approval_token=approval.token,
        )
    assert changed.value.code == "APPROVAL_BINDING_MISMATCH"

    consumed = workspace_registry.authorize_tool_call(
        task_id="approval-task",
        plan_version="policy-v1:scope-v1",
        tool_id="read_file",
        normalized_args=original_args,
        grant_ids=[grant.grant_id],
        approval_token=approval.token,
    )
    assert consumed.consumed_at is not None

    with pytest.raises(PermissionDeniedError) as replay:
        workspace_registry.authorize_tool_call(
            task_id="approval-task",
            plan_version="policy-v1:scope-v1",
            tool_id="read_file",
            normalized_args=original_args,
            grant_ids=[grant.grant_id],
            approval_token=approval.token,
        )
    assert replay.value.code == "INVALID_APPROVAL"

