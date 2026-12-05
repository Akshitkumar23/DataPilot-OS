"""Hostile black-box checks for the Phase 17 durable Plan/Act boundary."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.api.agent as agent_api
import backend.api.chat as chat_api
import backend.api.datasets as datasets_api
from backend.agent.permissions import (
    AgentAction,
    AgentPolicy,
    BoundApproval,
    CapabilityGrant,
    CapabilityType,
    PermissionDeniedError,
    WorkspaceRegistry,
    enforce_operation_permission,
    hash_tool_arguments,
    workspace_registry,
)
from backend.agent.planner import TaskStep, WorkspaceTaskPlan
from backend.agent.registry import ToolResult, agent_tool_registry
from backend.main import validate_bind_host
from backend.persistence.investigation_store import (
    ApprovalUnavailable,
    InvestigationStore,
    InvestigationStoreError,
    VersionConflict,
)
from modules.models.execution_result import CanonicalQueryResponse
from server import app


def _read_only_plan() -> dict:
    return {
        "intent_type": "DATA_PROFILING",
        "primary_intent": "DATA_PROFILING",
        "execution_plan": [
            {
                "step_number": 1,
                "step_name": "Inspect metadata",
                "description": "Inspect without changing user data.",
                "action_type": "inspect_project",
                "parameters": {},
                "requires_dataset": False,
                "side_effect_level": "read_only",
                "expected_artifacts": ["summary"],
            }
        ],
    }


@pytest.fixture()
def durable_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    store = InvestigationStore(tmp_path / "phase17.sqlite3")
    monkeypatch.setattr(chat_api, "_investigation_store", store)
    monkeypatch.setattr(agent_api, "_investigation_store", store)
    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(tmp_path))
    client = TestClient(app)
    yield client
    workspace_registry.clear()


def test_act_requires_explicit_approval_even_for_read_only_plan(
    durable_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Act is an effect boundary: a persisted plan is not itself user approval."""
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_kwargs: _read_only_plan())
    planned = durable_client.post(
        "/api/chat",
        json={"query": "Inspect dataset metadata", "mode": "plan", "request_id": "hostile-plan"},
    )
    assert planned.status_code == 200, planned.text
    plan = planned.json()["plan"]

    calls: list[str] = []
    monkeypatch.setattr(
        chat_api.QueryOrchestrator,
        "process_validated_plan",
        staticmethod(
            lambda **_kwargs: calls.append("executed")
            or CanonicalQueryResponse(
                request_id="unexpected",
                status="SUCCEEDED",
                phase="SUCCEEDED",
                result={"response": "unexpected execution"},
            )
        ),
        raising=False,
    )
    acted = durable_client.post(
        "/api/chat",
        json={
            "query": "Run it",
            "mode": "act",
            "plan_id": plan["plan_id"],
            "plan_version": plan["plan_version"],
            "approval": False,
            "request_id": "hostile-act-without-approval",
        },
    )

    assert acted.status_code == 422, acted.text
    detail = acted.json().get("detail", acted.json())
    assert detail["error"]["code"] == "PLAN_APPROVAL_REQUIRED"
    assert calls == []


def test_terminal_task_cannot_be_cancelled_after_success(
    durable_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = InvestigationStore(tmp_path / "cancel-race.sqlite3")
    monkeypatch.setattr(agent_api, "_investigation_store", store)
    investigation_id = store.create_investigation({}, idempotency_key="cancel:inv")
    version = store.append_plan_version(
        investigation_id,
        {"steps": []},
        expected_version=0,
        idempotency_key="cancel:plan",
    )
    task_id = store.create_task_run(investigation_id, version, idempotency_key="cancel:task")
    store.append_event(
        task_id,
        "execution_finished",
        {"ok": True},
        idempotency_key="cancel:finished",
        task_status="succeeded",
    )

    response = durable_client.post(f"/api/agent/durable/tasks/{task_id}/cancel")

    assert response.status_code == 409, response.text
    assert store.resume_task(task_id)["status"] == "succeeded"


def _workspace_plan(workspace: Path, steps: list[TaskStep]) -> WorkspaceTaskPlan:
    return WorkspaceTaskPlan(objective="Hostile workspace task", workspace_path=str(workspace), steps=steps)


def test_home_copilot_routes_workspace_read_through_typed_tool(
    durable_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "read-me.txt"
    target.write_text("typed workspace evidence", encoding="utf-8")
    plan = _workspace_plan(tmp_path, [TaskStep(tool_name="read_file", arguments={"path": str(target)})])
    monkeypatch.setattr("backend.agent.planner.generate_task_plan", lambda **_kwargs: plan)

    planned = durable_client.post("/api/chat", json={
        "query": "Read file read-me.txt in workspace",
        "mode": "plan",
        "context": {"workspace_path": str(tmp_path)},
    })
    assert planned.status_code == 200, planned.text
    persisted = planned.json()["plan"]
    assert persisted["task_envelope"]["domain"] == "WORKSPACE"
    acted = durable_client.post("/api/chat", json={
        "query": "Run approved read",
        "mode": "act",
        "plan_id": persisted["plan_id"],
        "plan_version": persisted["plan_version"],
        "approval": True,
        "context": {"workspace_path": str(tmp_path)},
    })
    assert acted.status_code == 200, acted.text
    assert acted.json()["status"] == "SUCCEEDED"
    assert "typed workspace evidence" in str(acted.json()["result"])


def test_home_copilot_routes_approved_write_and_process_tools(
    durable_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "approved.txt"
    plan = _workspace_plan(tmp_path, [
        TaskStep(tool_name="create_file", arguments={"path": str(target), "content": "approved"}, requires_approval=True),
        TaskStep(tool_name="execute_command", arguments={"command": "echo verified", "cwd": str(tmp_path)}, requires_approval=True),
    ])
    monkeypatch.setattr("backend.agent.planner.generate_task_plan", lambda **_kwargs: plan)
    planned = durable_client.post("/api/chat", json={
        "query": "Create file approved.txt then run command echo verified",
        "mode": "plan",
        "context": {"workspace_path": str(tmp_path)},
    }).json()["plan"]
    assert [item["capability"] for item in planned["execution_approvals"]] == ["write", "process"]

    acted = durable_client.post("/api/chat", json={
        "query": "Run approved workspace plan",
        "mode": "act",
        "plan_id": planned["plan_id"],
        "plan_version": planned["plan_version"],
        "approval": True,
        "context": {"workspace_path": str(tmp_path)},
    })
    assert acted.status_code == 200, acted.text
    assert target.read_text(encoding="utf-8") == "approved"
    assert acted.json()["status"] == "SUCCEEDED"


@pytest.mark.parametrize("computed_summary", ["dataset profiled: north leads", "dataset profiled: south leads"])
def test_home_copilot_coordinated_plan_requires_fresh_workspace_approval(
    durable_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    computed_summary: str,
) -> None:
    report_path = tmp_path / "analysis-report.md"
    workspace_plan = _workspace_plan(tmp_path, [
        TaskStep(
            tool_name="create_file",
            arguments={"path": str(report_path), "content": "approved analysis report"},
            requires_approval=True,
        ),
    ])
    monkeypatch.setattr("backend.agent.planner.generate_task_plan", lambda **_kwargs: workspace_plan)
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_kwargs: {
        "primary_intent": "DATA_PROFILING",
        "execution_plan": [{
            "step_number": 1,
            "step_name": "Profile dataset",
            "description": "Analyze the dataset before reporting.",
            "action_type": "profile_data",
            "parameters": {},
            "requires_dataset": False,
            "side_effect_level": "read_only",
            "expected_artifacts": ["summary"],
        }],
    })
    stage_calls: list[str] = []
    monkeypatch.setattr(
        chat_api.QueryOrchestrator,
        "process_validated_plan",
        staticmethod(lambda **_kwargs: stage_calls.append("data_science") or CanonicalQueryResponse(
            request_id="coordinated-ds",
            status="SUCCEEDED",
            phase="SUCCEEDED",
            result={"summary": computed_summary},
        )),
        raising=False,
    )

    planned_response = durable_client.post("/api/chat", json={
        "query": "Analyze sales.csv and write analysis-report.md in the workspace",
        "mode": "plan",
        "context": {"workspace_path": str(tmp_path)},
    })
    assert planned_response.status_code == 200, planned_response.text
    planned = planned_response.json()["plan"]
    assert planned["task_envelope"]["domain"] == "COORDINATED"
    assert planned["coordinated_stages"]["data_science_command_count"] == 1
    assert planned["execution_plan"][1]["depends_on"] == [1]
    assert planned["workspace_command_templates"][0]["arguments"]["content"] == {"$ref": "data_science.result"}

    first_act = durable_client.post("/api/chat", json={
        "query": "Run the approved hybrid plan",
        "mode": "act",
        "plan_id": planned["plan_id"],
        "plan_version": planned["plan_version"],
        "approval": True,
        "context": {"workspace_path": str(tmp_path)},
    })

    assert first_act.status_code == 200, first_act.text
    paused = first_act.json()
    assert paused["status"] == "AWAITING_APPROVAL"
    assert stage_calls == ["data_science"]
    assert not report_path.exists(), "Workspace mutation must wait for approval of resolved arguments"
    assert paused["result"]["resolved_commands"][0]["arguments"]["content"] == computed_summary
    assert paused["result"]["plan_version"] == planned["plan_version"] + 1

    second_act = durable_client.post("/api/chat", json={
        "query": "Approve the resolved report",
        "mode": "act",
        "plan_id": planned["plan_id"],
        "plan_version": paused["result"]["plan_version"],
        "approval": True,
        "context": {"workspace_path": str(tmp_path)},
    })
    assert second_act.status_code == 200, second_act.text
    completed = second_act.json()
    assert completed["status"] == "SUCCEEDED"
    assert report_path.read_text(encoding="utf-8") == computed_summary
    assert stage_calls == ["data_science"], "Second approval must resume workspace work without rerunning DS"

    for replay_version in (planned["plan_version"], paused["result"]["plan_version"]):
        replay = durable_client.post("/api/chat", json={
            "query": "Replay old approval",
            "mode": "act",
            "plan_id": planned["plan_id"],
            "plan_version": replay_version,
            "approval": True,
            "context": {"workspace_path": str(tmp_path)},
        })
        assert replay.status_code == 422, replay.text


@pytest.mark.parametrize("swap", ["tool", "grant"])
def test_durable_approval_swap_fails_without_consuming(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    swap: str,
) -> None:
    store = InvestigationStore(tmp_path / f"approval-{swap}.sqlite3")
    monkeypatch.setattr(chat_api, "_investigation_store", store)
    investigation_id = "plan-binding"
    task_id = "task-binding"
    good_grant = "grant-good"
    other_grant = "grant-other"
    approval_id = "approval-binding"
    target = tmp_path / "evidence.txt"
    target.write_text("evidence", encoding="utf-8")
    arguments = {"path": str(target)}
    plan = {
        "plan_id": investigation_id,
        "plan_version": 1,
        "commands": [{"tool": "read_file", "arguments": arguments}],
        "execution_approvals": [{
            "approval_id": approval_id,
            "task_id": task_id,
            "tool_id": "read_file",
            "arguments_hash": hash_tool_arguments(arguments),
            "grant_ids": [good_grant],
        }],
        "steps": [],
    }
    store.create_investigation({}, investigation_id=investigation_id, idempotency_key=f"{swap}:inv")
    store.append_plan_version(investigation_id, plan, expected_version=0, idempotency_key=f"{swap}:plan")
    store.create_task_run(investigation_id, 1, task_id=task_id, idempotency_key=f"{swap}:task")
    store.record_grant(investigation_id, "read", str(tmp_path), grant_id=good_grant, idempotency_key=f"{swap}:good")
    store.record_grant(investigation_id, "read", str(tmp_path), grant_id=other_grant, idempotency_key=f"{swap}:other")
    stored_tool = "list_directory" if swap == "tool" else "read_file"
    stored_grants = [other_grant] if swap == "grant" else [good_grant]
    store.record_approval(
        task_id,
        1,
        stored_tool,
        hash_tool_arguments(arguments),
        stored_grants,
        (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
        approval_id=approval_id,
        idempotency_key=f"{swap}:approval",
    )

    with pytest.raises((ApprovalUnavailable, PermissionDeniedError)):
        chat_api._authorize_plan_command(plan, 0)

    consumed = store.consume_bound_approval(
        approval_id,
        task_id=task_id,
        plan_version=1,
        tool_id=stored_tool,
        normalized_args_hash=hash_tool_arguments(arguments),
        grant_ids=stored_grants,
    )
    assert consumed["consumed_at"]


def test_mid_run_cancel_stops_before_next_workspace_step(
    durable_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plan = _workspace_plan(tmp_path, [
        TaskStep(tool_name="list_directory", arguments={"path": str(tmp_path)}),
        TaskStep(tool_name="list_directory", arguments={"path": str(tmp_path)}),
    ])
    monkeypatch.setattr("backend.agent.planner.generate_task_plan", lambda **_kwargs: plan)
    planned = durable_client.post("/api/chat", json={
        "query": "List files in workspace twice",
        "mode": "plan",
        "context": {"workspace_path": str(tmp_path)},
    }).json()["plan"]
    calls: list[str] = []

    def cancel_after_first(tool_name: str, _args: dict, task_id: str) -> ToolResult:
        calls.append(tool_name)
        agent_api.cancel_durable_task(task_id)
        return ToolResult(success=True, tool_name=tool_name, output={"entries": []})

    monkeypatch.setattr(agent_tool_registry, "dispatch", cancel_after_first)
    acted = durable_client.post("/api/chat", json={
        "query": "Run approved workspace plan",
        "mode": "act",
        "plan_id": planned["plan_id"],
        "plan_version": planned["plan_version"],
        "approval": True,
        "context": {"workspace_path": str(tmp_path)},
    })
    assert acted.status_code == 200, acted.text
    assert acted.json()["status"] == "CANCELLED"
    assert calls == ["list_directory"]


def test_bound_approval_rejects_scope_expansion_and_replay(tmp_path: Path) -> None:
    registry = WorkspaceRegistry()
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    task_id = "task-approval"
    grant = registry.register_capability_grant(
        CapabilityGrant(
            grant_id="grant-read",
            task_id=task_id,
            capability=CapabilityType.READ,
            scope_path=str(allowed),
        )
    )
    outside_args = {"path": str(outside)}
    registry.register_bound_approval(
        BoundApproval(
            token="outside-token",
            task_id=task_id,
            plan_version="1",
            tool_id="read_file",
            arguments_hash=hash_tool_arguments(outside_args),
            grant_ids=(grant.grant_id,),
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        )
    )
    with pytest.raises(PermissionDeniedError, match="exceed granted path scope") as scope_error:
        registry.authorize_tool_call(
            task_id=task_id,
            plan_version="1",
            tool_id="read_file",
            normalized_args=outside_args,
            grant_ids=[grant.grant_id],
            approval_token="outside-token",
        )
    assert scope_error.value.code == "CAPABILITY_SCOPE_MISMATCH"

    inside = allowed / "input.csv"
    inside.write_text("x\n1\n", encoding="utf-8")
    inside_args = {"path": str(inside)}
    registry.register_bound_approval(
        BoundApproval(
            token="inside-token",
            task_id=task_id,
            plan_version="1",
            tool_id="read_file",
            arguments_hash=hash_tool_arguments(inside_args),
            grant_ids=(grant.grant_id,),
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        )
    )
    registry.authorize_tool_call(
        task_id=task_id,
        plan_version="1",
        tool_id="read_file",
        normalized_args=inside_args,
        grant_ids=[grant.grant_id],
        approval_token="inside-token",
    )
    with pytest.raises(PermissionDeniedError) as replay:
        registry.authorize_tool_call(
            task_id=task_id,
            plan_version="1",
            tool_id="read_file",
            normalized_args=inside_args,
            grant_ids=[grant.grant_id],
            approval_token="inside-token",
        )
    assert replay.value.code == "INVALID_APPROVAL"


def test_stale_versions_duplicate_events_and_restart_are_deterministic(tmp_path: Path) -> None:
    db_path = tmp_path / "restart.sqlite3"
    store = InvestigationStore(db_path)
    investigation_id = store.create_investigation({}, idempotency_key="restart:inv")
    version = store.append_plan_version(
        investigation_id,
        {"steps": []},
        expected_version=0,
        idempotency_key="restart:plan",
    )
    with pytest.raises(VersionConflict):
        store.append_plan_version(
            investigation_id,
            {"steps": []},
            expected_version=0,
            idempotency_key="restart:stale-plan",
        )
    task_id = store.create_task_run(investigation_id, version, idempotency_key="restart:task")
    cursor = store.append_event(task_id, "started", {}, idempotency_key="restart:event")
    assert store.append_event(task_id, "started", {}, idempotency_key="restart:event") == cursor

    reopened = InvestigationStore(db_path)
    assert reopened.resume_task(task_id)["status"] == "pending"
    assert [event["cursor"] for event in reopened.list_events_after(task_id)] == [cursor]
    assert reopened.list_events_after(task_id, cursor) == []


def test_expired_durable_approval_is_never_consumed(tmp_path: Path) -> None:
    store = InvestigationStore(tmp_path / "approval.sqlite3")
    investigation_id = store.create_investigation({}, idempotency_key="approval:inv")
    version = store.append_plan_version(
        investigation_id,
        {"steps": []},
        expected_version=0,
        idempotency_key="approval:plan",
    )
    task_id = store.create_task_run(investigation_id, version, idempotency_key="approval:task")
    approval_id = store.record_approval(
        task_id,
        version,
        "read_file",
        "0" * 64,
        [],
        "2000-01-01T00:00:00+00:00",
        idempotency_key="approval:expired",
    )
    with pytest.raises(ApprovalUnavailable):
        store.consume_approval(approval_id)


def test_corrupt_database_fails_loudly(tmp_path: Path) -> None:
    database = tmp_path / "corrupt.sqlite3"
    database.write_bytes(b"not a sqlite database")
    with pytest.raises(InvestigationStoreError, match="database operation failed"):
        InvestigationStore(database)


def test_source_native_connection_creates_grant_without_upload_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "hostile name Ω.csv"
    source.write_text("value\n1\n2\n", encoding="utf-8")
    upload_dir = Path(datasets_api.UPLOAD_DIR)
    before = {item.name for item in upload_dir.iterdir()} if upload_dir.exists() else set()
    store = InvestigationStore(tmp_path / "source.sqlite3")
    monkeypatch.setattr(datasets_api, "_investigation_store", store)

    entry, _frame, result = datasets_api.connect_local_dataset(str(source))

    after = {item.name for item in upload_dir.iterdir()} if upload_dir.exists() else set()
    assert entry.file_path == str(source)
    assert entry.is_source_native is True
    assert result["source_grant_id"].startswith("grant_")
    assert after == before
    assert source.read_text(encoding="utf-8") == "value\n1\n2\n"


def test_tokenless_non_loopback_binding_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATAPILOT_API_TOKEN", raising=False)
    assert validate_bind_host("127.0.0.1") == "127.0.0.1"
    with pytest.raises(RuntimeError, match="required for non-loopback"):
        validate_bind_host("0.0.0.0")


def test_autonomous_system_level_command_still_requires_one_use_approval(tmp_path: Path) -> None:
    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    try:
        with pytest.raises(PermissionDeniedError) as denied:
            enforce_operation_permission(
                AgentAction.EXECUTE_COMMAND,
                target_path=str(tmp_path),
                command="shutdown /s /t 0",
            )
        assert denied.value.code == "APPROVAL_REQUIRED"
    finally:
        workspace_registry.clear()


def test_planner_failure_is_explicit_and_does_not_create_fake_plan(
    durable_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        chat_api.planning_agent,
        "plan_query",
        lambda **_kwargs: {
            "error_code": "INTENT_PLANNER_UNAVAILABLE",
            "error_message": "Local model is offline",
        },
    )
    response = durable_client.post(
        "/api/chat",
        json={"query": "Investigate the data", "mode": "plan", "request_id": "model-offline"},
    )
    assert response.status_code == 503, response.text
    body = response.json().get("detail", response.json())
    assert body["status"] == "FAILED"
    assert body["error"]["code"] == "INTENT_PLANNER_UNAVAILABLE"
    assert body.get("result") is None
