from datetime import datetime, timedelta, timezone

import pytest

import backend.api.chat as chat_api
from backend.agent.permissions import PermissionDeniedError, hash_tool_arguments, workspace_registry
from backend.persistence.investigation_store import ApprovalUnavailable, InvestigationStore


@pytest.fixture(autouse=True)
def isolated_workspace_registry():
    workspace_registry.clear()
    yield
    workspace_registry.clear()


def test_chat_execution_cannot_swap_persisted_approval_tool_binding(tmp_path, monkeypatch):
    """A plan-side binding must not override the durable approval row."""
    store = InvestigationStore(tmp_path / "approval-binding.sqlite3")
    monkeypatch.setattr(chat_api, "_investigation_store", store)

    investigation_id = store.create_investigation({}, idempotency_key="binding:investigation")
    plan_version = store.append_plan_version(
        investigation_id,
        {"mode": "plan"},
        expected_version=0,
        idempotency_key="binding:plan",
    )
    task_id = store.create_task_run(
        investigation_id,
        plan_version,
        idempotency_key="binding:task",
        status="awaiting_approval",
    )
    target = tmp_path / "input.txt"
    target.write_text("evidence", encoding="utf-8")
    arguments = {"path": str(target)}
    grant_id = store.record_grant(
        investigation_id,
        "read",
        str(tmp_path),
        grant_id="grant-binding",
        idempotency_key="binding:grant",
    )
    approval_id = store.record_approval(
        task_id,
        plan_version,
        "read_file",
        hash_tool_arguments(arguments),
        [grant_id],
        (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
        approval_id="approval-binding",
        idempotency_key="binding:approval",
    )

    tampered_plan = {
        "plan_version": plan_version,
        "commands": [{"tool": "list_directory", "arguments": arguments}],
        "execution_approvals": [{
            "approval_id": approval_id,
            "task_id": task_id,
            "tool_id": "list_directory",
            "arguments_hash": hash_tool_arguments(arguments),
            "grant_ids": [grant_id],
            "capability": "read",
            "scope": str(tmp_path),
            "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
        }],
    }

    with pytest.raises((PermissionDeniedError, ApprovalUnavailable)):
        chat_api._authorize_plan_command(tampered_plan, 0)

    # A mismatch must fail before consumption so the legitimate call remains usable.
    consumed = store.consume_bound_approval(
        approval_id,
        task_id=task_id,
        plan_version=plan_version,
        tool_id="read_file",
        normalized_args_hash=hash_tool_arguments(arguments),
        grant_ids=[grant_id],
    )
    assert consumed["tool_id"] == "read_file"
