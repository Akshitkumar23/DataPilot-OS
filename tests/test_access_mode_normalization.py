from __future__ import annotations

import json

import pytest
from fastapi.responses import JSONResponse

from backend.agent.permissions import AgentPolicy, WorkspaceRegistry, workspace_registry
from backend.api.agent import PolicyRequest, set_policy as set_policy_endpoint


@pytest.fixture(autouse=True)
def _restore_global_access_state(monkeypatch: pytest.MonkeyPatch):
    old_policy = workspace_registry.get_policy()
    old_full_access = workspace_registry.get_full_access()
    monkeypatch.setattr(workspace_registry, "save_settings", lambda: None)
    yield
    workspace_registry.set_policy(old_policy)
    workspace_registry.set_expanded_filesystem_scope(old_full_access)


@pytest.mark.parametrize(
    ("policy", "full_access"),
    [
        ("review", False),
        ("auto_edit", False),
        ("autonomous", True),
    ],
)
def test_policy_endpoint_accepts_only_the_three_visible_access_states(policy: str, full_access: bool):
    result = set_policy_endpoint(PolicyRequest(policy=policy, full_access=full_access))

    assert result["policy"] == policy
    assert result["full_access"] is full_access
    assert workspace_registry.get_policy().value == policy
    assert workspace_registry.get_full_access() is full_access


@pytest.mark.parametrize(
    ("starting_policy", "starting_full_access", "payload", "expected"),
    [
        (AgentPolicy.REVIEW, False, {"policy": "auto_edit"}, (AgentPolicy.AUTO_EDIT, False)),
        (AgentPolicy.AUTO_EDIT, False, {"policy": "autonomous"}, (AgentPolicy.AUTONOMOUS, True)),
        (AgentPolicy.AUTO_EDIT, False, {"full_access": True}, (AgentPolicy.AUTONOMOUS, True)),
        (AgentPolicy.AUTO_EDIT, False, {"full_access": False}, (AgentPolicy.AUTO_EDIT, False)),
        (AgentPolicy.AUTONOMOUS, True, {"full_access": False}, (AgentPolicy.REVIEW, False)),
    ],
)
def test_partial_policy_updates_resolve_to_a_legal_pair(
    starting_policy: AgentPolicy,
    starting_full_access: bool,
    payload: dict,
    expected: tuple[AgentPolicy, bool],
):
    workspace_registry.set_policy(starting_policy)
    workspace_registry.set_expanded_filesystem_scope(starting_full_access)

    result = set_policy_endpoint(PolicyRequest(**payload))

    assert (workspace_registry.get_policy(), workspace_registry.get_full_access()) == expected
    assert (result["policy"], result["full_access"]) == (expected[0].value, expected[1])


@pytest.mark.parametrize(
    ("policy", "full_access"),
    [
        ("review", True),
        ("auto_edit", True),
        ("autonomous", False),
        ("not-a-policy", True),
        ("not-a-policy", None),
    ],
)
def test_invalid_policy_request_fails_closed(policy: str, full_access: bool | None):
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    workspace_registry.set_expanded_filesystem_scope(True)

    response = set_policy_endpoint(PolicyRequest(policy=policy, full_access=full_access))

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert workspace_registry.get_policy() == AgentPolicy.REVIEW
    assert workspace_registry.get_full_access() is False


@pytest.mark.parametrize(
    ("policy", "full_access"),
    [
        ("review", False),
        ("auto_edit", False),
        ("autonomous", True),
    ],
)
def test_legal_persisted_pair_is_restored(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    full_access: bool,
):
    monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
    (tmp_path / "agent_access.json").write_text(
        json.dumps({"policy": policy, "full_access": full_access}),
        encoding="utf-8",
    )

    registry = WorkspaceRegistry()
    registry.load_settings()

    assert registry.get_policy().value == policy
    assert registry.get_full_access() is full_access


@pytest.mark.parametrize(
    ("policy", "full_access"),
    [
        ("review", True),
        ("auto_edit", True),
        ("autonomous", False),
        ("not-a-policy", True),
    ],
)
def test_invalid_persisted_pair_fails_closed(tmp_path, monkeypatch: pytest.MonkeyPatch, policy: str, full_access: bool):
    monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
    (tmp_path / "agent_access.json").write_text(
        json.dumps({"policy": policy, "full_access": full_access}),
        encoding="utf-8",
    )

    registry = WorkspaceRegistry()
    registry.load_settings()

    assert registry.get_policy() == AgentPolicy.REVIEW
    assert registry.get_full_access() is False
