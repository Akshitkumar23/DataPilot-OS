import json

import pytest

from backend.agent.permissions import AgentPolicy, WorkspaceRegistry
from backend.agent.security import SecurityContainmentError, is_full_access_enabled, revalidate_path_containment


def test_missing_settings_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
    registry = WorkspaceRegistry()
    registry.load_settings()
    assert registry.get_policy() == AgentPolicy.REVIEW
    assert registry.get_expanded_filesystem_scope() is False
    assert registry.get_network_enabled() is False
    stored = json.loads((tmp_path / "agent_access.json").read_text(encoding="utf-8"))
    assert stored["policy"] == "review"
    assert stored["expanded_filesystem_scope"] is False


def test_corrupt_settings_are_preserved_and_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
    settings = tmp_path / "agent_access.json"
    settings.write_text("{not-json", encoding="utf-8")
    registry = WorkspaceRegistry()
    registry.load_settings()
    assert registry.get_policy() == AgentPolicy.REVIEW
    assert registry.get_expanded_filesystem_scope() is False
    assert registry.get_network_enabled() is False
    assert list(tmp_path.glob("agent_access.json.corrupt-*"))


def test_invalid_policy_never_becomes_autonomous(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
    (tmp_path / "agent_access.json").write_text(
        json.dumps({"policy": "superuser", "full_access": True, "network_enabled": False}),
        encoding="utf-8",
    )
    registry = WorkspaceRegistry()
    registry.load_settings()
    assert registry.get_policy() == AgentPolicy.REVIEW
    assert registry.get_expanded_filesystem_scope() is False
    assert registry.get_network_enabled() is False


def test_expanded_scope_never_disables_containment(tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    registry = WorkspaceRegistry()
    registry.authorize_workspace(str(workspace))
    registry.set_expanded_filesystem_scope(True)
    assert is_full_access_enabled() is False
    with pytest.raises(SecurityContainmentError):
        revalidate_path_containment(outside / "file.txt", [workspace])


def test_clear_returns_to_safe_defaults():
    registry = WorkspaceRegistry()
    registry.set_policy(AgentPolicy.AUTONOMOUS)
    registry.set_expanded_filesystem_scope(True)
    registry.set_network_enabled(True)
    registry.clear()
    assert registry.get_policy() == AgentPolicy.REVIEW
    assert registry.get_expanded_filesystem_scope() is False
    assert registry.get_network_enabled() is False
