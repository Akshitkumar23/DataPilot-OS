"""Adversarial tests for per-session registry isolation."""

from __future__ import annotations

import pytest

from backend.agent.permissions import workspace_registry
from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.core.session_context import current_session, use_session


@pytest.fixture(autouse=True)
def clean_registries():
    workspace_registry.clear()
    dataset_registry.clear()
    yield
    workspace_registry.clear()
    dataset_registry.clear()


def _entry(dataset_id: str) -> DatasetEntry:
    return DatasetEntry(
        dataset_id=dataset_id,
        name=f"{dataset_id}.csv",
        file_path=f"/tmp/{dataset_id}.csv",
        format="csv",
        row_count=3,
        column_count=2,
        knowledge_model={},
        loaded_at="2026-12-02T00:00:00Z",
        file_hash=f"hash-{dataset_id}",
    )


def test_workspace_sessions_do_not_touch_global_state(tmp_path):
    a = tmp_path / "alpha"
    b = tmp_path / "beta"
    a.mkdir()
    b.mkdir()

    assert current_session() is None
    with use_session("chat-a"):
        canon_a = workspace_registry.authorize_workspace(str(a))
        assert workspace_registry.get_active_workspace() == canon_a
        assert workspace_registry.get_authorized_workspaces() == [canon_a]

    with use_session("chat-b"):
        canon_b = workspace_registry.authorize_workspace(str(b))
        assert workspace_registry.get_active_workspace() == canon_b
        assert canon_a not in workspace_registry.get_authorized_workspaces()

    assert workspace_registry.get_active_workspace() is None
    assert workspace_registry.get_authorized_workspaces() == []


def test_session_falls_back_to_global_workspace(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    canon = workspace_registry.authorize_workspace(str(shared))

    with use_session("chat-x"):
        assert workspace_registry.get_active_workspace() == canon
        assert canon in workspace_registry.get_authorized_workspaces()


def test_session_set_active_does_not_rebind_global(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    canon_first = workspace_registry.authorize_workspace(str(first))

    with use_session("chat-y"):
        workspace_registry.authorize_workspace(str(second))
        workspace_registry.set_active_workspace(str(first))
        assert workspace_registry.get_active_workspace() == canon_first

    assert workspace_registry.get_active_workspace() == canon_first


def test_revoke_purges_every_session(tmp_path):
    target = tmp_path / "target"
    target.mkdir()

    with use_session("chat-a"):
        canon = workspace_registry.authorize_workspace(str(target))
    with use_session("chat-b"):
        workspace_registry.set_active_workspace(str(target))

    assert workspace_registry.revoke_workspace(str(target)) is True
    with use_session("chat-a"):
        assert canon not in workspace_registry.get_authorized_workspaces()
        assert workspace_registry.get_active_workspace() is None
    with use_session("chat-b"):
        assert workspace_registry.get_active_workspace() is None


def test_nested_sessions_restore_outer_scope(tmp_path):
    outer = tmp_path / "outer"
    inner = tmp_path / "inner"
    outer.mkdir()
    inner.mkdir()

    with use_session("outer-chat"):
        workspace_registry.authorize_workspace(str(outer))
        with use_session("inner-chat"):
            workspace_registry.authorize_workspace(str(inner))
            assert workspace_registry.get_active_workspace() == str(inner)
        assert current_session() == "outer-chat"
        assert workspace_registry.get_active_workspace() == str(outer)


def test_dataset_sessions_isolate_active_dataset():
    dataset_registry.register("ds-global", _entry("ds-global"))
    assert dataset_registry.set_active("ds-global") is True

    with use_session("chat-a"):
        dataset_registry.register("ds-a", _entry("ds-a"))
        assert dataset_registry.get_active().dataset_id == "ds-a"

    with use_session("chat-b"):
        assert dataset_registry.set_active("ds-global") is True
        assert dataset_registry.get_active().dataset_id == "ds-global"

    assert dataset_registry.get_active().dataset_id == "ds-global"


def test_dataset_session_active_dropped_when_dataset_removed():
    dataset_registry.register("ds-global", _entry("ds-global"))
    dataset_registry.register("ds-temp", _entry("ds-temp"))
    assert dataset_registry.set_active("ds-global") is True

    with use_session("chat-z"):
        dataset_registry.set_active("ds-temp")
        assert dataset_registry.get_active().dataset_id == "ds-temp"
        dataset_registry.remove("ds-temp")
        assert dataset_registry.get_active().dataset_id == "ds-global"
