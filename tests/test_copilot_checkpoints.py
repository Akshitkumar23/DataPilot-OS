"""Adversarial tests for per-run Copilot workspace checkpoints and undo."""

from __future__ import annotations

import pytest

from backend.agent import checkpoints as checkpoints_module
from backend.agent.checkpoints import WorkspaceCheckpointStore, workspace_checkpoints
from backend.agent.copilot_tools import CopilotToolCatalog, CopilotToolContext
from backend.agent.permissions import AgentPolicy, workspace_registry


@pytest.fixture(autouse=True)
def clean_state():
    workspace_registry.clear()
    yield
    workspace_registry.clear()


def test_undo_restores_overwritten_file(tmp_path):
    store = WorkspaceCheckpointStore()
    target = tmp_path / "notes.txt"
    target.write_text("original", encoding="utf-8")

    store.capture("run-1", str(target))
    target.write_text("mutated", encoding="utf-8")

    result = store.undo_run("run-1")
    assert result["ok"] is True
    assert str(target) in result["restored"]
    assert target.read_text(encoding="utf-8") == "original"


def test_undo_removes_file_created_after_snapshot(tmp_path):
    store = WorkspaceCheckpointStore()
    target = tmp_path / "created.txt"

    store.capture("run-1", str(target))
    target.write_text("brand new", encoding="utf-8")

    result = store.undo_run("run-1")
    assert result["ok"] is True
    assert str(target) in result["removed"]
    assert not target.exists()


def test_first_snapshot_wins_across_multiple_mutations(tmp_path):
    store = WorkspaceCheckpointStore()
    target = tmp_path / "multi.txt"
    target.write_text("v1", encoding="utf-8")

    store.capture("run-1", str(target))
    target.write_text("v2", encoding="utf-8")
    store.capture("run-1", str(target))
    target.write_text("v3", encoding="utf-8")

    result = store.undo_run("run-1")
    assert result["ok"] is True
    assert target.read_text(encoding="utf-8") == "v1"


def test_undo_unknown_run_fails_closed(tmp_path):
    store = WorkspaceCheckpointStore()
    result = store.undo_run("never-seen")
    assert result["ok"] is False
    assert result["error_code"] == "NO_CHECKPOINT"
    assert store.undo_run(None)["error_code"] == "NO_RUN_ID"


def test_oversized_file_is_reported_as_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints_module, "_MAX_SNAPSHOT_BYTES", 8)
    store = WorkspaceCheckpointStore()
    target = tmp_path / "big.txt"
    target.write_text("this content exceeds the snapshot cap", encoding="utf-8")

    store.capture("run-1", str(target))
    target.write_text("mutated", encoding="utf-8")

    result = store.undo_run("run-1")
    assert result["ok"] is True
    assert result["restored"] == []
    assert any(entry["path"] == str(target) for entry in result["skipped"])


def test_directory_snapshot_is_not_silently_faked(tmp_path):
    store = WorkspaceCheckpointStore()
    folder = tmp_path / "pkg"
    folder.mkdir()

    store.capture("run-1", str(folder))
    result = store.undo_run("run-1")
    assert any(entry["path"] == str(folder) for entry in result["skipped"])
    assert folder.exists()


def test_checkpoint_survives_newer_runs_and_undo_is_one_shot(tmp_path):
    store = WorkspaceCheckpointStore(max_runs=2)
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("a0", encoding="utf-8")
    second.write_text("b0", encoding="utf-8")

    store.capture("run-1", str(first))
    first.write_text("a1", encoding="utf-8")
    store.capture("run-2", str(second))
    second.write_text("b1", encoding="utf-8")

    assert store.has_checkpoint("run-1") is True
    store.undo_run("run-1")
    assert first.read_text(encoding="utf-8") == "a0"
    assert second.read_text(encoding="utf-8") == "b1"
    assert store.has_checkpoint("run-1") is False
    assert store.undo_run("run-1")["error_code"] == "NO_CHECKPOINT"


def test_copilot_patch_is_undone_through_the_catalog(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    target = tmp_path / "module.py"
    target.write_text("value = 1\n", encoding="utf-8")

    catalog = CopilotToolCatalog()
    ctx = CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="run-catalog")
    res = catalog.execute("apply_file_patch", {"path": str(target), "new_content": "value = 2\n"}, ctx)
    assert res["ok"] is True, res
    assert target.read_text(encoding="utf-8") == "value = 2\n"

    undo = workspace_checkpoints.undo_run("run-catalog")
    assert undo["ok"] is True
    assert target.read_text(encoding="utf-8") == "value = 1\n"


def test_gated_plan_mode_mutation_creates_no_checkpoint(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    target = tmp_path / "module.py"
    target.write_text("value = 1\n", encoding="utf-8")

    catalog = CopilotToolCatalog()
    ctx = CopilotToolContext(mode="plan", workspace_root=str(tmp_path), task_id="run-plan")
    res = catalog.execute("apply_file_patch", {"path": str(target), "new_content": "value = 2\n"}, ctx)
    assert res["ok"] is False
    assert res.get("gated_in_plan") is True

    assert workspace_checkpoints.has_checkpoint("run-plan") is False
    assert target.read_text(encoding="utf-8") == "value = 1\n"
