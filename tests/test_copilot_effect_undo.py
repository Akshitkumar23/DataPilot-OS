from __future__ import annotations

from backend.agent.effect_journal import EffectJournal
from backend.agent.quarantine import QuarantineManager
from backend.core.run_events import RunExecutionManager
from backend.agent.permissions import workspace_registry


def _manager_for_workspace(tmp_path, run_id: str):
    workspace_registry.authorize_workspace(str(tmp_path))
    manager = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    manager.start_run(run_id, query="delete requested file", mode="act")
    manager.emit_event(
        run_id,
        "run_started",
        status="running",
        payload={"workspace_path": str(tmp_path)},
    )
    return manager


def test_completed_reversible_effect_is_undoable_once(tmp_path):
    run_id = "run-reversible"
    target = tmp_path / "keep.txt"
    target.write_text("original", encoding="utf-8")
    journal = EffectJournal(tmp_path / ".datapilot" / "effects.db")
    quarantine = QuarantineManager(tmp_path / ".datapilot" / "trash", journal)
    quarantine.quarantine(target, task_id=run_id, run_id=run_id)
    manager = _manager_for_workspace(tmp_path, run_id)

    summary = manager.effect_summary(run_id)
    assert summary["undo_available"] is True
    result = manager.undo_run_effects(run_id)
    assert result["ok"] is True
    assert target.read_text(encoding="utf-8") == "original"
    assert manager.effect_summary(run_id)["undo_available"] is False


def test_non_reversible_effect_never_advertises_undo(tmp_path):
    run_id = "run-irreversible"
    journal = EffectJournal(tmp_path / ".datapilot" / "effects.db")
    effect_id = journal.prepare(task_id=run_id, run_id=run_id, tool_name="external_submit", effect_class="non_reversible")
    journal.transition(effect_id, "APPLIED")
    journal.transition(effect_id, "VERIFIED")
    journal.transition(effect_id, "COMMITTED")
    manager = _manager_for_workspace(tmp_path, run_id)

    summary = manager.effect_summary(run_id)
    assert summary["undo_available"] is False
    assert "non-reversible" in summary["reason"]
    result = manager.undo_run_effects(run_id)
    assert result["ok"] is False
    assert result["error_code"] == "UNDO_UNAVAILABLE"
