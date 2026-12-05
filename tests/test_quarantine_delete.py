from pathlib import Path

import pytest

from backend.agent.effect_journal import EffectJournal
from backend.agent.quarantine import QuarantineError, QuarantineManager


def _manager(tmp_path):
    return QuarantineManager(tmp_path / "state" / "trash", EffectJournal(tmp_path / "state" / "effects.db"))


def test_file_quarantine_and_restore(tmp_path):
    source = tmp_path / "work" / "report.txt"
    source.parent.mkdir()
    source.write_text("important", encoding="utf-8")
    manager = _manager(tmp_path)
    result = manager.quarantine(source, task_id="delete")
    assert not source.exists()
    assert manager.journal.undo_available(result["effect_id"])
    assert manager.restore(result["effect_id"], authorized_roots=[tmp_path]) == str(source.resolve())
    assert source.read_text(encoding="utf-8") == "important"


def test_directory_quarantine_is_recursive_and_recoverable(tmp_path):
    source = tmp_path / "work" / "folder"
    source.mkdir(parents=True)
    (source / "nested.txt").write_text("data", encoding="utf-8")
    manager = _manager(tmp_path)
    result = manager.quarantine(source, task_id="delete")
    manager.restore(result["effect_id"], authorized_roots=[tmp_path])
    assert (source / "nested.txt").read_text(encoding="utf-8") == "data"


def test_restore_refuses_destination_conflict(tmp_path):
    source = tmp_path / "work" / "file.txt"
    source.parent.mkdir()
    source.write_text("old", encoding="utf-8")
    manager = _manager(tmp_path)
    result = manager.quarantine(source, task_id="delete")
    source.write_text("new", encoding="utf-8")
    with pytest.raises(QuarantineError, match="refusing to overwrite"):
        manager.restore(result["effect_id"], authorized_roots=[tmp_path])


def test_restore_refuses_tampered_payload(tmp_path):
    source = tmp_path / "work" / "file.txt"
    source.parent.mkdir()
    source.write_text("old", encoding="utf-8")
    manager = _manager(tmp_path)
    result = manager.quarantine(source, task_id="delete")
    (manager.root / result["effect_id"] / "payload").write_text("tampered", encoding="utf-8")
    with pytest.raises(QuarantineError, match="modified"):
        manager.restore(result["effect_id"], authorized_roots=[tmp_path])


def test_purge_requires_separate_destructive_approval(tmp_path):
    source = tmp_path / "work" / "file.txt"
    source.parent.mkdir()
    source.write_text("old", encoding="utf-8")
    manager = _manager(tmp_path)
    effect = manager.quarantine(source, task_id="delete")["effect_id"]
    with pytest.raises(QuarantineError, match="separate destructive approval"):
        manager.purge(effect, destructive_approved=False)
