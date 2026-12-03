import sqlite3

import pytest

from backend.agent.effect_journal import EffectJournal, EffectJournalError


def test_schema_is_applied_and_verified(tmp_path):
    journal = EffectJournal(tmp_path / "effects.db")
    with sqlite3.connect(journal.db_path) as conn:
        tables = {row[0] for row in conn.execute("select name from sqlite_master where type='table'")}
    assert {"effects", "effect_items", "effect_transitions"} <= tables


def test_effect_state_machine_and_truthful_undo(tmp_path):
    journal = EffectJournal(tmp_path / "effects.db")
    reversible = journal.prepare(task_id="t", tool_name="write", effect_class="reversible")
    for state in ("APPLIED", "VERIFIED", "COMMITTED"):
        journal.transition(reversible, state)
    assert journal.undo_available(reversible) is True

    external = journal.prepare(task_id="t", tool_name="gui", effect_class="non_reversible")
    for state in ("APPLIED", "VERIFIED", "COMMITTED"):
        journal.transition(external, state)
    assert journal.undo_available(external) is False


def test_invalid_transition_fails_closed(tmp_path):
    journal = EffectJournal(tmp_path / "effects.db")
    effect = journal.prepare(task_id="t", tool_name="write", effect_class="reversible")
    with pytest.raises(EffectJournalError, match="Invalid effect transition"):
        journal.transition(effect, "COMMITTED")


def test_restart_recovery_marks_unverified_work_for_attention(tmp_path):
    path = tmp_path / "effects.db"
    effect = EffectJournal(path).prepare(task_id="t", tool_name="write", effect_class="reversible")
    recovered = EffectJournal(path).recover()
    assert recovered == [{"effect_id": effect, "state": "NEEDS_ATTENTION"}]
    assert EffectJournal(path).get(effect)["state"] == "NEEDS_ATTENTION"
