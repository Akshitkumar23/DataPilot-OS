from pathlib import Path

import pytest

from backend.agent.file_effects import DurableInverseUnavailable, FileEffectCoordinator


def _coordinator(tmp_path: Path) -> FileEffectCoordinator:
    return FileEffectCoordinator(tmp_path / ".datapilot", max_blob_bytes=1024 * 1024)


def test_create_is_restart_safe_and_one_shot(tmp_path):
    target = tmp_path / "new.txt"
    effect = _coordinator(tmp_path).prepare("create", target, run_id="run-create")
    target.write_text("created", encoding="utf-8")
    _coordinator(tmp_path).commit(effect)

    restarted = _coordinator(tmp_path)
    result = restarted.rollback(effect.effect_id, authorized_roots=[tmp_path])
    assert result["ok"] and not target.exists()
    assert restarted.rollback(effect.effect_id, authorized_roots=[tmp_path])["already_consumed"] is True


def test_edit_restores_verified_before_image_after_restart(tmp_path):
    target = tmp_path / "edit.txt"
    target.write_text("before", encoding="utf-8")
    effect = _coordinator(tmp_path).prepare("edit", target, run_id="run-edit", tool_call_id="call-1")
    target.write_text("after", encoding="utf-8")
    _coordinator(tmp_path).commit(effect)

    _coordinator(tmp_path).rollback(effect.effect_id, authorized_roots=[tmp_path])
    assert target.read_text(encoding="utf-8") == "before"


def test_tampered_current_file_is_never_overwritten(tmp_path):
    target = tmp_path / "edit.txt"
    target.write_text("before", encoding="utf-8")
    coordinator = _coordinator(tmp_path)
    effect = coordinator.prepare("patch", target, run_id="run-edit")
    target.write_text("after", encoding="utf-8")
    coordinator.commit(effect)
    target.write_text("external change", encoding="utf-8")

    with pytest.raises(Exception, match="diverged"):
        _coordinator(tmp_path).rollback(effect.effect_id, authorized_roots=[tmp_path])
    assert target.read_text(encoding="utf-8") == "external change"


def test_move_inverse_requires_absent_destination_and_restores(tmp_path):
    source, target = tmp_path / "a.txt", tmp_path / "b.txt"
    source.write_text("payload", encoding="utf-8")
    coordinator = _coordinator(tmp_path)
    effect = coordinator.prepare("move", source, target=target, run_id="run-move")
    source.replace(target)
    coordinator.commit(effect)
    _coordinator(tmp_path).rollback(effect.effect_id, authorized_roots=[tmp_path])
    assert source.read_text(encoding="utf-8") == "payload"
    assert not target.exists()


def test_unsupported_directory_and_quota_fail_before_mutation(tmp_path):
    directory = tmp_path / "folder"
    directory.mkdir()
    with pytest.raises(DurableInverseUnavailable):
        _coordinator(tmp_path).prepare("edit", directory)

    large = tmp_path / "large.bin"
    large.write_bytes(b"x" * 64)
    tiny = FileEffectCoordinator(tmp_path / ".tiny", max_blob_bytes=8)
    with pytest.raises(DurableInverseUnavailable, match="quota"):
        tiny.prepare("overwrite", large)
    assert large.read_bytes() == b"x" * 64


def test_run_identity_is_persisted_with_effect(tmp_path):
    target = tmp_path / "identity.txt"
    coordinator = _coordinator(tmp_path)
    effect = coordinator.prepare(
        "create", target, run_id="run-1", tool_call_id="call-9",
        canonical_args_hash="abc", idempotency_key="idem-1",
    )
    record = coordinator.journal.get(effect.effect_id)
    assert record["run_id"] == "run-1"
    assert record["manifest_hash"] == "abc"
    assert "call-9" in record["items"][0]["metadata_json"]


def test_startup_recovery_abandons_unstarted_mutation(tmp_path):
    target = tmp_path / "never-created.txt"
    coordinator = _coordinator(tmp_path)
    effect = coordinator.prepare("create", target, run_id="run-crash")
    recovered = _coordinator(tmp_path).journal.recover()
    assert {"effect_id": effect.effect_id, "state": "ABANDONED"} in recovered


def test_startup_recovery_never_guesses_changed_prepared_effect(tmp_path):
    target = tmp_path / "ambiguous.txt"
    target.write_text("before", encoding="utf-8")
    coordinator = _coordinator(tmp_path)
    effect = coordinator.prepare("edit", target, run_id="run-crash")
    target.write_text("possibly applied", encoding="utf-8")
    recovered = _coordinator(tmp_path).journal.recover()
    assert {"effect_id": effect.effect_id, "state": "NEEDS_ATTENTION"} in recovered
