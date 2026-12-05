"""Phase 31 hostile tests for bounded artifact descriptors.

These tests exercise the public artifact registry rather than mirroring the
implementation.  A sparse multi-gigabyte source must stay a reference, while
unbacked oversized inline content must fail closed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.core.run_events import RunExecutionManager


MIB = 1024 * 1024
FIVE_GIB = 5 * 1024 * 1024 * 1024


def _manager(tmp_path: Path) -> RunExecutionManager:
    return RunExecutionManager(
        store_provider=lambda: None,
        artifact_dir=tmp_path / "artifacts",
        checkpoint_dir=tmp_path / "checkpoints",
    )


def _walk_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_dicts(child)


def _descriptor_from(document: dict) -> dict:
    for candidate in _walk_dicts(document):
        if candidate.get("storage_kind") in {"inline", "file", "dataset"}:
            return candidate
    raise AssertionError("Artifact document contains no versioned storage descriptor")


def test_sparse_five_gib_file_registers_as_a_small_reference_without_source_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "sparse-five-gib.bin"
    with source.open("wb") as handle:
        handle.seek(FIVE_GIB - 1)
        handle.write(b"\0")
    assert source.stat().st_size == FIVE_GIB

    original_open = Path.open

    def guarded_open(path_obj: Path, *args, **kwargs):
        if path_obj.resolve() == source.resolve() and args and any(flag in str(args[0]) for flag in ("r", "+")):
            raise AssertionError("Artifact registration read the multi-GB source payload")
        return original_open(path_obj, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    manager = _manager(tmp_path)
    meta = manager.register_artifact(
        "run_sparse_5g",
        artifact_type="dataset_export",
        title="Sparse output",
        content={
            "path": str(source),
            "format": "application/octet-stream",
            "size_bytes": FIVE_GIB,
        },
    )

    manifest_path = Path(meta["content_uri"])
    assert manifest_path.stat().st_size < MIB
    document = manager.get_artifact(meta["artifact_id"])
    assert document is not None
    descriptor = _descriptor_from(document)
    assert descriptor["storage_kind"] == "file"
    assert descriptor["size_bytes"] == FIVE_GIB
    assert descriptor.get("content_uri") or descriptor.get("path_ref")
    assert "pending" in json.dumps(descriptor).lower() or descriptor.get("fingerprint")


def test_unbacked_content_over_inline_ceiling_fails_closed_and_writes_nothing(tmp_path: Path):
    manager = _manager(tmp_path)
    before = set((tmp_path / "artifacts").glob("*.json")) if (tmp_path / "artifacts").exists() else set()

    with pytest.raises((ValueError, TypeError), match=r"(?i)(inline|artifact|payload|size|backed|large)"):
        manager.register_artifact(
            "run_oversize_inline",
            artifact_type="json",
            title="Must not inline",
            content={"payload": "x" * (MIB + 1)},
        )

    after = set((tmp_path / "artifacts").glob("*.json")) if (tmp_path / "artifacts").exists() else set()
    assert after == before


def test_raw_bytes_are_never_lossily_decoded_into_artifact_json(tmp_path: Path):
    manager = _manager(tmp_path)
    hostile = bytes(range(256)) * 40

    with pytest.raises((ValueError, TypeError), match=r"(?i)(binary|bytes|descriptor|file|unsupported)"):
        manager.register_artifact(
            "run_raw_bytes",
            artifact_type="unknown_blob",
            title="Opaque bytes",
            content={"blob": hostile},
        )

    for manifest in (tmp_path / "artifacts").glob("*.json"):
        text = manifest.read_text(encoding="utf-8")
        assert "�" not in text
        assert "\\ufffd" not in text.lower()


def test_descriptor_cache_is_deterministically_bounded_to_64_records(tmp_path: Path):
    manager = _manager(tmp_path)
    artifact_ids: list[str] = []
    for index in range(70):
        meta = manager.register_artifact(
            "run_cache_bound",
            artifact_type="metrics",
            title=f"Metric {index}",
            content={"metrics": {"index": index}},
        )
        artifact_ids.append(meta["artifact_id"])

    assert len(manager._artifact_cache) <= 64  # Product memory budget, not implementation shape.
    assert artifact_ids[-1] in manager._artifact_cache
    # An evicted descriptor must remain recoverable from its small manifest.
    recovered = manager.get_artifact(artifact_ids[0])
    assert recovered and recovered["artifact_id"] == artifact_ids[0]
    assert len(manager._artifact_cache) <= 64

