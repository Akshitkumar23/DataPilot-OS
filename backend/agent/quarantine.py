"""Recoverable deletion with durable evidence."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

from backend.agent.effect_journal import EffectJournal
from backend.agent.security import revalidate_path_containment, resolve_canonical_path


class QuarantineError(RuntimeError):
    pass


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory(path: Path) -> tuple[list[dict[str, Any]], int]:
    if path.is_symlink():
        raise QuarantineError("Symlink/reparse targets cannot be quarantined recursively.")
    items: list[dict[str, Any]] = []
    single_file = path.is_file()
    files = [path] if single_file else [item for item in path.rglob("*") if item.is_file()]
    total = 0
    for item in files:
        if item.is_symlink():
            raise QuarantineError("Symlink/reparse targets cannot be quarantined recursively.")
        size = item.stat().st_size
        total += size
        relative = "." if single_file else str(item.relative_to(path))
        items.append({"path": relative, "size": size, "sha256": _file_hash(item)})
    return items, total


class QuarantineManager:
    def __init__(self, root: str | Path, journal: EffectJournal):
        self.root = Path(root)
        self.journal = journal
        self.root.mkdir(parents=True, exist_ok=True)

    def quarantine(
        self, source: str | Path, *, task_id: str, approval_id: str | None = None,
        run_id: str | None = None, tool_call_id: str | None = None,
        canonical_args_hash: str | None = None, idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        canonical = Path(resolve_canonical_path(source))
        if not canonical.exists():
            raise QuarantineError("Target does not exist.")
        if canonical == canonical.parent or canonical in {self.root, self.root.parent}:
            raise QuarantineError("Refusing to quarantine a protected root.")
        inventory, total = _inventory(canonical)
        effect_id = self.journal.prepare(
            task_id=task_id, tool_name="quarantine_path", effect_class="reversible",
            run_id=run_id, approval_id=approval_id, manifest_hash=canonical_args_hash,
        )
        entry = self.root / effect_id
        payload = entry / "payload"
        entry.mkdir(parents=True, exist_ok=False)
        metadata = {"effect_id": effect_id, "source": str(canonical), "items": inventory, "bytes": total, "kind": "directory" if canonical.is_dir() else "file"}
        (entry / "metadata.json").write_text(json.dumps(metadata, sort_keys=True, indent=2), encoding="utf-8")
        self.journal.add_item(
            effect_id, ordinal=0, operation="quarantine", source_path=str(canonical),
            target_path=str(payload), metadata={
                "bytes": total, "items": len(inventory), "tool_call_id": tool_call_id,
                "canonical_args_hash": canonical_args_hash, "idempotency_key": idempotency_key,
            },
        )
        try:
            if canonical.drive.lower() == payload.drive.lower():
                os.replace(canonical, payload)
            else:
                if canonical.is_dir():
                    shutil.copytree(canonical, payload, symlinks=True)
                else:
                    shutil.copy2(canonical, payload)
                copied, copied_total = _inventory(payload)
                if copied != inventory or copied_total != total:
                    raise QuarantineError("Cross-volume quarantine verification failed.")
                if canonical.is_dir():
                    shutil.rmtree(canonical)
                else:
                    canonical.unlink()
            self.journal.transition(effect_id, "APPLIED", {"payload": str(payload)})
            verified, verified_total = _inventory(payload)
            if verified != inventory or verified_total != total:
                raise QuarantineError("Quarantine payload verification failed.")
            self.journal.transition(effect_id, "VERIFIED", {"sha256_verified": True})
            self.journal.transition(effect_id, "COMMITTED", {"restorable": True})
            return metadata
        except Exception as exc:
            self.journal.transition(effect_id, "NEEDS_ATTENTION", {"error": str(exc)}, error_code="QUARANTINE_FAILED", error_detail=str(exc))
            raise

    def restore(self, effect_id: str, *, authorized_roots: Sequence[str | Path]) -> str:
        if not authorized_roots:
            raise QuarantineError("Restore requires an explicit authorized destination scope.")
        record = self.journal.get(effect_id)
        if not record or not self.journal.undo_available(effect_id):
            raise QuarantineError("Effect is not available for restore.")
        entry = self.root / effect_id
        metadata = json.loads((entry / "metadata.json").read_text(encoding="utf-8"))
        payload = entry / "payload"
        try:
            destination = Path(revalidate_path_containment(metadata["source"], authorized_roots))
        except Exception as exc:
            raise QuarantineError("Restore destination is outside the currently authorized scope.") from exc
        if destination.exists():
            raise QuarantineError("Restore destination already exists; refusing to overwrite.")
        current, current_total = _inventory(payload)
        if current != metadata["items"] or current_total != metadata["bytes"]:
            raise QuarantineError("Quarantine payload was modified; restore refused.")
        self.journal.transition(effect_id, "ROLLBACK_REQUESTED", {"destination": str(destination)})
        staging = destination.parent / f".{destination.name}.datapilot-restore-{effect_id}"
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            same_volume = canonical_volume(payload) == canonical_volume(destination)
            if same_volume:
                os.replace(payload, destination)
            else:
                if staging.exists():
                    raise QuarantineError("A prior restore staging path still exists; manual review is required.")
                if payload.is_dir():
                    shutil.copytree(payload, staging, symlinks=True)
                else:
                    shutil.copy2(payload, staging)
                copied, copied_total = _inventory(staging)
                if copied != metadata["items"] or copied_total != metadata["bytes"]:
                    raise QuarantineError("Cross-volume restore verification failed.")
                os.replace(staging, destination)
                if payload.is_dir():
                    shutil.rmtree(payload)
                else:
                    payload.unlink()
            self.journal.transition(effect_id, "ROLLED_BACK", {"destination": str(destination)})
            return str(destination)
        except Exception as exc:
            if staging.exists() and not destination.exists():
                if staging.is_dir():
                    shutil.rmtree(staging, ignore_errors=True)
                else:
                    staging.unlink(missing_ok=True)
            self.journal.transition(
                effect_id,
                "ROLLBACK_FAILED",
                {"destination": str(destination), "error": str(exc)},
                error_code="RESTORE_FAILED",
                error_detail=str(exc),
            )
            raise

    def purge(self, effect_id: str, *, destructive_approved: bool) -> None:
        if not destructive_approved:
            raise QuarantineError("Permanent purge requires separate destructive approval.")
        entry = self.root / effect_id
        if entry.parent.resolve() != self.root.resolve() or not entry.is_dir():
            raise QuarantineError("Unknown quarantine entry.")
        shutil.rmtree(entry)


def canonical_volume(path: Path) -> str:
    """Return a stable volume key without resolving a not-yet-created path."""
    anchor = path.anchor or os.path.splitdrive(str(path))[0]
    return os.path.normcase(anchor)
