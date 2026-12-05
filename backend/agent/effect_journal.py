"""Durable SQLite journal for local and external side effects."""

from __future__ import annotations

import json
import hashlib
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

TERMINAL_STATES = {"COMMITTED", "ROLLED_BACK", "ROLLBACK_FAILED", "NEEDS_ATTENTION", "ABANDONED"}
ALLOWED_TRANSITIONS = {
    None: {"PREPARED"},
    "PREPARED": {"APPLIED", "ABANDONED", "NEEDS_ATTENTION"},
    "APPLIED": {"VERIFIED", "NEEDS_ATTENTION"},
    "VERIFIED": {"COMMITTED", "NEEDS_ATTENTION"},
    "COMMITTED": {"ROLLBACK_REQUESTED"},
    "ROLLBACK_REQUESTED": {"ROLLED_BACK", "ROLLBACK_FAILED"},
    "ROLLBACK_FAILED": {"ROLLBACK_REQUESTED"},
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _file_hash(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class EffectJournalError(RuntimeError):
    pass


class EffectJournal:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _initialize(self) -> None:
        migration = Path(__file__).parents[1] / "persistence" / "migrations" / "003_effect_journal.sql"
        with self._connect() as conn:
            conn.executescript(migration.read_text(encoding="utf-8"))
            required = {"effects", "effect_items", "effect_transitions"}
            actual = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not required <= actual:
                raise EffectJournalError("Effect journal schema initialization failed.")

    def prepare(
        self,
        *,
        task_id: str,
        tool_name: str,
        effect_class: str,
        run_id: str | None = None,
        approval_id: str | None = None,
        manifest_hash: str | None = None,
        compensation_id: str | None = None,
        effect_id: str | None = None,
    ) -> str:
        if effect_class not in {"reversible", "compensatable", "non_reversible"}:
            raise EffectJournalError("Invalid effect class.")
        if effect_class == "compensatable" and not compensation_id:
            raise EffectJournalError("Compensatable effects require a concrete compensator.")
        effect_id = effect_id or f"eff_{uuid.uuid4().hex}"
        stamp = _now()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO effects(effect_id,run_id,task_id,tool_name,manifest_hash,effect_class,state,approval_id,compensation_id,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (effect_id, run_id, task_id, tool_name, manifest_hash, effect_class, "PREPARED", approval_id, compensation_id, stamp, stamp),
            )
            conn.execute(
                "INSERT INTO effect_transitions(effect_id,from_state,to_state,recorded_at,evidence_json) VALUES(?,?,?,?,?)",
                (effect_id, None, "PREPARED", stamp, "{}"),
            )
        return effect_id

    def add_item(self, effect_id: str, *, ordinal: int, operation: str, source_path: str | None = None, target_path: str | None = None, before_hash: str | None = None, metadata: dict[str, Any] | None = None) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO effect_items(effect_id,ordinal,operation,source_path,target_path,before_hash,metadata_json) VALUES(?,?,?,?,?,?,?)",
                (effect_id, ordinal, operation, source_path, target_path, before_hash, json.dumps(metadata or {}, sort_keys=True)),
            )

    def update_item(
        self,
        effect_id: str,
        ordinal: int,
        *,
        after_hash: str | None = None,
        blob_hash: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Persist verification data for an already prepared effect item."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT metadata_json FROM effect_items WHERE effect_id=? AND ordinal=?",
                (effect_id, ordinal),
            ).fetchone()
            if not row:
                raise EffectJournalError("Unknown effect item.")
            merged = json.loads(row["metadata_json"] or "{}")
            merged.update(metadata or {})
            conn.execute(
                "UPDATE effect_items SET after_hash=COALESCE(?,after_hash),blob_hash=COALESCE(?,blob_hash),metadata_json=? WHERE effect_id=? AND ordinal=?",
                (after_hash, blob_hash, json.dumps(merged, sort_keys=True), effect_id, ordinal),
            )

    def list_for_run(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT effect_id FROM effects WHERE run_id=? ORDER BY created_at",
                (str(run_id),),
            ).fetchall()
        return [record for row in rows if (record := self.get(row["effect_id"])) is not None]

    def blob_reference_count(self, blob_hash: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS count FROM effect_items WHERE blob_hash=?",
                (blob_hash,),
            ).fetchone()
        return int(row["count"] if row else 0)

    def transition(self, effect_id: str, to_state: str, evidence: dict[str, Any] | None = None, *, error_code: str | None = None, error_detail: str | None = None) -> None:
        stamp = _now()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT state FROM effects WHERE effect_id=?", (effect_id,)).fetchone()
            if not row:
                raise EffectJournalError("Unknown effect id.")
            current = row["state"]
            if to_state == current:
                return
            if to_state not in ALLOWED_TRANSITIONS.get(current, set()):
                raise EffectJournalError(f"Invalid effect transition: {current} -> {to_state}")
            conn.execute(
                "UPDATE effects SET state=?,updated_at=?,error_code=?,error_detail=? WHERE effect_id=?",
                (to_state, stamp, error_code, error_detail, effect_id),
            )
            conn.execute(
                "INSERT INTO effect_transitions(effect_id,from_state,to_state,recorded_at,evidence_json) VALUES(?,?,?,?,?)",
                (effect_id, current, to_state, stamp, json.dumps(evidence or {}, sort_keys=True)),
            )

    def get(self, effect_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM effects WHERE effect_id=?", (effect_id,)).fetchone()
            if not row:
                return None
            result = dict(row)
            result["items"] = [dict(item) for item in conn.execute("SELECT * FROM effect_items WHERE effect_id=? ORDER BY ordinal", (effect_id,))]
            return result

    def undo_available(self, effect_id: str) -> bool:
        record = self.get(effect_id)
        return bool(
            record
            and record["state"] in {"COMMITTED", "ROLLBACK_FAILED"}
            and record["effect_class"] == "reversible"
        )

    def recover(self) -> list[dict[str, str]]:
        """Reconcile durable quarantine effects without replaying a mutation."""
        recovered: list[dict[str, str]] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT effect_id,state,tool_name FROM effects "
                "WHERE state NOT IN ('COMMITTED','ROLLED_BACK','ROLLBACK_FAILED','NEEDS_ATTENTION','ABANDONED')"
            ).fetchall()
        for row in rows:
            effect_id, state = row["effect_id"], row["state"]
            if row["tool_name"] == "quarantine_path":
                record = self.get(effect_id) or {}
                item = next(iter(record.get("items") or []), None)
                source = Path(item["source_path"]) if item and item.get("source_path") else None
                payload = Path(item["target_path"]) if item and item.get("target_path") else None
                source_exists = bool(source and source.exists())
                payload_exists = bool(payload and payload.exists())
                if state == "PREPARED" and source_exists and not payload_exists:
                    self.transition(effect_id, "ABANDONED", {"reason": "mutation_not_started"})
                    recovered.append({"effect_id": effect_id, "state": "ABANDONED"})
                    continue
                if state in {"PREPARED", "APPLIED", "VERIFIED"} and payload_exists and not source_exists:
                    try:
                        from backend.agent.quarantine import _inventory
                        metadata = json.loads((payload.parent / "metadata.json").read_text(encoding="utf-8"))
                        inventory, total = _inventory(payload)
                        if inventory != metadata["items"] or total != metadata["bytes"]:
                            raise ValueError("quarantine inventory mismatch")
                        if state == "PREPARED":
                            self.transition(effect_id, "APPLIED", {"startup_recovered": True})
                            state = "APPLIED"
                        if state == "APPLIED":
                            self.transition(effect_id, "VERIFIED", {"startup_recovered": True})
                        self.transition(effect_id, "COMMITTED", {"startup_recovered": True, "restorable": True})
                        recovered.append({"effect_id": effect_id, "state": "COMMITTED"})
                        continue
                    except Exception as exc:
                        self.transition(
                            effect_id,
                            "NEEDS_ATTENTION",
                            {"reason": "quarantine_verification_failed", "error": str(exc)},
                        )
                        recovered.append({"effect_id": effect_id, "state": "NEEDS_ATTENTION"})
                        continue
                if state == "ROLLBACK_REQUESTED" and source_exists and not payload_exists:
                    self.transition(effect_id, "ROLLED_BACK", {"startup_recovered": True})
                    recovered.append({"effect_id": effect_id, "state": "ROLLED_BACK"})
                    continue
                if state == "ROLLBACK_REQUESTED" and payload_exists and not source_exists:
                    self.transition(
                        effect_id,
                        "ROLLBACK_FAILED",
                        {"reason": "restore_not_completed", "retry_available": True},
                    )
                    recovered.append({"effect_id": effect_id, "state": "ROLLBACK_FAILED"})
                    continue
            if str(row["tool_name"]).startswith("file_"):
                record = self.get(effect_id) or {}
                item = next(iter(record.get("items") or []), None)
                if item:
                    operation = item["operation"]
                    source = Path(item["source_path"])
                    target = Path(item["target_path"]) if item.get("target_path") else None
                    current = target if operation == "move" else source
                    current_hash = _file_hash(current) if current else None
                    before_hash = item.get("before_hash")
                    after_hash = item.get("after_hash")
                    mutation_not_started = (
                        (operation == "create" and not source.exists())
                        or (operation in {"edit", "patch", "overwrite"} and current_hash == before_hash)
                        or (operation == "move" and source.is_file() and not (target and target.exists()) and _file_hash(source) == before_hash)
                    )
                    if state == "PREPARED" and mutation_not_started:
                        self.transition(effect_id, "ABANDONED", {"reason": "mutation_not_started"})
                        recovered.append({"effect_id": effect_id, "state": "ABANDONED"})
                        continue
                    if state in {"APPLIED", "VERIFIED"} and after_hash and current_hash == after_hash:
                        if state == "APPLIED":
                            self.transition(effect_id, "VERIFIED", {"startup_recovered": True})
                        self.transition(effect_id, "COMMITTED", {"startup_recovered": True, "undo_available": True})
                        recovered.append({"effect_id": effect_id, "state": "COMMITTED"})
                        continue
                    if state == "ROLLBACK_REQUESTED":
                        rolled_back = (
                            (operation == "create" and not source.exists())
                            or (operation in {"edit", "patch", "overwrite"} and _file_hash(source) == before_hash)
                            or (operation == "move" and source.is_file() and not (target and target.exists()) and _file_hash(source) == before_hash)
                        )
                        self.transition(
                            effect_id,
                            "ROLLED_BACK" if rolled_back else "ROLLBACK_FAILED",
                            {"startup_recovered": True, "verified": rolled_back},
                        )
                        recovered.append({"effect_id": effect_id, "state": "ROLLED_BACK" if rolled_back else "ROLLBACK_FAILED"})
                        continue
            self.transition(effect_id, "NEEDS_ATTENTION", {"reason": "startup_recovery_requires_filesystem_verification"})
            recovered.append({"effect_id": effect_id, "state": "NEEDS_ATTENTION"})
        return recovered
