"""Durable SQLite journal for local and external side effects."""

from __future__ import annotations

import json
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
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        return bool(record and record["state"] == "COMMITTED" and record["effect_class"] == "reversible")

    def recover(self) -> list[dict[str, str]]:
        """Fail closed: unresolved mutations are surfaced, never silently replayed."""
        recovered: list[dict[str, str]] = []
        with self._connect() as conn:
            rows = conn.execute("SELECT effect_id,state FROM effects WHERE state NOT IN ('COMMITTED','ROLLED_BACK','ROLLBACK_FAILED','NEEDS_ATTENTION','ABANDONED')").fetchall()
        for row in rows:
            self.transition(row["effect_id"], "NEEDS_ATTENTION", {"reason": "startup_recovery_requires_filesystem_verification"})
            recovered.append({"effect_id": row["effect_id"], "state": "NEEDS_ATTENTION"})
        return recovered
