"""Transactional state for durable Plan/Act investigations."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


class InvestigationStoreError(RuntimeError):
    """Base error for durable investigation state."""


class VersionConflict(InvestigationStoreError):
    """Raised when an optimistic version no longer matches."""


class ApprovalUnavailable(InvestigationStoreError):
    """Raised when an approval is missing, expired, or already consumed."""


class Phase16MigrationError(InvestigationStoreError):
    """Raised when legacy workflow data cannot be migrated safely."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise InvestigationStoreError(f"Value is not JSON serializable: {exc}") from exc


def _decode(value: str | None) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise InvestigationStoreError("Stored JSON is corrupt") from exc


def _identifier(value: str | None, prefix: str) -> str:
    if value is None:
        return f"{prefix}_{uuid.uuid4().hex}"
    if not isinstance(value, str) or not value.strip() or len(value) > 255:
        raise InvestigationStoreError(f"Invalid {prefix} identifier")
    return value


class InvestigationStore:
    """SQLite-backed source of truth for resumable agent work."""

    SCHEMA_VERSION = 2
    LIFECYCLE_SCHEMA_VERSION = "investigation.lifecycle.v1"

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._migration_dir = Path(__file__).with_name("migrations")
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        try:
            connection = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 10000")
            return connection
        except sqlite3.DatabaseError as exc:
            raise InvestigationStoreError(f"Cannot open investigation database: {exc}") from exc

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield connection
            connection.commit()
        except sqlite3.DatabaseError as exc:
            connection.rollback()
            raise InvestigationStoreError(f"Investigation database operation failed: {exc}") from exc
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._transaction(write=True) as connection:
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > self.SCHEMA_VERSION:
                raise InvestigationStoreError(
                    f"Database schema {version} is newer than supported {self.SCHEMA_VERSION}"
                )
            for target_version in range(version + 1, self.SCHEMA_VERSION + 1):
                migration_path = self._migration_dir / f"{target_version:03d}_{'investigation_store' if target_version == 1 else 'investigation_lifecycle'}.sql"
                if not migration_path.is_file():
                    raise InvestigationStoreError(f"Missing migration: {migration_path}")
                script = migration_path.read_text(encoding="utf-8")
                for statement in (part.strip() for part in script.split(";")):
                    if statement:
                        connection.execute(statement)
                connection.execute(f"PRAGMA user_version = {target_version}")
            check = connection.execute("PRAGMA quick_check").fetchone()[0]
            if check != "ok":
                raise InvestigationStoreError(f"Database integrity check failed: {check}")

    @staticmethod
    def _lifecycle_snapshot_record(row: sqlite3.Row) -> dict[str, Any]:
        payload = _decode(row["payload_json"])
        if not isinstance(payload, dict):
            raise InvestigationStoreError("Stored lifecycle state must be a JSON object")
        encoded = _json(payload)
        state_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(state_hash, row["state_hash"]):
            raise InvestigationStoreError("Stored lifecycle state hash does not match its payload")
        if (
            row["schema_version"] != InvestigationStore.LIFECYCLE_SCHEMA_VERSION
            or payload.get("schema_version") != row["schema_version"]
        ):
            raise InvestigationStoreError("Stored lifecycle state has an unsupported schema version")
        return {
            "id": row["id"],
            "investigation_id": row["investigation_id"],
            "revision": int(row["revision"]),
            "schema_version": row["schema_version"],
            "state_hash": row["state_hash"],
            "payload": payload,
            "idempotency_key": row["idempotency_key"],
            "created_at": row["created_at"],
        }

    @staticmethod
    def _lifecycle_transition_record(row: sqlite3.Row) -> dict[str, Any]:
        node_ids = _decode(row["invalidated_node_ids_json"])
        evidence_ids = _decode(row["invalidated_evidence_ids_json"])
        if not isinstance(node_ids, list) or not all(isinstance(item, str) for item in node_ids):
            raise InvestigationStoreError("Stored invalidated node IDs are corrupt")
        if not isinstance(evidence_ids, list) or not all(isinstance(item, str) for item in evidence_ids):
            raise InvestigationStoreError("Stored invalidated evidence IDs are corrupt")
        return {
            "id": row["id"],
            "investigation_id": row["investigation_id"],
            "from_revision": int(row["from_revision"]),
            "to_revision": int(row["to_revision"]),
            "from_stage": row["from_stage"],
            "to_stage": row["to_stage"],
            "reason": row["reason"],
            "invalidated_node_ids": node_ids,
            "invalidated_evidence_ids": evidence_ids,
            "idempotency_key": row["idempotency_key"],
            "created_at": row["created_at"],
        }

    def append_investigation_state(
        self,
        investigation_id: str,
        payload: Mapping[str, Any],
        *,
        expected_revision: int,
        idempotency_key: str,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvestigationStoreError("Lifecycle state payload must be a JSON object")
        state = dict(payload)
        if state.get("schema_version") != self.LIFECYCLE_SCHEMA_VERSION:
            raise InvestigationStoreError(
                f"Lifecycle state schema_version must be {self.LIFECYCLE_SCHEMA_VERSION}"
            )
        encoded = _json(state)
        state_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        with self._transaction(write=True) as connection:
            duplicate = connection.execute(
                "SELECT * FROM investigation_state_versions WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if duplicate is not None:
                if duplicate["investigation_id"] != investigation_id or not hmac.compare_digest(
                    duplicate["state_hash"], state_hash
                ):
                    raise InvestigationStoreError("Lifecycle idempotency key conflicts with another state")
                return self._lifecycle_snapshot_record(duplicate)
            exists = connection.execute(
                "SELECT 1 FROM investigations WHERE investigation_id = ?", (investigation_id,)
            ).fetchone()
            if exists is None:
                raise InvestigationStoreError("Investigation does not exist")
            current = connection.execute(
                "SELECT COALESCE(MAX(revision), 0) FROM investigation_state_versions WHERE investigation_id = ?",
                (investigation_id,),
            ).fetchone()[0]
            if int(current) != expected_revision:
                raise VersionConflict("Investigation lifecycle revision changed")
            revision = expected_revision + 1
            record_id = _identifier(None, "state")
            created_at = _now()
            connection.execute(
                "INSERT INTO investigation_state_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record_id,
                    investigation_id,
                    revision,
                    self.LIFECYCLE_SCHEMA_VERSION,
                    state_hash,
                    encoded,
                    idempotency_key,
                    created_at,
                ),
            )
            row = connection.execute(
                "SELECT * FROM investigation_state_versions WHERE id = ?", (record_id,)
            ).fetchone()
        return self._lifecycle_snapshot_record(row)

    def get_investigation_state(
        self, investigation_id: str, revision: int | None = None
    ) -> dict[str, Any] | None:
        with self._transaction() as connection:
            if revision is None:
                row = connection.execute(
                    "SELECT * FROM investigation_state_versions WHERE investigation_id = ? "
                    "ORDER BY revision DESC LIMIT 1",
                    (investigation_id,),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM investigation_state_versions WHERE investigation_id = ? AND revision = ?",
                    (investigation_id, revision),
                ).fetchone()
        return None if row is None else self._lifecycle_snapshot_record(row)

    def transition_investigation_state(
        self,
        investigation_id: str,
        *,
        from_revision: int,
        to_revision: int,
        from_stage: str,
        to_stage: str,
        reason: str,
        invalidated_node_ids: Sequence[str],
        invalidated_evidence_ids: Sequence[str],
        idempotency_key: str,
    ) -> dict[str, Any]:
        if to_revision != from_revision + 1:
            raise InvestigationStoreError("Lifecycle transitions must connect consecutive revisions")
        if not all(isinstance(value, str) and value for value in (from_stage, to_stage, reason)):
            raise InvestigationStoreError("Lifecycle transition stages and reason are required")
        nodes = list(invalidated_node_ids)
        evidence = list(invalidated_evidence_ids)
        if not all(isinstance(value, str) and value for value in nodes + evidence):
            raise InvestigationStoreError("Invalidation IDs must be non-empty strings")
        nodes_json = _json(nodes)
        evidence_json = _json(evidence)
        with self._transaction(write=True) as connection:
            duplicate = connection.execute(
                "SELECT * FROM investigation_transitions WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if duplicate is not None:
                expected = (
                    duplicate["investigation_id"] == investigation_id
                    and int(duplicate["from_revision"]) == from_revision
                    and int(duplicate["to_revision"]) == to_revision
                    and duplicate["from_stage"] == from_stage
                    and duplicate["to_stage"] == to_stage
                    and duplicate["reason"] == reason
                    and duplicate["invalidated_node_ids_json"] == nodes_json
                    and duplicate["invalidated_evidence_ids_json"] == evidence_json
                )
                if not expected:
                    raise InvestigationStoreError("Transition idempotency key conflicts with another transition")
                return self._lifecycle_transition_record(duplicate)
            revisions = connection.execute(
                "SELECT revision FROM investigation_state_versions "
                "WHERE investigation_id = ? AND revision IN (?, ?)",
                (investigation_id, from_revision, to_revision),
            ).fetchall()
            if {int(row["revision"]) for row in revisions} != {from_revision, to_revision}:
                raise InvestigationStoreError("Transition revisions do not exist in this investigation")
            record_id = _identifier(None, "transition")
            created_at = _now()
            connection.execute(
                "INSERT INTO investigation_transitions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record_id,
                    investigation_id,
                    from_revision,
                    to_revision,
                    from_stage,
                    to_stage,
                    reason,
                    nodes_json,
                    evidence_json,
                    idempotency_key,
                    created_at,
                ),
            )
            row = connection.execute(
                "SELECT * FROM investigation_transitions WHERE id = ?", (record_id,)
            ).fetchone()
        return self._lifecycle_transition_record(row)

    def list_investigation_transitions(self, investigation_id: str) -> list[dict[str, Any]]:
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT * FROM investigation_transitions WHERE investigation_id = ? "
                "ORDER BY from_revision, to_revision",
                (investigation_id,),
            ).fetchall()
        return [self._lifecycle_transition_record(row) for row in rows]

    def commit_investigation_transition(
        self,
        investigation_id: str,
        payload: Mapping[str, Any],
        *,
        expected_revision: int,
        from_stage: str,
        to_stage: str,
        reason: str,
        invalidated_node_ids: Sequence[str],
        invalidated_evidence_ids: Sequence[str],
        idempotency_key: str,
    ) -> dict[str, dict[str, Any]]:
        """Atomically append the next lifecycle snapshot and its transition."""
        if not isinstance(payload, Mapping):
            raise InvestigationStoreError("Lifecycle state payload must be a JSON object")
        state = dict(payload)
        if state.get("schema_version") != self.LIFECYCLE_SCHEMA_VERSION:
            raise InvestigationStoreError(
                f"Lifecycle state schema_version must be {self.LIFECYCLE_SCHEMA_VERSION}"
            )
        if expected_revision < 1:
            raise InvestigationStoreError("A lifecycle transition requires an existing state revision")
        if not all(isinstance(value, str) and value for value in (from_stage, to_stage, reason)):
            raise InvestigationStoreError("Lifecycle transition stages and reason are required")
        if state.get("current_stage") != to_stage:
            raise InvestigationStoreError("Transition destination stage does not match the new state")
        nodes = list(invalidated_node_ids)
        evidence = list(invalidated_evidence_ids)
        if not all(isinstance(value, str) and value for value in nodes + evidence):
            raise InvestigationStoreError("Invalidation IDs must be non-empty strings")

        encoded = _json(state)
        state_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        nodes_json = _json(nodes)
        evidence_json = _json(evidence)
        state_key = f"{idempotency_key}:state"
        next_revision = expected_revision + 1
        with self._transaction(write=True) as connection:
            duplicate_transition = connection.execute(
                "SELECT * FROM investigation_transitions WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if duplicate_transition is not None:
                duplicate_state = connection.execute(
                    "SELECT * FROM investigation_state_versions WHERE idempotency_key = ?", (state_key,)
                ).fetchone()
                if duplicate_state is None:
                    raise InvestigationStoreError("Committed transition is missing its lifecycle state")
                matches = (
                    duplicate_transition["investigation_id"] == investigation_id
                    and int(duplicate_transition["from_revision"]) == expected_revision
                    and int(duplicate_transition["to_revision"]) == next_revision
                    and duplicate_transition["from_stage"] == from_stage
                    and duplicate_transition["to_stage"] == to_stage
                    and duplicate_transition["reason"] == reason
                    and duplicate_transition["invalidated_node_ids_json"] == nodes_json
                    and duplicate_transition["invalidated_evidence_ids_json"] == evidence_json
                    and duplicate_state["investigation_id"] == investigation_id
                    and hmac.compare_digest(duplicate_state["state_hash"], state_hash)
                )
                if not matches:
                    raise InvestigationStoreError("Lifecycle commit idempotency key conflicts")
                return {
                    "state": self._lifecycle_snapshot_record(duplicate_state),
                    "transition": self._lifecycle_transition_record(duplicate_transition),
                }

            previous = connection.execute(
                "SELECT * FROM investigation_state_versions WHERE investigation_id = ? AND revision = ?",
                (investigation_id, expected_revision),
            ).fetchone()
            latest = connection.execute(
                "SELECT COALESCE(MAX(revision), 0) FROM investigation_state_versions WHERE investigation_id = ?",
                (investigation_id,),
            ).fetchone()[0]
            if previous is None or int(latest) != expected_revision:
                raise VersionConflict("Investigation lifecycle revision changed")
            previous_payload = self._lifecycle_snapshot_record(previous)["payload"]
            if previous_payload.get("current_stage") != from_stage:
                raise InvestigationStoreError("Transition source stage does not match the persisted state")

            state_id = _identifier(None, "state")
            state_created_at = _now()
            connection.execute(
                "INSERT INTO investigation_state_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    state_id,
                    investigation_id,
                    next_revision,
                    self.LIFECYCLE_SCHEMA_VERSION,
                    state_hash,
                    encoded,
                    state_key,
                    state_created_at,
                ),
            )
            transition_id = _identifier(None, "transition")
            transition_created_at = _now()
            connection.execute(
                "INSERT INTO investigation_transitions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    transition_id,
                    investigation_id,
                    expected_revision,
                    next_revision,
                    from_stage,
                    to_stage,
                    reason,
                    nodes_json,
                    evidence_json,
                    idempotency_key,
                    transition_created_at,
                ),
            )
            state_row = connection.execute(
                "SELECT * FROM investigation_state_versions WHERE id = ?", (state_id,)
            ).fetchone()
            transition_row = connection.execute(
                "SELECT * FROM investigation_transitions WHERE id = ?", (transition_id,)
            ).fetchone()
        return {
            "state": self._lifecycle_snapshot_record(state_row),
            "transition": self._lifecycle_transition_record(transition_row),
        }

    def create_investigation(
        self,
        spec: Mapping[str, Any],
        *,
        idempotency_key: str,
        investigation_id: str | None = None,
        status: str = "draft",
    ) -> str:
        investigation_id = _identifier(investigation_id, "inv")
        encoded = _json(dict(spec))
        timestamp = _now()
        with self._transaction(write=True) as connection:
            existing = connection.execute(
                "SELECT investigation_id FROM investigations WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing:
                return str(existing[0])
            connection.execute(
                "INSERT INTO investigations VALUES (?, ?, ?, 0, ?, ?, ?)",
                (investigation_id, encoded, status, idempotency_key, timestamp, timestamp),
            )
        return investigation_id

    def append_plan_version(
        self,
        investigation_id: str,
        plan: Mapping[str, Any],
        *,
        expected_version: int,
        idempotency_key: str,
    ) -> int:
        encoded = _json(dict(plan))
        content_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        steps = plan.get("steps", [])
        if not isinstance(steps, list):
            raise InvestigationStoreError("plan.steps must be a list")
        with self._transaction(write=True) as connection:
            duplicate = connection.execute(
                "SELECT version FROM plan_versions WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if duplicate:
                return int(duplicate[0])
            next_version = expected_version + 1
            changed = connection.execute(
                "UPDATE investigations SET version = ?, updated_at = ? "
                "WHERE investigation_id = ? AND version = ?",
                (next_version, _now(), investigation_id, expected_version),
            ).rowcount
            if changed != 1:
                raise VersionConflict("Investigation version changed or does not exist")
            connection.execute(
                "INSERT INTO plan_versions VALUES (?, ?, ?, ?, ?, ?)",
                (investigation_id, next_version, encoded, content_hash, idempotency_key, _now()),
            )
            step_ids: set[str] = set()
            for index, step in enumerate(steps):
                if not isinstance(step, Mapping):
                    raise InvestigationStoreError("Every plan step must be an object")
                step_id = str(step.get("step_id") or step.get("id") or index + 1)
                if step_id in step_ids:
                    raise InvestigationStoreError(f"Duplicate plan step: {step_id}")
                step_ids.add(step_id)
                connection.execute(
                    "INSERT INTO plan_steps VALUES (?, ?, ?, ?)",
                    (investigation_id, next_version, step_id, _json(dict(step))),
                )
            for index, step in enumerate(steps):
                step_id = str(step.get("step_id") or step.get("id") or index + 1)
                dependencies = step.get("depends_on", [])
                if not isinstance(dependencies, list):
                    raise InvestigationStoreError("step.depends_on must be a list")
                for dependency in dependencies:
                    dependency_id = str(dependency)
                    if dependency_id not in step_ids:
                        raise InvestigationStoreError(f"Unknown step dependency: {dependency_id}")
                    connection.execute(
                        "INSERT INTO step_dependencies VALUES (?, ?, ?, ?)",
                        (investigation_id, next_version, step_id, dependency_id),
                    )
        return next_version

    def get_plan_version(self, investigation_id: str, version: int) -> dict[str, Any] | None:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT plan_json, content_hash, created_at FROM plan_versions "
                "WHERE investigation_id = ? AND version = ?",
                (investigation_id, version),
            ).fetchone()
        if row is None:
            return None
        return {
            "investigation_id": investigation_id,
            "version": version,
            "plan": _decode(row["plan_json"]),
            "content_hash": row["content_hash"],
            "created_at": row["created_at"],
        }

    def create_task_run(
        self,
        investigation_id: str,
        plan_version: int,
        *,
        idempotency_key: str,
        task_id: str | None = None,
        status: str = "pending",
    ) -> str:
        task_id = _identifier(task_id, "task")
        timestamp = _now()
        with self._transaction(write=True) as connection:
            existing = connection.execute(
                "SELECT task_id FROM task_runs WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing:
                return str(existing[0])
            connection.execute(
                "INSERT INTO task_runs VALUES (?, ?, ?, ?, 0, NULL, ?, ?, ?)",
                (task_id, investigation_id, plan_version, status, idempotency_key, timestamp, timestamp),
            )
        return task_id

    def append_event(
        self,
        task_id: str,
        kind: str,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
        expected_version: int | None = None,
        task_status: str | None = None,
    ) -> int:
        with self._transaction(write=True) as connection:
            duplicate = connection.execute(
                "SELECT cursor FROM task_events WHERE task_id = ? AND idempotency_key = ?",
                (task_id, idempotency_key),
            ).fetchone()
            if duplicate:
                return int(duplicate[0])
            if expected_version is not None:
                changed = connection.execute(
                    "UPDATE task_runs SET version = version + 1, status = COALESCE(?, status), "
                    "updated_at = ? WHERE task_id = ? AND version = ?",
                    (task_status, _now(), task_id, expected_version),
                ).rowcount
                if changed != 1:
                    raise VersionConflict("Task version changed or does not exist")
            else:
                changed = connection.execute(
                    "UPDATE task_runs SET status = COALESCE(?, status), updated_at = ? WHERE task_id = ?",
                    (task_status, _now(), task_id),
                ).rowcount
                if changed != 1:
                    raise InvestigationStoreError("Task does not exist")
            cursor = connection.execute(
                "INSERT INTO task_events(task_id, kind, payload_json, idempotency_key, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (task_id, kind, _json(dict(payload)), idempotency_key, _now()),
            ).lastrowid
        return int(cursor)

    def list_events_after(self, task_id: str, cursor: int = 0) -> list[dict[str, Any]]:
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT cursor, kind, payload_json, created_at FROM task_events "
                "WHERE task_id = ? AND cursor > ? ORDER BY cursor",
                (task_id, cursor),
            ).fetchall()
        return [
            {"cursor": row["cursor"], "kind": row["kind"], "payload": _decode(row["payload_json"]), "created_at": row["created_at"]}
            for row in rows
        ]

    def record_grant(
        self,
        investigation_id: str,
        capability: str,
        scope: str,
        *,
        idempotency_key: str,
        grant_id: str | None = None,
        fingerprint: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        grant_id = _identifier(grant_id, "grant")
        with self._transaction(write=True) as connection:
            existing = connection.execute(
                "SELECT grant_id FROM source_grants WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing:
                return str(existing[0])
            connection.execute(
                "INSERT INTO source_grants VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                (grant_id, investigation_id, capability, scope, fingerprint, _json(dict(metadata or {})), idempotency_key, _now()),
            )
        return grant_id

    def record_approval(
        self,
        task_id: str,
        plan_version: int,
        tool_id: str,
        normalized_args_hash: str,
        grant_ids: Sequence[str],
        expires_at: str,
        *,
        idempotency_key: str,
        approval_id: str | None = None,
    ) -> str:
        approval_id = _identifier(approval_id, "approval")
        with self._transaction(write=True) as connection:
            existing = connection.execute(
                "SELECT approval_id FROM approvals WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing:
                return str(existing[0])
            connection.execute(
                "INSERT INTO approvals VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                (approval_id, task_id, plan_version, tool_id, normalized_args_hash, _json(sorted(set(grant_ids))), expires_at, idempotency_key, _now()),
            )
        return approval_id

    def consume_bound_approval(
        self,
        approval_id: str,
        *,
        task_id: str,
        plan_version: int,
        tool_id: str,
        normalized_args_hash: str,
        grant_ids: Sequence[str],
        now: str | None = None,
    ) -> dict[str, Any]:
        """Atomically validate and consume one exact persisted tool-call approval."""
        consumed_at = now or _now()
        with self._transaction(write=True) as connection:
            row = connection.execute("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)).fetchone()
            if row is None or row["consumed_at"] is not None or row["expires_at"] <= consumed_at:
                raise ApprovalUnavailable("Approval is missing, expired, or already consumed")
            expected_grants = sorted(set(grant_ids))
            stored_grants = _decode(row["grant_ids_json"])
            if (
                row["task_id"] != task_id
                or int(row["plan_version"]) != int(plan_version)
                or row["tool_id"] != tool_id
                or not hmac.compare_digest(row["normalized_args_hash"], normalized_args_hash)
                or stored_grants != expected_grants
            ):
                raise ApprovalUnavailable("Approval does not match this exact tool call")
            changed = connection.execute(
                "UPDATE approvals SET consumed_at = ? WHERE approval_id = ? AND consumed_at IS NULL",
                (consumed_at, approval_id),
            ).rowcount
            if changed != 1:
                raise ApprovalUnavailable("Approval was consumed concurrently")
        return {
            "approval_id": approval_id,
            "task_id": row["task_id"],
            "plan_version": row["plan_version"],
            "tool_id": row["tool_id"],
            "normalized_args_hash": row["normalized_args_hash"],
            "grant_ids": _decode(row["grant_ids_json"]),
            "consumed_at": consumed_at,
        }

    def consume_approval(
        self,
        approval_id: str,
        *,
        task_id: str | None = None,
        plan_version: int | None = None,
        tool_id: str | None = None,
        normalized_args_hash: str | None = None,
        grant_ids: Sequence[str] | None = None,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Compatibility entry point; supplied bindings are validated before consumption."""
        supplied = (task_id, plan_version, tool_id, normalized_args_hash, grant_ids)
        if any(value is not None for value in supplied):
            if any(value is None for value in supplied):
                raise ApprovalUnavailable("All approval binding fields are required")
            return self.consume_bound_approval(
                approval_id,
                task_id=task_id,
                plan_version=plan_version,
                tool_id=tool_id,
                normalized_args_hash=normalized_args_hash,
                grant_ids=grant_ids,
                now=now,
            )

        # Legacy callers can consume by opaque ID; new execution paths must use
        # consume_bound_approval so caller-controlled fields cannot be substituted.
        consumed_at = now or _now()
        with self._transaction(write=True) as connection:
            row = connection.execute("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)).fetchone()
            if row is None or row["consumed_at"] is not None or row["expires_at"] <= consumed_at:
                raise ApprovalUnavailable("Approval is missing, expired, or already consumed")
            changed = connection.execute(
                "UPDATE approvals SET consumed_at = ? WHERE approval_id = ? AND consumed_at IS NULL",
                (consumed_at, approval_id),
            ).rowcount
            if changed != 1:
                raise ApprovalUnavailable("Approval was consumed concurrently")
        return {
            "approval_id": approval_id,
            "task_id": row["task_id"],
            "plan_version": row["plan_version"],
            "tool_id": row["tool_id"],
            "normalized_args_hash": row["normalized_args_hash"],
            "grant_ids": _decode(row["grant_ids_json"]),
            "consumed_at": consumed_at,
        }

    def record_artifact(
        self,
        task_id: str,
        kind: str,
        uri: str,
        *,
        idempotency_key: str,
        artifact_id: str | None = None,
        fingerprint: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        artifact_id = _identifier(artifact_id, "artifact")
        with self._transaction(write=True) as connection:
            existing = connection.execute(
                "SELECT artifact_id FROM artifacts WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing:
                return str(existing[0])
            connection.execute(
                "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (artifact_id, task_id, kind, uri, fingerprint, _json(dict(metadata or {})), idempotency_key, _now()),
            )
        return artifact_id

    @staticmethod
    def _artifact_record(row: sqlite3.Row) -> dict[str, Any]:
        metadata = _decode(row["metadata_json"])
        if not isinstance(metadata, dict):
            raise InvestigationStoreError("Stored artifact metadata must be a JSON object")
        payload = None
        if metadata.get("schema_version") == "investigation.evidence.v1":
            payload = metadata.get("payload")
            if not isinstance(payload, dict):
                raise InvestigationStoreError("Stored evidence payload must be a JSON object")
            encoded = _json(payload)
            payload_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
            if (
                not isinstance(row["fingerprint"], str)
                or not isinstance(metadata.get("payload_hash"), str)
                or not hmac.compare_digest(payload_hash, row["fingerprint"])
                or not hmac.compare_digest(payload_hash, metadata["payload_hash"])
            ):
                raise InvestigationStoreError("Stored evidence hash does not match its payload")
        return {
            "artifact_id": row["artifact_id"],
            "task_id": row["task_id"],
            "kind": row["kind"],
            "uri": row["uri"],
            "fingerprint": row["fingerprint"],
            "metadata": metadata,
            "payload": payload,
            "idempotency_key": row["idempotency_key"],
            "created_at": row["created_at"],
        }

    def record_evidence_artifact(
        self,
        task_id: str,
        kind: str,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
        artifact_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvestigationStoreError("Evidence payload must be a JSON object")
        evidence = dict(payload)
        encoded = _json(evidence)
        payload_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        metadata = {
            "schema_version": "investigation.evidence.v1",
            "payload": evidence,
            "payload_hash": payload_hash,
        }
        artifact_id = _identifier(artifact_id, "artifact")
        with self._transaction(write=True) as connection:
            duplicate = connection.execute(
                "SELECT * FROM artifacts WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if duplicate is not None:
                if (
                    duplicate["task_id"] != task_id
                    or duplicate["kind"] != kind
                    or not isinstance(duplicate["fingerprint"], str)
                    or not hmac.compare_digest(duplicate["fingerprint"], payload_hash)
                ):
                    raise InvestigationStoreError("Evidence idempotency key conflicts with another artifact")
                return self._artifact_record(duplicate)
            created_at = _now()
            connection.execute(
                "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    artifact_id,
                    task_id,
                    kind,
                    f"sqlite://artifacts/{artifact_id}",
                    payload_hash,
                    _json(metadata),
                    idempotency_key,
                    created_at,
                ),
            )
            row = connection.execute(
                "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
        return self._artifact_record(row)

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
        return None if row is None else self._artifact_record(row)

    def get_evidence(self, artifact_id: str) -> dict[str, Any] | None:
        artifact = self.get_artifact(artifact_id)
        if artifact is None:
            return None
        if artifact["payload"] is None:
            raise InvestigationStoreError("Artifact is not a lifecycle evidence payload")
        return artifact

    def record_checkpoint(
        self,
        task_id: str,
        state: Mapping[str, Any],
        *,
        idempotency_key: str,
        checkpoint_id: str | None = None,
    ) -> str:
        checkpoint_id = _identifier(checkpoint_id, "checkpoint")
        with self._transaction(write=True) as connection:
            existing = connection.execute(
                "SELECT checkpoint_id FROM checkpoints WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing:
                return str(existing[0])
            connection.execute(
                "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?)",
                (checkpoint_id, task_id, _json(dict(state)), idempotency_key, _now()),
            )
        return checkpoint_id

    def update_task_status(self, task_id: str, status: str) -> None:
        with self._transaction(write=True) as connection:
            connection.execute(
                "UPDATE task_runs SET status = ?, updated_at = ? WHERE task_id = ?",
                (status, _now(), task_id),
            )

    def record_receipt(
        self,
        task_id: str,
        receipt: Mapping[str, Any] | str,
        *,
        idempotency_key: str,
        receipt_id: str | None = None,
    ) -> str:
        receipt_id = _identifier(receipt_id, "receipt")
        receipt_json = receipt if isinstance(receipt, str) else _json(dict(receipt))
        with self._transaction(write=True) as connection:
            existing = connection.execute(
                "SELECT receipt_id FROM receipts WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing:
                return str(existing[0])
            connection.execute(
                "INSERT INTO receipts VALUES (?, ?, ?, ?, ?)",
                (receipt_id, task_id, receipt_json, idempotency_key, _now()),
            )
        return receipt_id

    def get_receipt(self, receipt_id: str) -> dict[str, Any] | None:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM receipts WHERE receipt_id = ?", (receipt_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "receipt_id": row["receipt_id"],
            "task_id": row["task_id"],
            "receipt": _decode(row["receipt_json"]),
            "idempotency_key": row["idempotency_key"],
            "created_at": row["created_at"],
        }

    def list_receipts(self, task_id: str | None = None) -> list[dict[str, Any]]:
        with self._transaction() as connection:
            if task_id:
                rows = connection.execute(
                    "SELECT * FROM receipts WHERE task_id = ? ORDER BY created_at", (task_id,)
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM receipts ORDER BY created_at"
                ).fetchall()
        return [
            {
                "receipt_id": r["receipt_id"],
                "task_id": r["task_id"],
                "receipt": _decode(r["receipt_json"]),
                "idempotency_key": r["idempotency_key"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def list_investigations(self) -> list[dict[str, Any]]:
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT * FROM investigations ORDER BY created_at ASC"
            ).fetchall()
        return [
            {
                "investigation_id": r["investigation_id"],
                "spec": _decode(r["spec_json"]),
                "status": r["status"],
                "version": int(r["version"]),
                "idempotency_key": r["idempotency_key"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def resume_task(self, task_id: str) -> dict[str, Any] | None:
        with self._transaction() as connection:
            task = connection.execute("SELECT * FROM task_runs WHERE task_id = ?", (task_id,)).fetchone()
            if task is None:
                return None
            checkpoint = connection.execute(
                "SELECT checkpoint_id, state_json, created_at FROM checkpoints "
                "WHERE task_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            artifacts = connection.execute(
                "SELECT artifact_id, kind, uri, fingerprint, metadata_json, created_at "
                "FROM artifacts WHERE task_id = ? ORDER BY created_at",
                (task_id,),
            ).fetchall()
        return {
            "task_id": task_id,
            "investigation_id": task["investigation_id"],
            "plan_version": task["plan_version"],
            "status": task["status"],
            "version": task["version"],
            "error": _decode(task["error_json"]),
            "checkpoint": None if checkpoint is None else {
                "checkpoint_id": checkpoint["checkpoint_id"],
                "state": _decode(checkpoint["state_json"]),
                "created_at": checkpoint["created_at"],
            },
            "artifacts": [
                {
                    "artifact_id": row["artifact_id"],
                    "kind": row["kind"],
                    "uri": row["uri"],
                    "fingerprint": row["fingerprint"],
                    "metadata": _decode(row["metadata_json"]),
                    "created_at": row["created_at"],
                }
                for row in artifacts
            ],
        }

    def migrate_phase16_records(self, records: Mapping[str, Any] | Iterable[Mapping[str, Any]]) -> int:
        candidates = list(records.values()) if isinstance(records, Mapping) else list(records)
        validated: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for raw in candidates:
            if not isinstance(raw, Mapping):
                raise Phase16MigrationError("Every Phase-16 record must be an object")
            workflow_id = raw.get("workflow_id")
            intent = raw.get("intent")
            if not isinstance(workflow_id, str) or not workflow_id or not isinstance(intent, Mapping):
                raise Phase16MigrationError("Phase-16 record requires workflow_id and intent")
            plan = intent.get("plan") if isinstance(intent.get("plan"), Mapping) else dict(intent)
            if not isinstance(plan, Mapping) or not isinstance(plan.get("steps", []), list):
                raise Phase16MigrationError(f"Malformed plan for workflow {workflow_id}")
            spec = {
                "legacy_workflow_id": workflow_id,
                "session_id": raw.get("session_id", ""),
                "user_query": raw.get("user_query", ""),
                "dataset_ids": raw.get("dataset_ids", []),
                "dataset_name": raw.get("dataset_name", ""),
            }
            validated.append((workflow_id, spec, dict(plan)))

        migrated = 0
        for workflow_id, spec, plan in validated:
            investigation_id = self.create_investigation(
                spec,
                investigation_id=workflow_id,
                idempotency_key=f"phase16:investigation:{workflow_id}",
                status="migrated",
            )
            self.append_plan_version(
                investigation_id,
                plan,
                expected_version=0,
                idempotency_key=f"phase16:plan:{workflow_id}",
            )
            migrated += 1
        return migrated

