"""
DataPilot OS — Versioned Execution Event Protocol, Artifact Registry & Run Cancellation.
Reuses InvestigationStore for durable run/event/artifact persistence without introducing a new database.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from backend.persistence.investigation_store import InvestigationStore

logger = logging.getLogger(__name__)

EVENT_SCHEMA_VERSION = "1.0"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_run_event(
    event_type: str,
    *,
    run_id: str,
    seq: int,
    status: str,
    step_id: Optional[str] = None,
    tool_id: Optional[str] = None,
    artifact_id: Optional[str] = None,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": EVENT_SCHEMA_VERSION,
        "event_id": f"evt_{run_id}_{seq}",
        "run_id": run_id,
        "seq": seq,
        "timestamp": _utc_now(),
        "event_type": event_type,
        "type": event_type,  # backward-compatible SSE field
        "status": status,
        "step_id": step_id,
        "tool_id": tool_id,
        "artifact_id": artifact_id,
        "payload": payload or {},
    }


class RunExecutionManager:
    """Manages durable run events, artifact registration, pause/cancel control, and idempotent step retry."""

    def __init__(
        self,
        store_provider: Any = None,
        artifact_dir: Optional[Path] = None,
        checkpoint_dir: Optional[Path] = None,
    ) -> None:
        self._store_provider = store_provider
        self._artifact_dir = artifact_dir or Path(os.getenv("DATAPILOT_ARTIFACT_DIR", ".datapilot/artifacts"))
        self._checkpoint_dir = checkpoint_dir or Path(os.getenv("DATAPILOT_RUN_CHECKPOINT_DIR", ".datapilot/run-checkpoints"))
        self._lock = threading.Lock()
        self._seq_by_run: Dict[str, int] = {}
        self._cancelled_runs: set[str] = set()
        self._paused_runs: set[str] = set()
        self._artifact_cache: Dict[str, Dict[str, Any]] = {}
        self._approvals: Dict[str, Dict[str, Any]] = {}
        self._run_context: Dict[str, Dict[str, Any]] = {}
        self._step_calls: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._failed_steps: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._step_retry_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._step_retry_locks: Dict[Tuple[str, str], threading.Lock] = {}
        self._recover_interrupted_resumes()

    @staticmethod
    def _checkpoint_checksum(payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _checkpoint_path(self, run_id: str) -> Path:
        safe_id = "".join(ch for ch in str(run_id) if ch.isalnum() or ch in {"-", "_"})
        if not safe_id or safe_id != str(run_id):
            raise ValueError("run_id contains unsupported characters")
        return self._checkpoint_dir / f"{safe_id}.json"

    def _write_checkpoint(self, doc: Dict[str, Any]) -> None:
        path = self._checkpoint_path(str(doc["run_id"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = doc.get("payload") if isinstance(doc.get("payload"), dict) else {}
        ledger = doc.get("tool_outcomes") if isinstance(doc.get("tool_outcomes"), dict) else {}
        doc["checksum"] = self._checkpoint_checksum(payload)
        doc["tool_outcomes_checksum"] = self._checkpoint_checksum(ledger)
        tmp = path.with_suffix(f".tmp-{uuid.uuid4().hex}")
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(doc, sort_keys=True, ensure_ascii=False))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    @staticmethod
    def _tool_call_hash(tool_name: str, arguments: Dict[str, Any]) -> str:
        canonical = json.dumps(
            {"tool": str(tool_name), "arguments": arguments},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @staticmethod
    def _safe_tool_result(value: Any, *, key: str = "") -> Any:
        """Keep restart data useful without persisting secrets or raw image payloads."""
        lowered = key.lower()
        if any(marker in lowered for marker in ("password", "secret", "api_key", "authorization", "access_token", "refresh_token")):
            return "[REDACTED]"
        if any(marker in lowered for marker in ("image_base64", "screenshot_base64", "data_url")):
            return "[OMITTED_BINARY]"
        if isinstance(value, dict):
            return {str(k): RunExecutionManager._safe_tool_result(v, key=str(k)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [RunExecutionManager._safe_tool_result(item, key=key) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    def _recover_interrupted_resumes(self) -> None:
        """Fail closed for process death while a resume executor owned a checkpoint."""
        directory = self._checkpoint_dir
        if not directory.exists():
            return
        for path in directory.glob("*.json"):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                if doc.get("status") != "resuming":
                    continue
                payload = doc.get("payload") if isinstance(doc.get("payload"), dict) else {}
                ledger = doc.get("tool_outcomes") if isinstance(doc.get("tool_outcomes"), dict) else {}
                if doc.get("checksum") != self._checkpoint_checksum(payload):
                    logger.error("Refusing recovery of tampered resume payload %s", path)
                    continue
                if ledger and doc.get("tool_outcomes_checksum") != self._checkpoint_checksum(ledger):
                    logger.error("Refusing recovery of tampered tool-outcome ledger %s", path)
                    continue
                uncertain = [
                    item for item in ledger.values()
                    if isinstance(item, dict)
                    and item.get("state") == "DISPATCHING"
                    and item.get("effect_class") != "read_only"
                ]
                doc["owner_id"] = None
                doc["updated_at"] = _utc_now()
                if uncertain:
                    doc["status"] = "needs_attention"
                    doc["recovery"] = {
                        "code": "TOOL_OUTCOME_UNCERTAIN",
                        "tool_calls": [
                            {
                                "tool_call_id": item.get("tool_call_id"),
                                "tool": item.get("tool_name"),
                                "canonical_args_hash": item.get("canonical_args_hash"),
                            }
                            for item in uncertain
                        ],
                    }
                else:
                    # Read-only work can be retried; committed results are injected on claim.
                    doc["status"] = "paused"
                    for item in ledger.values():
                        if isinstance(item, dict) and item.get("state") == "DISPATCHING":
                            item["state"] = "RETRYABLE"
                    self._paused_runs.add(str(doc.get("run_id")))
                self._write_checkpoint(doc)
            except Exception as exc:
                logger.error("Failed reconciling resume checkpoint %s: %s", path, exc)

    def save_resume_checkpoint(self, run_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Persist a JSON-only safe boundary; live generators and frames are never serialized."""
        try:
            safe_payload = json.loads(json.dumps(payload, ensure_ascii=False))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Resume checkpoint is not restart-safe JSON: {exc}") from exc
        checkpoint_id = f"ckpt_{uuid.uuid4().hex}"
        doc = {
            "schema_version": 1,
            "checkpoint_id": checkpoint_id,
            "run_id": str(run_id),
            "status": "paused",
            "owner_id": None,
            "idempotency_key": None,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "payload": safe_payload,
            "checksum": self._checkpoint_checksum(safe_payload),
            "tool_outcomes": {},
        }
        with self._lock:
            self._write_checkpoint(doc)
            self._paused_runs.add(str(run_id))
        return {k: doc[k] for k in ("schema_version", "checkpoint_id", "run_id", "status", "created_at", "checksum")}

    def load_resume_checkpoint(self, run_id: str, checkpoint_id: Optional[str] = None) -> Dict[str, Any]:
        path = self._checkpoint_path(run_id)
        if not path.exists():
            raise FileNotFoundError("No durable resume checkpoint exists for this run.")
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("run_id") != str(run_id) or doc.get("schema_version") != 1:
            raise ValueError("Resume checkpoint identity or schema is invalid.")
        if checkpoint_id and doc.get("checkpoint_id") != checkpoint_id:
            raise ValueError("Resume checkpoint has been replaced or is stale.")
        payload = doc.get("payload")
        if not isinstance(payload, dict) or doc.get("checksum") != self._checkpoint_checksum(payload):
            raise ValueError("Resume checkpoint integrity verification failed.")
        ledger = doc.get("tool_outcomes") if isinstance(doc.get("tool_outcomes"), dict) else {}
        ledger_checksum = doc.get("tool_outcomes_checksum")
        if ledger and ledger_checksum != self._checkpoint_checksum(ledger):
            raise ValueError("Resume tool-outcome ledger integrity verification failed.")
        return doc

    def claim_resume(
        self,
        run_id: str,
        *,
        checkpoint_id: str,
        idempotency_key: str,
        expected_dataset_version: Optional[str] = None,
        expected_workspace_fingerprint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically grant one executor ownership of a paused durable run."""
        if not idempotency_key:
            raise ValueError("idempotency_key is required")
        with self._lock:
            doc = self.load_resume_checkpoint(run_id, checkpoint_id)
            if doc.get("status") != "paused":
                raise RuntimeError("Run is not paused or is already owned by another executor.")
            payload = doc["payload"]
            if expected_dataset_version and payload.get("dataset_version") != expected_dataset_version:
                raise ValueError("Dataset version changed after the run was paused.")
            if expected_workspace_fingerprint and payload.get("workspace_fingerprint") != expected_workspace_fingerprint:
                raise ValueError("Workspace authorization policy changed after the run was paused.")
            self._inject_committed_tool_outcomes(doc)
            owner_id = f"owner_{uuid.uuid4().hex}"
            doc.update({
                "status": "resuming",
                "owner_id": owner_id,
                "idempotency_key": str(idempotency_key),
                "updated_at": _utc_now(),
            })
            self._write_checkpoint(doc)
            self._paused_runs.discard(str(run_id))
            return {"owner_id": owner_id, "checkpoint": doc}

    def _inject_committed_tool_outcomes(self, doc: Dict[str, Any]) -> None:
        payload = doc.get("payload") if isinstance(doc.get("payload"), dict) else {}
        agent_state = payload.get("agent_state") if isinstance(payload.get("agent_state"), dict) else {}
        messages = agent_state.setdefault("messages", [])
        logs = agent_state.setdefault("executed_tool_logs", [])
        known_ids = {str(item.get("id")) for item in logs if isinstance(item, dict) and item.get("id")}
        for record in (doc.get("tool_outcomes") or {}).values():
            if not isinstance(record, dict) or record.get("state") not in {"COMMITTED", "FAILED"}:
                continue
            call_id = str(record.get("tool_call_id") or "")
            if not call_id or call_id in known_ids:
                continue
            result = record.get("result") if isinstance(record.get("result"), dict) else {}
            observation = result.get("observation") if isinstance(result.get("observation"), dict) else {}
            logs.append({
                "id": call_id,
                "tool": record.get("tool_name"),
                "arguments_hash": record.get("canonical_args_hash"),
                "ok": bool(result.get("ok")),
                "observation": observation,
                "recovered": True,
            })
            messages.append({
                "role": "tool",
                "name": record.get("tool_name"),
                "tool_call_id": call_id,
                "content": json.dumps(observation, sort_keys=True, default=str),
            })
            known_ids.add(call_id)
        doc["checksum"] = self._checkpoint_checksum(payload)

    def prepare_tool_dispatch(
        self,
        run_id: str,
        owner_id: str,
        *,
        tool_call_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        effect_class: str,
        idempotency_key: str,
    ) -> Dict[str, Any]:
        """Persist immutable intent before a resumed tool may execute."""
        with self._lock:
            doc = self.load_resume_checkpoint(run_id)
            if doc.get("status") != "resuming" or doc.get("owner_id") != owner_id:
                raise RuntimeError("Resume ownership no longer matches this executor.")
            call_id = str(tool_call_id)
            args_hash = self._tool_call_hash(tool_name, arguments)
            ledger = doc.setdefault("tool_outcomes", {})
            current = ledger.get(call_id)
            if isinstance(current, dict):
                if current.get("canonical_args_hash") != args_hash or current.get("idempotency_key") != str(idempotency_key):
                    raise ValueError("Tool call identity changed after resume; execution refused.")
                if current.get("state") in {"COMMITTED", "FAILED"}:
                    return {**current, "reused": True}
                if current.get("state") == "DISPATCHING" and current.get("effect_class") != "read_only":
                    raise RuntimeError("Consequential tool outcome is uncertain and requires attention.")
            record = {
                "schema_version": 1,
                "run_id": str(run_id),
                "checkpoint_id": doc.get("checkpoint_id"),
                "tool_call_id": call_id,
                "tool_name": str(tool_name),
                "canonical_args_hash": args_hash,
                "effect_class": "read_only" if effect_class == "read_only" else "consequential",
                "idempotency_key": str(idempotency_key),
                "state": "DISPATCHING",
                "dispatched_at": _utc_now(),
            }
            ledger[call_id] = record
            doc["updated_at"] = _utc_now()
            self._write_checkpoint(doc)
            return dict(record)

    def commit_tool_outcome(
        self,
        run_id: str,
        owner_id: str,
        *,
        tool_call_id: str,
        canonical_args_hash: str,
        observation: Dict[str, Any],
        artifacts: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Persist the normalized result before the agent advances its checkpoint."""
        with self._lock:
            doc = self.load_resume_checkpoint(run_id)
            if doc.get("status") != "resuming" or doc.get("owner_id") != owner_id:
                raise RuntimeError("Resume ownership no longer matches this executor.")
            ledger = doc.get("tool_outcomes") if isinstance(doc.get("tool_outcomes"), dict) else {}
            record = ledger.get(str(tool_call_id))
            if not isinstance(record, dict) or record.get("state") != "DISPATCHING":
                raise RuntimeError("No durable dispatch intent exists for this tool call.")
            if record.get("canonical_args_hash") != str(canonical_args_hash):
                raise ValueError("Tool outcome does not match the approved call identity.")
            safe_result = self._safe_tool_result({
                "ok": bool(observation.get("ok")),
                "observation": observation,
                "artifacts": artifacts,
            })
            result_hash = hashlib.sha256(
                json.dumps(safe_result, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
            ).hexdigest()
            record.update({
                "state": "COMMITTED" if bool(observation.get("ok")) else "FAILED",
                "result": safe_result,
                "result_hash": result_hash,
                "effect_ids": list(observation.get("effect_ids") or ([observation.get("effect_id")] if observation.get("effect_id") else [])),
                "completed_at": _utc_now(),
            })
            doc["updated_at"] = _utc_now()
            self._write_checkpoint(doc)
            return dict(record)

    def finish_resume(self, run_id: str, owner_id: str, *, consumed: bool) -> Dict[str, Any]:
        with self._lock:
            doc = self.load_resume_checkpoint(run_id)
            if doc.get("status") != "resuming" or doc.get("owner_id") != owner_id:
                raise RuntimeError("Resume ownership no longer matches this executor.")
            uncertain = [
                item for item in (doc.get("tool_outcomes") or {}).values()
                if isinstance(item, dict)
                and item.get("state") == "DISPATCHING"
                and item.get("effect_class") != "read_only"
            ]
            doc["status"] = "consumed" if consumed else ("needs_attention" if uncertain else "paused")
            doc["owner_id"] = None
            doc["updated_at"] = _utc_now()
            if uncertain:
                doc["recovery"] = {
                    "code": "TOOL_OUTCOME_UNCERTAIN",
                    "tool_calls": [
                        {
                            "tool_call_id": item.get("tool_call_id"),
                            "tool": item.get("tool_name"),
                            "canonical_args_hash": item.get("canonical_args_hash"),
                        }
                        for item in uncertain
                    ],
                }
            self._write_checkpoint(doc)
            if doc["status"] == "paused":
                self._paused_runs.add(str(run_id))
            return {"run_id": str(run_id), "status": doc["status"], "recovery": doc.get("recovery")}

    def _effect_db_for_run(self, run_id: str) -> Optional[Path]:
        workspace = self.get_run_workspace_path(run_id)
        candidate = Path(workspace) / ".datapilot" / "effects.db" if workspace else Path(os.getenv("DATAPILOT_EFFECT_DB", ".datapilot/effects.db"))
        return candidate if candidate.exists() else None

    def effect_summary(self, run_id: str) -> Dict[str, Any]:
        """Return truthful per-run undo state from the durable effect journal."""
        import sqlite3

        db_path = self._effect_db_for_run(run_id)
        if db_path is None:
            return {"run_id": run_id, "undo_available": False, "reason": "No durable reversible effects were recorded.", "effects": []}
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(row) for row in conn.execute(
                "SELECT effect_id,effect_class,state,tool_name FROM effects WHERE run_id=? ORDER BY created_at",
                (str(run_id),),
            )]
        reversible = [
            row for row in rows
            if row["effect_class"] == "reversible"
            and row["state"] in {"COMMITTED", "ROLLBACK_FAILED"}
            and (row["tool_name"] == "quarantine_path" or str(row["tool_name"]).startswith("file_"))
        ]
        non_reversible = [row for row in rows if row["effect_class"] != "reversible"]
        unsupported = [
            row for row in rows
            if row["effect_class"] == "reversible"
            and row["state"] in {"COMMITTED", "ROLLBACK_FAILED"}
            and row["tool_name"] != "quarantine_path"
            and not str(row["tool_name"]).startswith("file_")
        ]
        already_consumed = bool(rows) and all(
            row["effect_class"] == "reversible"
            and row["state"] == "ROLLED_BACK"
            and (row["tool_name"] == "quarantine_path" or str(row["tool_name"]).startswith("file_"))
            for row in rows
        )
        return {
            "run_id": run_id,
            "undo_available": bool(reversible) and not non_reversible and not unsupported,
            "reason": None if reversible and not non_reversible and not unsupported else (
                "Run includes non-reversible effects." if non_reversible else (
                    "Run includes effects without a verified rollback handler."
                    if unsupported else "No committed reversible effects are available."
                )
            ),
            "effects": rows,
            "reversible": len(reversible),
            "non_reversible": len(non_reversible),
            "unsupported": len(unsupported),
            "already_consumed": already_consumed,
        }

    def undo_run_effects(self, run_id: str) -> Dict[str, Any]:
        summary = self.effect_summary(run_id)
        if not summary["undo_available"]:
            if summary.get("already_consumed"):
                return {"ok": True, **summary}
            return {"ok": False, "error_code": "UNDO_UNAVAILABLE", **summary}
        db_path = self._effect_db_for_run(run_id)
        assert db_path is not None
        from backend.agent.effect_journal import EffectJournal
        from backend.agent.file_effects import FileEffectCoordinator
        from backend.agent.quarantine import QuarantineManager

        journal = EffectJournal(db_path)
        quarantine = QuarantineManager(db_path.parent / "trash", journal)
        file_effects = FileEffectCoordinator(db_path.parent)
        restored: List[Any] = []
        for effect in reversed(summary["effects"]):
            if effect["effect_class"] == "reversible" and effect["state"] in {"COMMITTED", "ROLLBACK_FAILED"}:
                if effect["tool_name"] == "quarantine_path":
                    from backend.agent.permissions import workspace_registry
                    restored.append(
                        quarantine.restore(
                            effect["effect_id"],
                            authorized_roots=workspace_registry.get_authorized_workspaces(),
                        )
                    )
                elif str(effect["tool_name"]).startswith("file_"):
                    from backend.agent.permissions import workspace_registry
                    restored.append(
                        file_effects.rollback(
                            effect["effect_id"],
                            authorized_roots=workspace_registry.get_authorized_workspaces(),
                        )
                    )
        return {"ok": True, "run_id": run_id, "restored": restored, "undo_available": False}

    def _get_store(self) -> Optional[InvestigationStore]:
        if callable(self._store_provider):
            return self._store_provider()
        try:
            from backend.api.chat import _get_investigation_store
            return _get_investigation_store()
        except Exception:
            return None

    @staticmethod
    def _resolve_active_dataset_version(dataset_id: Optional[str]) -> Optional[str]:
        if not dataset_id:
            return None
        try:
            hist = dataset_version_manager.get_history(dataset_id)
            if isinstance(hist, dict):
                return hist.get("active_version")
        except Exception:
            pass
        return None

    def _max_persisted_seq(self, run_id: str) -> int:
        events = self.list_events_after(run_id, 0)
        max_seq = len(events)
        for ev in events:
            payload = ev.get("payload")
            if isinstance(payload, dict):
                s = payload.get("seq")
                if isinstance(s, int) and s > max_seq:
                    max_seq = s
        return max_seq

    def start_run(self, run_id: str, *, query: str, mode: str, dataset_id: Optional[str] = None) -> None:
        ds_ver = self._resolve_active_dataset_version(dataset_id) if dataset_id else None
        base_seq = self._max_persisted_seq(run_id)
        with self._lock:
            self._seq_by_run[run_id] = max(self._seq_by_run.get(run_id, 0), base_seq)
            self._cancelled_runs.discard(run_id)
            self._run_context[run_id] = {
                "dataset_id": dataset_id,
                "dataset_version": ds_ver,
                "workspace_path": None,
            }
        store = self._get_store()
        if store is None:
            return
        try:
            inv_id = f"inv_{run_id}"
            store.create_investigation(
                {"goal": query, "mode": mode, "dataset_id": dataset_id},
                investigation_id=inv_id,
                idempotency_key=f"{run_id}:inv",
                status="running",
            )
            store.append_plan_version(
                inv_id,
                {"goal": query, "mode": mode, "dataset_id": dataset_id},
                expected_version=0,
                idempotency_key=f"{run_id}:plan:1",
            )
            store.create_task_run(
                inv_id,
                1,
                task_id=run_id,
                idempotency_key=f"{run_id}:task",
                status="running",
            )
        except Exception as exc:
            logger.warning("RunExecutionManager.start_run persistence skipped for %s: %s", run_id, exc)

    def emit_event(
        self,
        run_id: str,
        event_type: str,
        *,
        status: str,
        step_id: Optional[str] = None,
        tool_id: Optional[str] = None,
        artifact_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
        task_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload_dict = dict(payload or {})
        ds_for_run = payload_dict.get("dataset_id")
        resolved_ver_for_run = (
            payload_dict.get("dataset_version")
            or (self._resolve_active_dataset_version(ds_for_run) if event_type == "run_started" and ds_for_run else None)
        )
        with self._lock:
            has_seq = run_id in self._seq_by_run
        base_seq = 0 if has_seq else self._max_persisted_seq(run_id)

        with self._lock:
            seq = self._seq_by_run.get(run_id, base_seq) + 1
            self._seq_by_run[run_id] = seq
            if event_type == "run_started":
                ctx_entry = self._run_context.setdefault(run_id, {})
                if ds_for_run is not None:
                    ctx_entry["dataset_id"] = ds_for_run
                if resolved_ver_for_run is not None:
                    ctx_entry["dataset_version"] = resolved_ver_for_run
                if payload_dict.get("workspace_path") is not None:
                    ctx_entry["workspace_path"] = payload_dict.get("workspace_path")
            elif event_type in {"step_started", "tool_call_started"} and step_id:
                step_entry = self._step_calls.setdefault((run_id, step_id), {})
                if tool_id:
                    step_entry["tool_id"] = tool_id
                if isinstance(payload_dict.get("arguments"), dict):
                    step_entry["arguments"] = dict(payload_dict["arguments"])
                if payload_dict.get("dataset_id") is not None:
                    step_entry["dataset_id"] = payload_dict.get("dataset_id")
                if payload_dict.get("dataset_version") is not None:
                    step_entry["dataset_version"] = payload_dict.get("dataset_version")

        if event_type == "step_failed" and step_id:
            with self._lock:
                step_meta = dict(self._step_calls.get((run_id, step_id)) or {})
                run_meta = dict(self._run_context.get(run_id) or {})
            eff_tool_id = str(tool_id or payload_dict.get("tool_id") or payload_dict.get("tool") or step_meta.get("tool_id") or "")
            eff_args = (
                dict(payload_dict["arguments"])
                if isinstance(payload_dict.get("arguments"), dict)
                else dict(step_meta.get("arguments") or {})
            )
            eff_ds_id = payload_dict.get("dataset_id") or step_meta.get("dataset_id") or run_meta.get("dataset_id")
            eff_ds_ver = payload_dict.get("dataset_version") or step_meta.get("dataset_version") or run_meta.get("dataset_version")
            self.record_failed_step(
                run_id,
                step_id,
                tool_id=eff_tool_id,
                arguments=eff_args,
                error=str(payload_dict.get("error") or payload_dict.get("error_message") or ""),
                error_code=payload_dict.get("error_code"),
                dataset_id=eff_ds_id,
                dataset_version=eff_ds_ver,
            )

        envelope = make_run_event(
            event_type,
            run_id=run_id,
            seq=seq,
            status=status,
            step_id=step_id,
            tool_id=tool_id,
            artifact_id=artifact_id,
            payload=payload,
        )

        store = self._get_store()
        if store is not None:
            try:
                store.append_event(
                    run_id,
                    event_type,
                    envelope,
                    idempotency_key=f"{run_id}:evt:{seq}",
                    task_status=task_status,
                )
            except Exception as exc:
                logger.warning("RunExecutionManager.emit_event persistence skipped for %s/%s: %s", run_id, event_type, exc)
        return envelope

    def register_artifact(
        self,
        run_id: str,
        *,
        artifact_type: str,
        title: str,
        content: Any,
        dataset_id: Optional[str] = None,
        dataset_version: Optional[str] = None,
        provenance_ref: Optional[str] = None,
        status: str = "created",
    ) -> Dict[str, Any]:
        artifact_id = f"art_{run_id}_{uuid.uuid4().hex[:8]}"
        created_at = _utc_now()
        self._artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = self._artifact_dir / f"{artifact_id}.json"

        enriched_content: Any = content
        if isinstance(content, dict) and "display_bundle" not in content:
            from backend.core.display_bundle import build_display_bundle

            bundle = build_display_bundle(content, artifact_type=artifact_type, title=title)
            if bundle:
                enriched_content = {**content, "display_bundle": bundle}

        record_doc = {
            "artifact_id": artifact_id,
            "run_id": run_id,
            "artifact_type": artifact_type,
            "title": title,
            "created_at": created_at,
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "provenance_ref": provenance_ref,
            "status": status,
            "content": enriched_content,
        }
        raw_bytes = json.dumps(record_doc, default=str, ensure_ascii=False).encode("utf-8")
        artifact_path.write_bytes(raw_bytes)
        fingerprint = hashlib.sha256(raw_bytes).hexdigest()

        meta = {
            "artifact_id": artifact_id,
            "run_id": run_id,
            "artifact_type": artifact_type,
            "title": title,
            "created_at": created_at,
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "provenance_ref": provenance_ref,
            "status": status,
            "content_uri": str(artifact_path),
            "fingerprint": fingerprint,
        }

        with self._lock:
            self._artifact_cache[artifact_id] = record_doc

        store = self._get_store()
        if store is not None:
            try:
                store.record_artifact(
                    run_id,
                    artifact_type,
                    str(artifact_path),
                    idempotency_key=f"{run_id}:art:{artifact_id}",
                    artifact_id=artifact_id,
                    fingerprint=fingerprint,
                    metadata=meta,
                )
            except Exception as exc:
                logger.warning("RunExecutionManager.register_artifact store write skipped for %s: %s", artifact_id, exc)
        return meta

    def get_artifact(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cached = self._artifact_cache.get(artifact_id)
            if cached is not None:
                return cached

        artifact_path = self._artifact_dir / f"{artifact_id}.json"
        if artifact_path.exists():
            try:
                doc = json.loads(artifact_path.read_text(encoding="utf-8"))
                with self._lock:
                    self._artifact_cache[artifact_id] = doc
                return doc
            except Exception as exc:
                logger.warning("Failed reading artifact file %s: %s", artifact_path, exc)

        store = self._get_store()
        if store is not None:
            rec = store.get_artifact(artifact_id)
            if rec:
                uri = rec.get("uri")
                if uri and Path(uri).exists():
                    try:
                        return json.loads(Path(uri).read_text(encoding="utf-8"))
                    except Exception:
                        pass
                return rec
        return None

    def request_cancel(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            self._cancelled_runs.add(run_id)
        store = self._get_store()
        if store is not None:
            try:
                task = store.resume_task(run_id)
                if task and str(task.get("status", "")).lower() not in {"succeeded", "failed", "cancelled"}:
                    store.update_task_status(run_id, "cancellation_requested")
            except Exception as exc:
                logger.warning("RunExecutionManager.request_cancel store update skipped for %s: %s", run_id, exc)
        return {"run_id": run_id, "status": "cancellation_requested"}

    def is_cancelled(self, run_id: str) -> bool:
        with self._lock:
            if run_id in self._cancelled_runs:
                return True
        store = self._get_store()
        if store is not None:
            try:
                task = store.resume_task(run_id)
                if task and str(task.get("status", "")).lower() in {"cancellation_requested", "cancelled"}:
                    return True
            except Exception:
                pass
        return False

    def request_pause(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            self._paused_runs.add(run_id)
        store = self._get_store()
        if store is not None:
            try:
                task = store.resume_task(run_id)
                if task and str(task.get("status", "")).lower() not in {"succeeded", "failed", "cancelled"}:
                    store.update_task_status(run_id, "pause_requested")
            except Exception as exc:
                logger.warning("RunExecutionManager.request_pause store update skipped for %s: %s", run_id, exc)
        return {"run_id": run_id, "status": "pause_requested"}

    def is_paused(self, run_id: str) -> bool:
        with self._lock:
            if run_id in self._paused_runs:
                return True
        store = self._get_store()
        if store is not None:
            try:
                task = store.resume_task(run_id)
                if task and str(task.get("status", "")).lower() in {"pause_requested", "paused"}:
                    return True
            except Exception:
                pass
        return False

    def clear_pause(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            self._paused_runs.discard(run_id)
        store = self._get_store()
        if store is not None:
            try:
                task = store.resume_task(run_id)
                if task and str(task.get("status", "")).lower() in {"pause_requested", "paused"}:
                    store.update_task_status(run_id, "running")
            except Exception as exc:
                logger.warning("RunExecutionManager.clear_pause store update skipped for %s: %s", run_id, exc)
        return {"run_id": run_id, "status": "running", "paused": False}

    def get_run_workspace_path(self, run_id: str) -> Optional[str]:
        with self._lock:
            ctx_entry = self._run_context.get(run_id) or {}
            return ctx_entry.get("workspace_path")

    def get_step_retry_lock(self, run_id: str, step_id: str) -> threading.Lock:
        key = (run_id, step_id)
        with self._lock:
            lock = self._step_retry_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._step_retry_locks[key] = lock
            return lock

    def record_failed_step(
        self,
        run_id: str,
        step_id: str,
        *,
        tool_id: str,
        arguments: Optional[Dict[str, Any]] = None,
        error: str = "",
        error_code: Optional[str] = None,
        dataset_id: Optional[str] = None,
        dataset_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        resolved_ver = dataset_version
        if dataset_id and not resolved_ver:
            resolved_ver = self._resolve_active_dataset_version(dataset_id)
        rec = {
            "run_id": run_id,
            "step_id": step_id,
            "tool_id": str(tool_id or ""),
            "arguments": dict(arguments or {}),
            "error": str(error or ""),
            "error_code": error_code,
            "dataset_id": dataset_id,
            "dataset_version": resolved_ver,
            "recorded_at": _utc_now(),
        }
        with self._lock:
            self._failed_steps[(run_id, step_id)] = rec
        return dict(rec)

    def _get_failed_step(self, run_id: str, step_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._failed_steps.get((run_id, step_id))
            if rec is not None:
                return dict(rec)

        events = self.list_events_after(run_id, 0)
        if not events:
            return None

        run_ds_id = None
        run_ds_ver = None
        step_tool_id = ""
        step_args: Dict[str, Any] = {}
        failed_payload: Optional[Dict[str, Any]] = None
        failed_tool_id = ""

        for ev in events:
            raw_payload = ev.get("payload") or {}
            envelope = raw_payload if isinstance(raw_payload, dict) and isinstance(raw_payload.get("payload"), dict) else ev
            payload = envelope.get("payload") or {}
            ev_type = ev.get("event_type") or ev.get("kind") or ev.get("type") or envelope.get("event_type")
            ev_step_id = envelope.get("step_id") or ev.get("step_id")
            ev_tool_id = envelope.get("tool_id") or ev.get("tool_id") or ""
            if ev_type == "run_started":
                run_ds_id = payload.get("dataset_id") or run_ds_id
                run_ds_ver = payload.get("dataset_version") or run_ds_ver
            elif ev_type in {"step_started", "tool_call_started"} and ev_step_id == step_id:
                if ev_tool_id:
                    step_tool_id = str(ev_tool_id)
                if isinstance(payload.get("arguments"), dict):
                    step_args = dict(payload["arguments"])
            elif ev_type == "step_failed" and ev_step_id == step_id:
                failed_payload = dict(payload) if isinstance(payload, dict) else {}
                if ev_tool_id:
                    failed_tool_id = str(ev_tool_id)

        if failed_payload is None:
            return None

        ds_id = failed_payload.get("dataset_id") or run_ds_id
        ds_ver = failed_payload.get("dataset_version") or run_ds_ver
        args = dict(failed_payload["arguments"]) if isinstance(failed_payload.get("arguments"), dict) else step_args
        tool = failed_tool_id or step_tool_id or str(failed_payload.get("tool_id") or failed_payload.get("tool") or "")
        rec = {
            "run_id": run_id,
            "step_id": step_id,
            "tool_id": tool,
            "arguments": args,
            "error": str(failed_payload.get("error") or failed_payload.get("error_message") or ""),
            "error_code": failed_payload.get("error_code"),
            "dataset_id": ds_id,
            "dataset_version": ds_ver,
        }
        with self._lock:
            self._failed_steps.setdefault((run_id, step_id), rec)
        return dict(rec)

    def prepare_step_retry(
        self,
        run_id: str,
        step_id: str,
        edited_arguments: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        expected_dataset_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not str(run_id or "").strip() or not str(step_id or "").strip():
            return {
                "ok": False,
                "status_code": 400,
                "code": "INVALID_RETRY_REQUEST",
                "error": "Both run_id and step_id are required.",
            }
        if edited_arguments is not None and not isinstance(edited_arguments, dict):
            return {
                "ok": False,
                "status_code": 400,
                "code": "INVALID_RETRY_REQUEST",
                "error": "edited_arguments must be a JSON object when provided.",
            }

        failed_rec = self._get_failed_step(run_id, step_id)
        if failed_rec is None:
            return {
                "ok": False,
                "status_code": 404,
                "code": "FAILED_STEP_NOT_FOUND",
                "error": f"Failed step '{step_id}' not found for run '{run_id}'.",
            }
        if not str(failed_rec.get("tool_id") or "").strip():
            return {
                "ok": False,
                "status_code": 400,
                "code": "TOOL_ID_MISSING",
                "error": f"Failed step '{step_id}' has no associated tool_id.",
            }

        merged_args = {**dict(failed_rec.get("arguments") or {}), **dict(edited_arguments or {})}
        canonical_args = json.dumps(merged_args, sort_keys=True, default=str, ensure_ascii=False)
        args_hash = hashlib.sha256(canonical_args.encode("utf-8")).hexdigest()[:16]
        clean_key = str(idempotency_key).strip() if idempotency_key is not None else ""
        public_idem_key = clean_key or f"{run_id}:{step_id}:{args_hash}"
        cache_key = (run_id, step_id, public_idem_key)

        if expected_dataset_version is not None and not str(expected_dataset_version).strip():
            expected_dataset_version = None

        with self._lock:
            cached = self._step_retry_cache.get(cache_key)
        if cached is not None:
            if (
                expected_dataset_version is not None
                and cached.get("dataset_version") is not None
                and expected_dataset_version != cached["dataset_version"]
            ):
                return {
                    "ok": False,
                    "status_code": 409,
                    "code": "DATASET_VERSION_MISMATCH",
                    "error": (
                        f"Expected dataset_version '{expected_dataset_version}' does not match "
                        f"retry snapshot version '{cached['dataset_version']}'."
                    ),
                    "dataset_id": cached.get("dataset_id"),
                    "recorded_dataset_version": failed_rec.get("dataset_version"),
                    "current_dataset_version": self._resolve_active_dataset_version(cached.get("dataset_id")),
                    "expected_dataset_version": expected_dataset_version,
                }
            cached_resp = dict(cached["response"])
            cached_resp["deduplicated"] = True
            return {
                "ok": True,
                "deduplicated": True,
                "idempotency_key": public_idem_key,
                "run_id": run_id,
                "step_id": step_id,
                "tool_id": cached["tool_id"],
                "arguments": dict(cached["arguments"]),
                "dataset_id": cached.get("dataset_id"),
                "dataset_version": cached.get("dataset_version"),
                "cached_result": cached_resp,
            }

        ds_id = failed_rec.get("dataset_id")
        recorded_ver = failed_rec.get("dataset_version")
        current_ver = self._resolve_active_dataset_version(ds_id) if ds_id else None

        if ds_id and recorded_ver and current_ver and recorded_ver != current_ver:
            return {
                "ok": False,
                "status_code": 409,
                "code": "DATASET_VERSION_MISMATCH",
                "error": (
                    f"Dataset '{ds_id}' version changed since step failure "
                    f"(failure_version='{recorded_ver}', current_version='{current_ver}')."
                ),
                "dataset_id": ds_id,
                "recorded_dataset_version": recorded_ver,
                "current_dataset_version": current_ver,
                "expected_dataset_version": expected_dataset_version,
            }

        if expected_dataset_version is not None:
            if recorded_ver is not None and expected_dataset_version != recorded_ver:
                return {
                    "ok": False,
                    "status_code": 409,
                    "code": "DATASET_VERSION_MISMATCH",
                    "error": (
                        f"Stale dataset_version '{expected_dataset_version}'; "
                        f"step failed at '{recorded_ver}'."
                    ),
                    "dataset_id": ds_id,
                    "recorded_dataset_version": recorded_ver,
                    "current_dataset_version": current_ver,
                    "expected_dataset_version": expected_dataset_version,
                }
            if current_ver is not None and expected_dataset_version != current_ver:
                return {
                    "ok": False,
                    "status_code": 409,
                    "code": "DATASET_VERSION_MISMATCH",
                    "error": (
                        f"Stale dataset_version '{expected_dataset_version}'; "
                        f"active dataset version is '{current_ver}'."
                    ),
                    "dataset_id": ds_id,
                    "recorded_dataset_version": recorded_ver,
                    "current_dataset_version": current_ver,
                    "expected_dataset_version": expected_dataset_version,
                }
            if recorded_ver is None and current_ver is None:
                return {
                    "ok": False,
                    "status_code": 409,
                    "code": "DATASET_VERSION_MISMATCH",
                    "error": f"Expected dataset_version '{expected_dataset_version}', but no dataset version is bound to this step.",
                    "dataset_id": ds_id,
                    "recorded_dataset_version": None,
                    "current_dataset_version": None,
                    "expected_dataset_version": expected_dataset_version,
                }

        return {
            "ok": True,
            "deduplicated": False,
            "idempotency_key": public_idem_key,
            "run_id": run_id,
            "step_id": step_id,
            "tool_id": failed_rec["tool_id"],
            "arguments": merged_args,
            "original_arguments": dict(failed_rec.get("arguments") or {}),
            "dataset_id": ds_id,
            "dataset_version": current_ver or recorded_ver,
        }

    def record_step_retry_result(
        self,
        run_id: str,
        step_id: str,
        idempotency_key: str,
        *,
        tool_id: str,
        arguments: Dict[str, Any],
        dataset_id: Optional[str],
        dataset_version: Optional[str],
        response: Dict[str, Any],
    ) -> None:
        cache_key = (run_id, step_id, idempotency_key)
        with self._lock:
            self._step_retry_cache[cache_key] = {
                "run_id": run_id,
                "step_id": step_id,
                "idempotency_key": idempotency_key,
                "tool_id": tool_id,
                "arguments": dict(arguments or {}),
                "dataset_id": dataset_id,
                "dataset_version": dataset_version,
                "response": dict(response),
                "cached_at": _utc_now(),
            }

    def list_events_after(self, run_id: str, after_seq: int = 0) -> List[Dict[str, Any]]:
        store = self._get_store()
        if store is None:
            return []
        try:
            return store.list_events_after(run_id, after_seq)
        except Exception:
            return []

    def inspect_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Aggregate full lineage, SQL/Python code, tool timings, and provenance for Inspect Result."""
        events = self.list_events_after(run_id, 0)
        if not events:
            return None

        objective = None
        dataset_id = None
        tool_calls: List[Dict[str, Any]] = []
        artifacts: List[Dict[str, Any]] = []
        model_used = None
        latest_event_steps: Optional[List[Dict[str, Any]]] = None

        for ev in events:
            raw_payload = ev.get("payload") or {}
            envelope = raw_payload if isinstance(raw_payload, dict) and isinstance(raw_payload.get("payload"), dict) else ev
            payload = envelope.get("payload") or {}
            ev_type = ev.get("event_type") or ev.get("kind") or ev.get("type") or envelope.get("event_type")
            if ev_type == "run_started":
                objective = payload.get("query") or objective
                dataset_id = payload.get("dataset_id") or dataset_id
            elif ev_type == "steps_updated":
                ev_steps = payload.get("steps")
                if isinstance(ev_steps, list):
                    latest_event_steps = [dict(s) for s in ev_steps if isinstance(s, dict)]
            elif ev_type == "tool_call_completed" or ev_type == "step_failed":
                tool_calls.append({
                    "step_id": envelope.get("step_id") or ev.get("step_id"),
                    "tool": envelope.get("tool_id") or ev.get("tool_id"),
                    "status": envelope.get("status") or ev.get("status"),
                    "duration_ms": payload.get("duration_ms"),
                    "row_count": payload.get("row_count"),
                    "summary": payload.get("summary") or payload.get("error"),
                })
            elif ev_type == "artifact_created":
                art_id = envelope.get("artifact_id") or ev.get("artifact_id")
                if art_id:
                    art = self.get_artifact(art_id)
                    if art:
                        content = art.get("content") or {}
                        artifacts.append({
                            "artifact_id": art["artifact_id"],
                            "artifact_type": art.get("artifact_type"),
                            "title": art.get("title"),
                            "sql": content.get("sql"),
                            "code": content.get("reproducible_code") or content.get("code"),
                            "summary": content.get("summary"),
                        })
            elif ev_type == "run_completed":
                model_used = payload.get("model_used") or model_used

        ver_hist = dataset_version_manager.get_history(dataset_id) if dataset_id else None
        prov_events = []
        if dataset_id:
            try:
                from backend.persistence.provenance_store import provenance_store
                prov_events = [
                    {
                        "event_id": getattr(e, "event_id", None),
                        "operation": getattr(e, "operation", None),
                        "timestamp": getattr(e, "timestamp", None),
                        "finding": getattr(e, "finding", None),
                    }
                    for e in provenance_store.get_events(dataset_id=dataset_id)[-10:]
                ]
            except Exception:
                prov_events = []

        steps: List[Dict[str, Any]] = []
        try:
            from backend.agent.task_checklist import task_checklist_manager
            steps = task_checklist_manager.get_steps(run_id)
        except Exception as exc:
            logger.warning("RunExecutionManager.inspect_run checklist lookup skipped for %s: %s", run_id, exc)
            steps = []
        if not steps and latest_event_steps:
            steps = latest_event_steps

        return {
            "run_id": run_id,
            "objective": objective,
            "dataset_id": dataset_id,
            "dataset_version": ver_hist.get("active_version") if ver_hist else None,
            "model_used": model_used,
            "tool_calls": tool_calls,
            "artifacts": artifacts,
            "steps": steps,
            "version_history": ver_hist,
            "provenance_events": prov_events,
            "event_count": len(events),
        }

    def record_feedback(
        self,
        run_id: str,
        *,
        rating: str,
        correction_note: str = "",
        model_used: str = "",
        schema_version: str = "",
    ) -> Dict[str, Any]:
        """Persist PII-redacted human feedback record for evaluation (no auto-self-training)."""
        clean_rating = str(rating or "").strip().lower()
        if clean_rating not in {"up", "down"}:
            raise ValueError("rating must be 'up' or 'down'")

        try:
            from backend.agent.security import redact_secrets
        except Exception:
            redact_secrets = lambda s: s  # noqa: E731

        inspect_data = self.inspect_run(run_id) or {}
        feedback_dir = Path(os.getenv("DATAPILOT_FEEDBACK_DIR", ".datapilot/feedback"))
        feedback_dir.mkdir(parents=True, exist_ok=True)
        feedback_path = feedback_dir / "feedback.jsonl"

        record = {
            "feedback_id": f"fb_{run_id}_{uuid.uuid4().hex[:8]}",
            "run_id": run_id,
            "timestamp": _utc_now(),
            "rating": clean_rating,
            "correction_note": redact_secrets(str(correction_note or ""))[:1000],
            "objective": redact_secrets(str(inspect_data.get("objective") or ""))[:500],
            "tool_calls": inspect_data.get("tool_calls") or [],
            "model_used": model_used or inspect_data.get("model_used") or "",
            "schema_version": schema_version or inspect_data.get("dataset_version") or "",
        }
        with self._lock:
            with feedback_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
        return record

    # ------------------------------------------------------------------
    # Bound HITL Approval Protocol
    # ------------------------------------------------------------------

    @staticmethod
    def compute_plan_hash(tool_calls: List[Dict[str, Any]]) -> str:
        canonical = json.dumps(
            [
                {
                    "tool": str(c.get("tool") or c.get("name") or ""),
                    "arguments": c.get("arguments") or {},
                }
                for c in (tool_calls or [])
                if isinstance(c, dict)
            ],
            sort_keys=True,
            default=str,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def create_pending_approval(
        self,
        run_id: str,
        *,
        proposed_tool_calls: List[Dict[str, Any]],
        dataset_id: Optional[str] = None,
        dataset_version: Optional[str] = None,
        df: Optional[pd.DataFrame] = None,
        ttl_seconds: int = 600,
    ) -> Dict[str, Any]:
        approval_id = f"apr_{run_id}_{uuid.uuid4().hex[:8]}"
        plan_hash = self.compute_plan_hash(proposed_tool_calls)
        expires_at = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).isoformat()

        affected_cols: List[str] = []
        has_workspace_side_effect = False
        tool_summaries: List[str] = []
        for call in proposed_tool_calls:
            t_name = str(call.get("tool") or call.get("name") or "")
            args = call.get("arguments") or {}
            tool_summaries.append(t_name)
            if t_name in {"create_file", "apply_file_patch", "execute_command", "delete_file", "move_file"}:
                has_workspace_side_effect = True
            for k in ("columns", "column", "target_column", "group_by_col"):
                val = args.get(k)
                if isinstance(val, list):
                    affected_cols.extend(str(v) for v in val)
                elif isinstance(val, str) and val:
                    affected_cols.append(val)
        affected_cols = list(dict.fromkeys(affected_cols))

        impact_preview = {
            "what_changes": ", ".join(tool_summaries) or "mutating_action",
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "affected_columns": affected_cols,
            "expected_rows_affected": int(len(df)) if df is not None and not has_workspace_side_effect else None,
            "original_data_preserved": not has_workspace_side_effect,
            "reversible": not has_workspace_side_effect,
        }

        record = {
            "approval_id": approval_id,
            "run_id": run_id,
            "plan_hash": plan_hash,
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "proposed_tool_calls": proposed_tool_calls,
            "impact_preview": impact_preview,
            "expires_at": expires_at,
            "status": "pending",
        }
        with self._lock:
            self._approvals[approval_id] = record
        return record

    def get_approval(self, approval_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._approvals.get(approval_id)
            return dict(rec) if rec else None

    def verify_and_consume_approval(
        self,
        approval_id: str,
        *,
        run_id: str,
        tool_calls: List[Dict[str, Any]],
        dataset_version: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        with self._lock:
            rec = self._approvals.get(approval_id)
            if rec is None:
                return False, "APPROVAL_NOT_FOUND", "Approval record does not exist."
            if rec["run_id"] != run_id:
                return False, "APPROVAL_RUN_MISMATCH", "Approval belongs to a different run."
            if rec["status"] != "pending":
                return False, "APPROVAL_ALREADY_USED", f"Approval is in state '{rec['status']}'."
            if datetime.now(timezone.utc) > datetime.fromisoformat(rec["expires_at"]):
                rec["status"] = "expired"
                return False, "APPROVAL_EXPIRED", "Approval has expired; request a fresh plan."
            actual_hash = self.compute_plan_hash(tool_calls)
            if actual_hash != rec["plan_hash"]:
                rec["status"] = "invalidated_by_edit"
                return False, "APPROVAL_HASH_MISMATCH", "Parameters changed after approval was issued; re-approval required."
            if rec.get("dataset_version") and dataset_version and rec["dataset_version"] != dataset_version:
                rec["status"] = "invalidated_by_dataset_change"
                return False, "DATASET_VERSION_CONFLICT", "Dataset version changed since approval was issued."
            rec["status"] = "consumed"
            return True, None, None

    def reject_approval(self, approval_id: str, reason: str = "") -> Dict[str, Any]:
        with self._lock:
            rec = self._approvals.get(approval_id)
            if rec is not None:
                rec["status"] = "rejected"
                rec["rejection_reason"] = reason
        return {"approval_id": approval_id, "status": "rejected", "reason": reason}


class DatasetVersionManager:
    """Versioned dataset snapshots with non-destructive Undo / Redo & ProvenanceStore sync."""

    def __init__(self, version_dir: Optional[Path] = None) -> None:
        self._version_dir = version_dir or Path(os.getenv("DATAPILOT_VERSION_DIR", ".datapilot/versions"))
        self._lock = threading.Lock()
        self._histories: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _hash_df(df: pd.DataFrame) -> str:
        try:
            from backend.ds_engine.dataset_profiler import DatasetProfiler
            return DatasetProfiler.compute_hash(df)
        except Exception:
            return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()

    def _save_snapshot(self, dataset_id: str, version_id: str, df: pd.DataFrame) -> str:
        ds_dir = self._version_dir / dataset_id
        ds_dir.mkdir(parents=True, exist_ok=True)
        path = ds_dir / f"{version_id}.parquet"
        try:
            df.to_parquet(path, index=False)
            return str(path)
        except Exception:
            pkl_path = ds_dir / f"{version_id}.pkl"
            df.to_pickle(pkl_path)
            return str(pkl_path)

    def ensure_baseline(self, dataset_id: str, df: pd.DataFrame, dataset_name: str = "") -> str:
        with self._lock:
            state = self._histories.get(dataset_id)
            if state is not None and state["versions"]:
                return state["versions"][state["cursor"]]["version_id"]
            snap_uri = self._save_snapshot(dataset_id, "v1", df)
            v1 = {
                "version_id": "v1",
                "parent_version_id": None,
                "operation": "original_load",
                "parameters": {},
                "before_hash": None,
                "after_hash": self._hash_df(df),
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "affected_columns": [],
                "run_id": None,
                "timestamp": _utc_now(),
                "reversible": False,
                "snapshot_uri": snap_uri,
                "_df": df.copy(deep=True),
            }
            self._histories[dataset_id] = {
                "dataset_id": dataset_id,
                "dataset_name": dataset_name or dataset_id,
                "cursor": 0,
                "versions": [v1],
            }
            return "v1"

    def record_mutation(
        self,
        dataset_id: str,
        *,
        dataset_name: str,
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        operation: str,
        parameters: Dict[str, Any],
        columns: List[str],
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.ensure_baseline(dataset_id, df_before, dataset_name=dataset_name)
        after_hash = self._hash_df(df_after)
        with self._lock:
            state = self._histories[dataset_id]
            cursor = state["cursor"]
            parent_ver = state["versions"][cursor]
            # A tool may record its own mutation and the caller (e.g. retry-step) may
            # record the same resulting state again; identical content is not a new version.
            if parent_ver["after_hash"] == after_hash:
                return self._serialize_history_locked(state)
            # Truncate forward redo branch on new mutation
            if cursor < len(state["versions"]) - 1:
                state["versions"] = state["versions"][: cursor + 1]

            next_num = len(state["versions"]) + 1
            ver_id = f"v{next_num}"
            snap_uri = self._save_snapshot(dataset_id, ver_id, df_after)
            rec = {
                "version_id": ver_id,
                "parent_version_id": parent_ver["version_id"],
                "operation": operation,
                "parameters": parameters,
                "before_hash": parent_ver["after_hash"],
                "after_hash": after_hash,
                "rows": int(len(df_after)),
                "columns": int(len(df_after.columns)),
                "affected_columns": list(columns or []),
                "run_id": run_id,
                "timestamp": _utc_now(),
                "reversible": True,
                "snapshot_uri": snap_uri,
                "_df": df_after.copy(deep=True),
            }
            state["versions"].append(rec)
            state["cursor"] = len(state["versions"]) - 1
            return self._serialize_history_locked(state)

    @staticmethod
    def _serialize_history_locked(state: Dict[str, Any]) -> Dict[str, Any]:
        cursor = state["cursor"]
        versions_pub = [
            {k: v for k, v in ver.items() if k != "_df"}
            for ver in state["versions"]
        ]
        return {
            "dataset_id": state["dataset_id"],
            "active_version": versions_pub[cursor]["version_id"],
            "cursor": cursor,
            "can_undo": cursor > 0,
            "can_redo": cursor < len(versions_pub) - 1,
            "versions": versions_pub,
        }

    def get_history(self, dataset_id: str) -> Dict[str, Any]:
        with self._lock:
            state = self._histories.get(dataset_id)
            if state is None:
                return {
                    "dataset_id": dataset_id,
                    "active_version": "v1",
                    "cursor": 0,
                    "can_undo": False,
                    "can_redo": False,
                    "versions": [],
                }
            return self._serialize_history_locked(state)

    def _transition_cursor(self, dataset_id: str, delta: int, transition_op: str) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        with self._lock:
            state = self._histories.get(dataset_id)
            if state is None:
                return None, self.get_history(dataset_id)
            new_cursor = state["cursor"] + delta
            if new_cursor < 0 or new_cursor >= len(state["versions"]):
                return None, self._serialize_history_locked(state)
            prev_ver = state["versions"][state["cursor"]]
            target_ver = state["versions"][new_cursor]
            state["cursor"] = new_cursor
            restored_df = target_ver["_df"].copy(deep=True)
            hist = self._serialize_history_locked(state)

        try:
            from backend.core.dataset_registry import dataset_registry
            if dataset_registry.get(dataset_id) is not None:
                dataset_registry.update_dataframe(dataset_id, restored_df)
        except Exception as exc:
            logger.warning("Failed updating dataset_registry during %s: %s", transition_op, exc)

        try:
            from backend.persistence.provenance_store import provenance_store
            provenance_store.record_event(
                dataset_id=dataset_id,
                dataset_name=state["dataset_name"],
                operation=transition_op,
                capability="version_transition",
                affected_columns=[],
                parameters={"from_version": prev_ver["version_id"], "to_version": target_ver["version_id"]},
                df_before=prev_ver["_df"],
                df_after=restored_df,
                status="SUCCESS",
                source={"type": transition_op, "from_version": prev_ver["version_id"], "to_version": target_ver["version_id"]},
                finding=f"{transition_op} restored dataset to {target_ver['version_id']} ({target_ver['operation']}).",
            )
        except Exception as exc:
            logger.warning("Failed recording provenance during %s: %s", transition_op, exc)

        return restored_df, hist

    def undo(self, dataset_id: str) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        return self._transition_cursor(dataset_id, -1, "UNDO_TRANSITION")

    def redo(self, dataset_id: str) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        return self._transition_cursor(dataset_id, +1, "REDO_TRANSITION")


run_execution_manager = RunExecutionManager()
dataset_version_manager = DatasetVersionManager()
