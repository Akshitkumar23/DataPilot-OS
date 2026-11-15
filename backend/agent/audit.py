"""
DataPilot OS — Agent Audit Logging Engine.
Maintains an append-only, structured audit log of all agent operations,
approvals, command runs, and verification statuses with complete secret redaction.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.agent.config import agent_config
from backend.agent.security import redact_secrets


def _redact_deep(obj: Any) -> Any:
    """Recursively redacts API keys, credentials, and tokens from nested structures."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    elif isinstance(obj, dict):
        res = {}
        for k, v in obj.items():
            k_lower = str(k).lower()
            if any(term in k_lower for term in ("token", "password", "passwd", "secret", "api_key", "apikey", "credential")):
                res[k] = "[REDACTED_TOKEN]" if "token" in k_lower else "[REDACTED_SECRET]"
            else:
                res[k] = _redact_deep(v)
        return res
    elif isinstance(obj, list):
        return [_redact_deep(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(_redact_deep(v) for v in obj)
    return obj


class AgentAuditRecord(BaseModel):
    task_id: str
    trace_id: Optional[str] = None
    step_id: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation: str
    path: Optional[str] = None
    command: Optional[str] = None
    approval_status: str = "NOT_REQUIRED"  # APPROVED | AUTO_APPROVED | REJECTED | NOT_REQUIRED
    exit_code: Optional[int] = None
    status: str = "SUCCESS"  # SUCCESS | FAILED | HALTED | CANCELLED
    error_code: Optional[str] = None
    verification_status: Optional[str] = None
    model_used: Optional[str] = Field(default_factory=lambda: agent_config.PLANNER_MODEL)
    prompt_version: Optional[str] = Field(default_factory=lambda: agent_config.PROMPT_VERSION)
    schema_version: Optional[str] = Field(default_factory=lambda: agent_config.SCHEMA_VERSION)
    duration_ms: Optional[float] = None
    evidence_id: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class AgentAuditLogger:
    def __init__(self, log_path: Optional[str] = None):
        if not log_path:
            base_dir = os.getenv("DATAPILOT_DATA_DIR", os.getcwd())
            target_dir = os.path.join(base_dir, ".system_generated")
            os.makedirs(target_dir, exist_ok=True)
            self._log_path = os.path.join(target_dir, "agent_audit.jsonl")
        else:
            self._log_path = log_path
            os.makedirs(os.path.dirname(self._log_path), exist_ok=True)

        self._lock = threading.Lock()
        self._in_memory_records: List[AgentAuditRecord] = []
        self._task_traces: Dict[str, str] = {}

    def log(
        self,
        task_id: str,
        operation: str,
        path: Optional[str] = None,
        command: Optional[str] = None,
        approval_status: str = "NOT_REQUIRED",
        exit_code: Optional[int] = None,
        status: str = "SUCCESS",
        error_code: Optional[str] = None,
        verification_status: Optional[str] = None,
        trace_id: Optional[str] = None,
        step_id: Optional[str] = None,
        model_used: Optional[str] = None,
        prompt_version: Optional[str] = None,
        schema_version: Optional[str] = None,
        duration_ms: Optional[float] = None,
        evidence_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> AgentAuditRecord:
        """Records an operation with automatic recursive secret redaction."""
        if trace_id and task_id:
            self._task_traces[task_id] = trace_id
        elif not trace_id and task_id and task_id in self._task_traces:
            trace_id = self._task_traces[task_id]

        if prompt_version is None:
            prompt_version = agent_config.PROMPT_VERSION
        if schema_version is None:
            schema_version = agent_config.SCHEMA_VERSION
        if model_used is None:
            model_used = agent_config.PLANNER_MODEL

        clean_command = redact_secrets(command) if command else None
        clean_path = redact_secrets(path) if path else None
        clean_details = _redact_deep(details or {})

        record = AgentAuditRecord(
            task_id=task_id,
            trace_id=trace_id,
            step_id=step_id,
            operation=operation,
            path=clean_path,
            command=clean_command,
            approval_status=approval_status,
            exit_code=exit_code,
            status=status,
            error_code=error_code,
            verification_status=verification_status,
            model_used=model_used,
            prompt_version=prompt_version,
            schema_version=schema_version,
            duration_ms=duration_ms,
            evidence_id=evidence_id,
            details=clean_details,
        )

        with self._lock:
            self._in_memory_records.append(record)
            try:
                with open(self._log_path, "a", encoding="utf-8") as f:
                    f.write(record.model_dump_json() + "\n")
            except Exception:
                pass

        return record

    def get_records(
        self,
        limit: int = 100,
        task_id: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            records = self._in_memory_records
            if task_id:
                records = [r for r in records if r.task_id == task_id]
            if trace_id:
                records = [r for r in records if r.trace_id == trace_id]
            return [r.model_dump() for r in records[-limit:]]


# Singleton audit logger
agent_audit = AgentAuditLogger()
