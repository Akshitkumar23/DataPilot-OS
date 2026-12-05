"""
DataPilot OS — Dynamic Agent Task Checklist Manager.
Tracks ordered, run-scoped task checklists with arbitrary dynamic step counts (1..N).
Thread-safe snapshot store with strict title and status validation.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Literal, Mapping, Sequence, Tuple, Union

from pydantic import BaseModel, ConfigDict, field_validator

TaskStepStatus = Literal["pending", "in_progress", "done", "skipped", "failed"]
VALID_TASK_STEP_STATUSES: Tuple[str, ...] = (
    "pending",
    "in_progress",
    "done",
    "skipped",
    "failed",
)


class TaskStep(BaseModel):
    """Single validated checklist item with a normalized title and lifecycle status."""

    model_config = ConfigDict(extra="ignore")

    title: str
    status: TaskStepStatus = "pending"

    @field_validator("title", mode="before")
    @classmethod
    def _validate_title(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Step title must be a non-empty string.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Step title must be a non-empty string.")
        return cleaned

    @field_validator("status", mode="before")
    @classmethod
    def _validate_status(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(
                f"Invalid step status: expected one of {', '.join(VALID_TASK_STEP_STATUSES)}."
            )
        cleaned = value.strip().lower()
        if cleaned not in VALID_TASK_STEP_STATUSES:
            raise ValueError(
                f"Invalid step status '{value}'. Must be one of: {', '.join(VALID_TASK_STEP_STATUSES)}."
            )
        return cleaned

    def to_dict(self) -> Dict[str, str]:
        return {"title": self.title, "status": self.status}


class TaskChecklistManager:
    """Thread-safe manager storing dynamic 1..N task checklists per run_id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._checklists: Dict[str, List[Dict[str, str]]] = {}

    @staticmethod
    def _normalize_run_id(run_id: str) -> str:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string.")
        return run_id.strip()

    def set_steps(
        self,
        run_id: str,
        steps: Sequence[Union[Mapping[str, Any], TaskStep]],
    ) -> List[Dict[str, str]]:
        """Validate, normalize, and store an ordered snapshot of 1..N steps for run_id."""
        key = self._normalize_run_id(run_id)
        if not isinstance(steps, (list, tuple)):
            raise ValueError("steps must be a list of step dictionaries.")

        normalized: List[Dict[str, str]] = []
        for raw_step in steps:
            if isinstance(raw_step, TaskStep):
                step = raw_step
            elif isinstance(raw_step, Mapping):
                step = TaskStep.model_validate(dict(raw_step))
            else:
                raise ValueError("Each step must be a mapping with 'title' and 'status'.")
            normalized.append(step.to_dict())

        with self._lock:
            self._checklists[key] = [dict(item) for item in normalized]

        return [dict(item) for item in normalized]

    def get_steps(self, run_id: str) -> List[Dict[str, str]]:
        """Return a defensive copy of the current checklist steps for run_id."""
        if not isinstance(run_id, str) or not run_id.strip():
            return []
        key = run_id.strip()
        with self._lock:
            snapshot = self._checklists.get(key, [])
            return [dict(item) for item in snapshot]

    def clear_steps(self, run_id: str) -> None:
        """Remove any stored checklist for run_id."""
        if not isinstance(run_id, str) or not run_id.strip():
            return
        key = run_id.strip()
        with self._lock:
            self._checklists.pop(key, None)


task_checklist_manager = TaskChecklistManager()

__all__ = [
    "TaskStepStatus",
    "VALID_TASK_STEP_STATUSES",
    "TaskStep",
    "TaskChecklistManager",
    "task_checklist_manager",
]
