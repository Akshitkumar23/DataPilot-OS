"""Deterministic desktop risk policy and single-writer lease."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from dataclasses import dataclass
from enum import Enum

from .contracts import ActionKind, DesktopAction, DesktopObservation, EffectClass


class PolicyDecision(str, Enum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    REFUSE = "refuse"


@dataclass(frozen=True)
class ActionBudget:
    max_actions: int = 8
    max_seconds: int = 60
    max_no_progress: int = 2
    max_stale_retries: int = 1
    max_focus_retries: int = 1


def validate_postcondition(value: object) -> None:
    """Accept only the deterministic predicates implemented by the UIA worker."""
    if not isinstance(value, dict) or not value:
        raise ValueError("desktop actions require a typed postcondition")
    keys = set(value)
    if keys == {"tree_changed"} and isinstance(value["tree_changed"], bool):
        return
    if keys == {"property", "equals"} and isinstance(value["property"], str) and value["property"].strip():
        return
    raise ValueError("unsupported desktop postcondition contract")


@dataclass(frozen=True)
class PolicyResult:
    decision: PolicyDecision
    reason: str
    requires_strong_approval: bool = False


class DesktopPolicy:
    """Policy can only increase risk relative to the model declaration."""

    _DIRECT_ACT_KINDS = {
        ActionKind.INSPECT,
        ActionKind.WAIT,
        ActionKind.FOCUS,
        ActionKind.SCROLL,
        ActionKind.CAPTURE,
    }

    def evaluate(
        self,
        action: DesktopAction,
        observation: DesktopObservation,
        *,
        mode: str,
        selector_match_count: int = 1,
        foreground_identity_matches: bool = True,
        password_field: bool = False,
        unexpected_modal: bool = False,
        higher_integrity_target: bool = False,
    ) -> PolicyResult:
        if mode not in {"plan", "act"}:
            return PolicyResult(PolicyDecision.REFUSE, "unknown execution mode")
        if action.target.identity != observation.window.identity:
            return PolicyResult(PolicyDecision.REFUSE, "target identity changed")
        if action.observation_id != observation.observation_id or action.observation_revision != observation.revision:
            return PolicyResult(PolicyDecision.REFUSE, "observation is stale")
        if observation.locked_desktop or observation.secure_desktop:
            return PolicyResult(PolicyDecision.REFUSE, "interactive desktop is unavailable")
        if higher_integrity_target or observation.window.elevated:
            return PolicyResult(PolicyDecision.REFUSE, "higher-integrity targets are not controllable")
        if password_field or action.effect is EffectClass.CREDENTIAL:
            return PolicyResult(PolicyDecision.REFUSE, "credential surfaces are never automated")
        if selector_match_count != 1:
            return PolicyResult(PolicyDecision.REFUSE, "selector is ambiguous or missing")
        if unexpected_modal or observation.modal_present:
            return PolicyResult(PolicyDecision.CONFIRM, "an unexpected modal changed the surface", True)
        if not foreground_identity_matches and action.kind not in {ActionKind.INSPECT, ActionKind.WAIT, ActionKind.CAPTURE}:
            return PolicyResult(PolicyDecision.REFUSE, "target is no longer foreground")
        if action.effect is EffectClass.UNKNOWN:
            return PolicyResult(PolicyDecision.REFUSE, "unknown effects fail closed")
        if action.consequential:
            return PolicyResult(PolicyDecision.CONFIRM, "consequential action requires confirmation", True)
        if action.target_relative_point is not None or action.kind is ActionKind.POINTER:
            return PolicyResult(PolicyDecision.CONFIRM, "physical input requires exact approval", True)
        if action.effect in {EffectClass.DESTRUCTIVE, EffectClass.EXTERNAL}:
            return PolicyResult(PolicyDecision.CONFIRM, "high-impact effect requires confirmation", True)
        if mode == "plan" and action.effect is not EffectClass.READ_ONLY:
            return PolicyResult(PolicyDecision.CONFIRM, "Plan mode requires confirmation for mutation")
        if action.kind in self._DIRECT_ACT_KINDS or action.effect in {
            EffectClass.READ_ONLY,
            EffectClass.REVERSIBLE,
        }:
            return PolicyResult(PolicyDecision.ALLOW, "deterministic policy allows this action")
        return PolicyResult(PolicyDecision.CONFIRM, "unclassified mutation requires confirmation", True)


class DesktopLease:
    """Single desktop writer backed by a Windows named mutex."""

    _lock = threading.Lock()
    _owner: str | None = None
    _acquired_at: float | None = None
    _handle: int | None = None
    _mutex_name = r"Local\DataPilotDesktopAutomationWriter"

    @classmethod
    def _acquire_os_mutex(cls, blocking: bool) -> bool:
        if os.name != "nt":
            return cls._lock.acquire(blocking=blocking)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        handle = kernel32.CreateMutexW(None, False, cls._mutex_name)
        if not handle:
            raise OSError(ctypes.get_last_error(), "CreateMutexW failed")
        timeout_ms = 0xFFFFFFFF if blocking else 0
        result = kernel32.WaitForSingleObject(handle, timeout_ms)
        if result not in {0x00000000, 0x00000080}:  # acquired or abandoned
            kernel32.CloseHandle(handle)
            return False
        cls._handle = int(handle)
        return True

    @classmethod
    def _release_os_mutex(cls) -> None:
        if os.name != "nt":
            cls._lock.release()
            return
        handle, cls._handle = cls._handle, None
        if handle is None:
            return
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.ReleaseMutex(ctypes.c_void_p(handle))
        kernel32.CloseHandle(ctypes.c_void_p(handle))

    @classmethod
    def acquire(cls, owner: str, *, blocking: bool = False) -> bool:
        if not owner:
            raise ValueError("owner is required")
        if cls._owner == owner:
            return True
        if cls._owner is not None:
            return False
        acquired = cls._acquire_os_mutex(blocking)
        if acquired:
            cls._owner = owner
            cls._acquired_at = time.monotonic()
        return acquired

    @classmethod
    def release(cls, owner: str) -> None:
        if cls._owner != owner:
            raise PermissionError("desktop lease belongs to another owner")
        cls._owner = None
        cls._acquired_at = None
        cls._release_os_mutex()

    @classmethod
    def owner(cls) -> str | None:
        return cls._owner
