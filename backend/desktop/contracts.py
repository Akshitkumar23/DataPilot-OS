"""Versioned JSON-safe contracts for desktop observations and actions."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping


CONTRACT_VERSION = 1
MAX_TEXT = 16_384


class ContractError(ValueError):
    """Raised when untrusted desktop data violates a contract."""


class ActionKind(str, Enum):
    INSPECT = "inspect"
    WAIT = "wait"
    FOCUS = "focus"
    INVOKE = "invoke"
    SET_VALUE = "set_value"
    SELECT = "select"
    EXPAND = "expand"
    SCROLL = "scroll"
    POINTER = "pointer"
    CAPTURE = "capture"


class EffectClass(str, Enum):
    READ_ONLY = "read_only"
    REVERSIBLE = "reversible"
    DESTRUCTIVE = "destructive"
    EXTERNAL = "external"
    CREDENTIAL = "credential"
    UNKNOWN = "unknown"


def _text(value: Any, name: str, *, required: bool = True) -> str:
    if not isinstance(value, str) or (required and not value.strip()):
        raise ContractError(f"{name} must be a non-empty string")
    if len(value) > MAX_TEXT:
        raise ContractError(f"{name} is too long")
    return value


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{name} must be an integer")
    if value < (0 if allow_zero else 1):
        raise ContractError(f"{name} is out of range")
    return value


@dataclass(frozen=True)
class Bounds:
    left: int
    top: int
    right: int
    bottom: int

    def __post_init__(self) -> None:
        if self.right <= self.left or self.bottom <= self.top:
            raise ContractError("bounds must have positive width and height")

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom


@dataclass(frozen=True)
class DesktopWindowRef:
    hwnd: int
    pid: int
    process_started_at: float
    executable_path: str
    executable_sha256: str | None
    title_snapshot: str
    bounds: Bounds
    monitor_id: str
    dpi_x: int
    dpi_y: int
    integrity_level: str
    elevated: bool = False
    version: int = CONTRACT_VERSION

    def __post_init__(self) -> None:
        _positive_int(self.hwnd, "hwnd")
        _positive_int(self.pid, "pid")
        if not math.isfinite(self.process_started_at) or self.process_started_at <= 0:
            raise ContractError("process_started_at is invalid")
        _text(self.executable_path, "executable_path")
        _text(self.title_snapshot, "title_snapshot", required=False)
        _text(self.monitor_id, "monitor_id")
        _text(self.integrity_level, "integrity_level")
        if self.executable_sha256 is not None and (
            len(self.executable_sha256) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in self.executable_sha256)
        ):
            raise ContractError("executable_sha256 must be a SHA-256 hex digest")
        if not 48 <= self.dpi_x <= 768 or not 48 <= self.dpi_y <= 768:
            raise ContractError("DPI is outside the supported physical range")
        if self.version != CONTRACT_VERSION:
            raise ContractError("unsupported window contract version")

    @property
    def identity(self) -> tuple[int, int, float, str]:
        return (self.hwnd, self.pid, self.process_started_at, self.executable_path.casefold())


@dataclass(frozen=True)
class DesktopSelector:
    automation_id: str | None = None
    control_type: str | None = None
    accessible_name: str | None = None
    class_name: str | None = None
    framework_id: str | None = None
    ancestor_path: tuple[str, ...] = ()
    runtime_id_hint: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        stable = (
            self.automation_id,
            self.control_type,
            self.accessible_name,
            self.class_name,
            self.framework_id,
            self.ancestor_path,
        )
        if not any(stable):
            raise ContractError("selector requires at least one stable attribute")
        for name, value in (
            ("automation_id", self.automation_id),
            ("control_type", self.control_type),
            ("accessible_name", self.accessible_name),
            ("class_name", self.class_name),
            ("framework_id", self.framework_id),
        ):
            if value is not None:
                _text(value, name)
        if len(self.ancestor_path) > 16 or len(self.runtime_id_hint) > 32:
            raise ContractError("selector path is too deep")


@dataclass(frozen=True)
class DesktopObservation:
    observation_id: str
    revision: int
    window: DesktopWindowRef
    tree_hash: str
    observed_at: float
    modal_present: bool = False
    locked_desktop: bool = False
    secure_desktop: bool = False
    version: int = CONTRACT_VERSION

    def __post_init__(self) -> None:
        _text(self.observation_id, "observation_id")
        _positive_int(self.revision, "revision", allow_zero=True)
        if len(self.tree_hash) != 64:
            raise ContractError("tree_hash must be a SHA-256 digest")
        if not math.isfinite(self.observed_at) or self.observed_at <= 0:
            raise ContractError("observed_at is invalid")
        if self.version != CONTRACT_VERSION:
            raise ContractError("unsupported observation version")


@dataclass(frozen=True)
class DesktopAction:
    action_id: str
    observation_id: str
    observation_revision: int
    target: DesktopWindowRef
    kind: ActionKind
    effect: EffectClass
    selector: DesktopSelector | None = None
    value: str | None = None
    postcondition: Mapping[str, Any] = field(default_factory=dict)
    approval_id: str | None = None
    consequential: bool = False
    target_relative_point: tuple[int, int] | None = None
    version: int = CONTRACT_VERSION

    def __post_init__(self) -> None:
        _text(self.action_id, "action_id")
        _text(self.observation_id, "observation_id")
        _positive_int(self.observation_revision, "observation_revision", allow_zero=True)
        if self.kind not in (ActionKind.INSPECT, ActionKind.WAIT, ActionKind.FOCUS, ActionKind.CAPTURE):
            if self.selector is None and self.target_relative_point is None:
                raise ContractError("interactive action requires a selector or target-relative point")
        if self.target_relative_point is not None:
            if len(self.target_relative_point) != 2 or not all(
                isinstance(v, int) and not isinstance(v, bool) for v in self.target_relative_point
            ):
                raise ContractError("target_relative_point must contain integer physical pixels")
        if self.value is not None:
            _text(self.value, "value", required=False)
        if not isinstance(self.postcondition, Mapping):
            raise ContractError("postcondition must be an object")
        try:
            json.dumps(self.postcondition, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ContractError("postcondition is not JSON-safe") from exc
        if self.version != CONTRACT_VERSION:
            raise ContractError("unsupported action version")

    def canonical_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DesktopEvidence:
    action_id: str
    action_hash: str
    before_observation_id: str
    after_observation_id: str
    before_tree_hash: str
    after_tree_hash: str
    postcondition_met: bool
    recorded_at: float = field(default_factory=time.time)
    screenshot_sha256: str | None = None
    uncertain_outcome: bool = False
    version: int = CONTRACT_VERSION

    def __post_init__(self) -> None:
        for name in ("action_id", "before_observation_id", "after_observation_id"):
            _text(getattr(self, name), name)
        for name in ("action_hash", "before_tree_hash", "after_tree_hash"):
            if len(getattr(self, name)) != 64:
                raise ContractError(f"{name} must be a SHA-256 digest")
        if self.screenshot_sha256 is not None and len(self.screenshot_sha256) != 64:
            raise ContractError("screenshot_sha256 must be a SHA-256 digest")
        if not math.isfinite(self.recorded_at) or self.recorded_at <= 0:
            raise ContractError("recorded_at is invalid")

    @property
    def may_retry(self) -> bool:
        return not self.uncertain_outcome
