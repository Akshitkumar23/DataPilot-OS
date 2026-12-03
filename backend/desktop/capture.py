"""One-use, target-bound capture grants and DPI-safe pointer validation."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from dataclasses import asdict, dataclass
from threading import Lock
from typing import Protocol

from .contracts import Bounds, DesktopObservation, DesktopWindowRef


class CaptureError(RuntimeError):
    pass


class CaptureUnavailable(CaptureError):
    pass


@dataclass(frozen=True)
class CaptureGrant:
    grant_id: str
    target: DesktopWindowRef
    observation_id: str
    observation_revision: int
    bounds: Bounds
    expires_at: float
    approval_id: str
    signature: str


@dataclass(frozen=True)
class ProviderCapture:
    image: bytes
    target: DesktopWindowRef
    bounds: Bounds
    mime_type: str = "image/png"


@dataclass(frozen=True)
class ValidatedCapture:
    grant_id: str
    sha256: str
    byte_count: int
    mime_type: str


class WindowCaptureProvider(Protocol):
    def capture_window(self, target: DesktopWindowRef) -> ProviderCapture: ...


class CaptureGrantRegistry:
    """Single-use authorization; durable approval binding is supplied by Plan 26.3."""

    def __init__(self, secret: bytes | None = None) -> None:
        self._secret = secret or secrets.token_bytes(32)
        self._grants: dict[str, CaptureGrant] = {}
        self._lock = Lock()

    def _signature(self, payload: dict) -> str:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hmac.new(self._secret, encoded, hashlib.sha256).hexdigest()

    def issue(self, observation: DesktopObservation, *, approval_id: str, ttl_seconds: float = 30.0) -> CaptureGrant:
        if not approval_id:
            raise CaptureError("capture requires an exact approval binding")
        if observation.locked_desktop or observation.secure_desktop or observation.window.elevated:
            raise CaptureError("capture target is not safely accessible")
        grant_id = secrets.token_urlsafe(24)
        expires_at = time.time() + min(max(float(ttl_seconds), 0.1), 60.0)
        payload = {
            "grant_id": grant_id,
            "target_identity": observation.window.identity,
            "observation_id": observation.observation_id,
            "observation_revision": observation.revision,
            "bounds": asdict(observation.window.bounds),
            "expires_at": expires_at,
            "approval_id": approval_id,
        }
        grant = CaptureGrant(
            grant_id=grant_id,
            target=observation.window,
            observation_id=observation.observation_id,
            observation_revision=observation.revision,
            bounds=observation.window.bounds,
            expires_at=expires_at,
            approval_id=approval_id,
            signature=self._signature(payload),
        )
        with self._lock:
            self._grants[grant_id] = grant
        return grant

    def consume(self, grant: CaptureGrant, observation: DesktopObservation) -> None:
        with self._lock:
            stored = self._grants.pop(grant.grant_id, None)
        if stored is None or not hmac.compare_digest(stored.signature, grant.signature):
            raise CaptureError("capture grant is invalid or already consumed")
        if time.time() > grant.expires_at:
            raise CaptureError("capture grant expired")
        if observation.observation_id != grant.observation_id or observation.revision != grant.observation_revision:
            raise CaptureError("capture observation changed")
        if observation.window.identity != grant.target.identity or observation.window.bounds != grant.bounds:
            raise CaptureError("capture target moved, resized, or changed")


class TargetCaptureService:
    def __init__(self, registry: CaptureGrantRegistry, provider: WindowCaptureProvider | None = None) -> None:
        self.registry = registry
        self.provider = provider

    def capture(self, grant: CaptureGrant, observation: DesktopObservation) -> ValidatedCapture:
        self.registry.consume(grant, observation)
        if self.provider is None:
            raise CaptureUnavailable("capture_unavailable: no target-window provider is configured")
        result = self.provider.capture_window(grant.target)
        if result.target.identity != grant.target.identity or result.bounds != grant.bounds:
            raise CaptureError("capture provider returned a different target or bounds")
        if not result.image:
            raise CaptureError("capture provider returned no image")
        return ValidatedCapture(
            grant_id=grant.grant_id,
            sha256=hashlib.sha256(result.image).hexdigest(),
            byte_count=len(result.image),
            mime_type=result.mime_type,
        )


def resolve_physical_point(
    observation: DesktopObservation,
    *,
    relative_x: int,
    relative_y: int,
    expected_target: DesktopWindowRef,
    expected_observation_id: str,
    expected_revision: int,
    foreground_matches: bool,
    strong_approval_id: str,
) -> tuple[int, int]:
    """Convert target-relative physical pixels only after exact target revalidation."""
    if not strong_approval_id:
        raise CaptureError("coordinate input requires strong approval")
    if observation.window.identity != expected_target.identity:
        raise CaptureError("pointer target identity changed")
    if observation.observation_id != expected_observation_id or observation.revision != expected_revision:
        raise CaptureError("pointer observation is stale")
    if not foreground_matches:
        raise CaptureError("pointer target is not foreground")
    if observation.locked_desktop or observation.secure_desktop or observation.window.elevated:
        raise CaptureError("pointer target is not safely accessible")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in (relative_x, relative_y)):
        raise CaptureError("pointer coordinates must be physical integer pixels")
    bounds = observation.window.bounds
    if not 0 <= relative_x < bounds.width or not 0 <= relative_y < bounds.height:
        raise CaptureError("pointer coordinate is outside the target")
    return bounds.left + relative_x, bounds.top + relative_y
