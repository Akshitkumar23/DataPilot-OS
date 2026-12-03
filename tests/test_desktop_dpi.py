import dataclasses
import time

import pytest

from backend.desktop.capture import (
    CaptureError,
    CaptureGrantRegistry,
    CaptureUnavailable,
    ProviderCapture,
    TargetCaptureService,
    resolve_physical_point,
)
from backend.desktop.contracts import Bounds, DesktopObservation
from tests.test_desktop_contracts import window


def observed(target=None, *, revision=1):
    return DesktopObservation(
        observation_id="obs-1",
        revision=revision,
        window=target or window(),
        tree_hash="c" * 64,
        observed_at=time.time(),
    )


class Provider:
    def __init__(self, target, bounds=None):
        self.target = target
        self.bounds = bounds or target.bounds

    def capture_window(self, _target):
        return ProviderCapture(image=b"real-png-bytes", target=self.target, bounds=self.bounds)


def test_capture_grant_is_exact_one_use_and_hashes_local_bytes():
    observation = observed()
    registry = CaptureGrantRegistry(secret=b"x" * 32)
    grant = registry.issue(observation, approval_id="approval-1")
    result = TargetCaptureService(registry, Provider(observation.window)).capture(grant, observation)
    assert result.byte_count == len(b"real-png-bytes")
    assert len(result.sha256) == 64
    with pytest.raises(CaptureError, match="already consumed"):
        TargetCaptureService(registry, Provider(observation.window)).capture(grant, observation)


def test_capture_never_falls_back_to_primary_screen():
    observation = observed()
    registry = CaptureGrantRegistry()
    grant = registry.issue(observation, approval_id="approval-1")
    with pytest.raises(CaptureUnavailable, match="capture_unavailable"):
        TargetCaptureService(registry).capture(grant, observation)


def test_moved_or_wrong_window_capture_is_rejected():
    observation = observed()
    registry = CaptureGrantRegistry()
    grant = registry.issue(observation, approval_id="approval-1")
    moved = dataclasses.replace(observation.window, bounds=Bounds(100, 100, 900, 700))
    with pytest.raises(CaptureError, match="moved"):
        TargetCaptureService(registry, Provider(observation.window)).capture(grant, observed(moved))
    registry = CaptureGrantRegistry()
    grant = registry.issue(observation, approval_id="approval-2")
    wrong = dataclasses.replace(observation.window, pid=999)
    with pytest.raises(CaptureError, match="different target"):
        TargetCaptureService(registry, Provider(wrong)).capture(grant, observation)


@pytest.mark.parametrize("dpi", [96, 120, 144])
def test_target_relative_physical_point_is_dpi_independent(dpi):
    target = window(bounds=Bounds(200, 100, 1000, 700), dpi_x=dpi, dpi_y=dpi)
    observation = observed(target)
    point = resolve_physical_point(
        observation,
        relative_x=50,
        relative_y=25,
        expected_target=target,
        expected_observation_id="obs-1",
        expected_revision=1,
        foreground_matches=True,
        strong_approval_id="approval-1",
    )
    assert point == (250, 125)


def test_pointer_refuses_outside_stale_or_nonforeground_target():
    target = window(bounds=Bounds(0, 0, 100, 100), dpi_x=120, dpi_y=120)
    observation = observed(target)
    common = dict(
        observation=observation,
        relative_x=99,
        relative_y=99,
        expected_target=target,
        expected_observation_id="obs-1",
        expected_revision=1,
        foreground_matches=True,
        strong_approval_id="approval-1",
    )
    assert resolve_physical_point(**common) == (99, 99)
    with pytest.raises(CaptureError, match="outside"):
        resolve_physical_point(**{**common, "relative_x": 100})
    with pytest.raises(CaptureError, match="stale"):
        resolve_physical_point(**{**common, "expected_revision": 2})
    with pytest.raises(CaptureError, match="not foreground"):
        resolve_physical_point(**{**common, "foreground_matches": False})
