import dataclasses
import time

import pytest

from backend.desktop.contracts import (
    ActionKind,
    Bounds,
    ContractError,
    DesktopAction,
    DesktopObservation,
    DesktopSelector,
    DesktopWindowRef,
    EffectClass,
)


def window(**changes):
    values = dict(
        hwnd=100,
        pid=200,
        process_started_at=time.time() - 5,
        executable_path=r"C:\Program Files\Example\app.exe",
        executable_sha256="a" * 64,
        title_snapshot="Example",
        bounds=Bounds(0, 0, 800, 600),
        monitor_id="monitor-1",
        dpi_x=96,
        dpi_y=96,
        integrity_level="medium",
    )
    values.update(changes)
    return DesktopWindowRef(**values)


def test_window_identity_does_not_trust_title_or_hwnd_alone():
    first = window()
    reused = window(process_started_at=first.process_started_at + 1)
    renamed = window(
        process_started_at=first.process_started_at,
        title_snapshot="Renamed",
    )
    assert first.identity != reused.identity
    assert first.identity == renamed.identity


def test_action_hash_binds_target_observation_and_payload():
    target = window()
    action = DesktopAction(
        action_id="a1",
        observation_id="o1",
        observation_revision=2,
        target=target,
        kind=ActionKind.SET_VALUE,
        effect=EffectClass.REVERSIBLE,
        selector=DesktopSelector(automation_id="name", control_type="Edit"),
        value="safe value",
        postcondition={"value": "safe value"},
    )
    changed = dataclasses.replace(action, value="different")
    assert action.canonical_hash() != changed.canonical_hash()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Bounds(5, 5, 5, 10),
        lambda: window(hwnd=0),
        lambda: window(dpi_x=1),
        lambda: DesktopSelector(runtime_id_hint=(1, 2)),
    ],
)
def test_malformed_contracts_fail_closed(factory):
    with pytest.raises(ContractError):
        factory()


def test_postcondition_must_be_json_safe():
    with pytest.raises(ContractError):
        DesktopAction(
            action_id="a1",
            observation_id="o1",
            observation_revision=1,
            target=window(),
            kind=ActionKind.INVOKE,
            effect=EffectClass.REVERSIBLE,
            selector=DesktopSelector(automation_id="button"),
            postcondition={"bad": {1, 2}},
        )


def observation(target=None):
    return DesktopObservation(
        observation_id="o1",
        revision=1,
        window=target or window(),
        tree_hash="b" * 64,
        observed_at=time.time(),
    )
