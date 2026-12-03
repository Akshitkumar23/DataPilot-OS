import dataclasses

import pytest

from backend.desktop.contracts import ActionKind, DesktopAction, DesktopSelector, EffectClass
from backend.desktop.policy import DesktopLease, DesktopPolicy, PolicyDecision
from tests.test_desktop_contracts import observation, window


def action(effect=EffectClass.REVERSIBLE, kind=ActionKind.INVOKE, **changes):
    values = dict(
        action_id="a1",
        observation_id="o1",
        observation_revision=1,
        target=window(),
        kind=kind,
        effect=effect,
        selector=DesktopSelector(automation_id="target", control_type="Button"),
        postcondition={"enabled": False},
    )
    values.update(changes)
    return DesktopAction(**values)


@pytest.mark.parametrize(
    "effect,expected",
    [
        (EffectClass.UNKNOWN, PolicyDecision.REFUSE),
        (EffectClass.CREDENTIAL, PolicyDecision.REFUSE),
        (EffectClass.DESTRUCTIVE, PolicyDecision.CONFIRM),
        (EffectClass.EXTERNAL, PolicyDecision.CONFIRM),
    ],
)
def test_model_cannot_downgrade_sensitive_effects(effect, expected):
    proposed = action(effect)
    result = DesktopPolicy().evaluate(proposed, observation(proposed.target), mode="act")
    assert result.decision is expected


def test_changed_target_ambiguous_selector_and_secure_desktop_refuse():
    policy = DesktopPolicy()
    assert policy.evaluate(action(), observation(window(pid=999)), mode="act").decision is PolicyDecision.REFUSE
    assert policy.evaluate(action(), observation(), mode="act", selector_match_count=2).decision is PolicyDecision.REFUSE
    secure = dataclasses.replace(observation(), secure_desktop=True)
    assert policy.evaluate(action(), secure, mode="act").decision is PolicyDecision.REFUSE


def test_plan_mutation_and_pointer_require_confirmation():
    policy = DesktopPolicy()
    proposed = action()
    assert policy.evaluate(proposed, observation(proposed.target), mode="plan").decision is PolicyDecision.CONFIRM
    pointer = action(kind=ActionKind.POINTER, target_relative_point=(3, 4), selector=None)
    result = policy.evaluate(pointer, observation(pointer.target), mode="act")
    assert result.decision is PolicyDecision.CONFIRM
    assert result.requires_strong_approval


def test_single_writer_lease_rejects_concurrent_owner():
    assert DesktopLease.acquire("first")
    try:
        assert not DesktopLease.acquire("second")
        with pytest.raises(PermissionError):
            DesktopLease.release("second")
    finally:
        DesktopLease.release("first")
