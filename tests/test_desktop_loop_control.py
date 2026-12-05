from __future__ import annotations

import time
import multiprocessing
import os
from dataclasses import asdict

import pytest

from backend.desktop.contracts import Bounds, DesktopObservation, DesktopWindowRef
from backend.desktop.policy import DesktopLease
from backend.desktop.service import DesktopService


def _hold_named_desktop_lease(ready, release):
    from backend.desktop.policy import DesktopLease as ChildLease
    ready.put(ChildLease.acquire("child-run"))
    release.wait(10)
    if ChildLease.owner() == "child-run":
        ChildLease.release("child-run")


def target() -> DesktopWindowRef:
    return DesktopWindowRef(
        hwnd=901, pid=902, process_started_at=100.0,
        executable_path=r"C:\Program Files\Example\app.exe", executable_sha256=None,
        title_snapshot="Example", bounds=Bounds(0, 0, 800, 600), monitor_id="display-1",
        dpi_x=96, dpi_y=96, integrity_level="medium",
    )


class FakeBroker:
    def __init__(self, *, postcondition_met: bool = True):
        self.sequence = 0
        self.postcondition_met = postcondition_met
        self.interactions = 0

    def _observation(self):
        self.sequence += 1
        return asdict(DesktopObservation(
            observation_id=f"obs-{self.sequence}", revision=self.sequence,
            window=target(), tree_hash=f"{self.sequence:064x}", observed_at=time.time(),
        ))

    def request(self, method, params):
        if method == "inspect_window":
            return {
                "observation": self._observation(),
                "elements": [{"automation_id": "go", "control_type": "Button", "password": False}],
            }
        if method == "interact":
            self.interactions += 1
            return {
                "executed": True,
                "postcondition_met": self.postcondition_met,
                "after_observation": self._observation(),
            }
        if method == "wait_for_state":
            return {"matched": False}
        if method == "list_windows":
            return [asdict(target())]
        raise AssertionError(method)


def action(observation):
    return {
        "action_id": f"action-{observation['revision']}",
        "observation_id": observation["observation_id"],
        "observation_revision": observation["revision"],
        "target": observation["window"],
        "kind": "invoke",
        "effect": "reversible",
        "selector": {"automation_id": "go", "control_type": "Button"},
        "postcondition": {"tree_changed": True},
    }


@pytest.fixture(autouse=True)
def release_desktop_lease():
    yield
    owner = DesktopLease.owner()
    if owner:
        DesktopLease.release(owner)


def service(tmp_path, broker=None):
    return DesktopService(broker=broker or FakeBroker(), state_path=tmp_path / "desktop-runs.json")


def inspect_for(svc, run_id):
    return svc.inspect(asdict(target()), run_id=run_id)["observation"]


def test_two_mutating_runs_cannot_interleave(tmp_path):
    svc = service(tmp_path)
    first = inspect_for(svc, "run-1")
    second = inspect_for(svc, "run-2")
    svc.interact(action(first), run_id="run-1", approval_verified=True)
    with pytest.raises(PermissionError, match="owned by another run"):
        svc.interact(action(second), run_id="run-2", approval_verified=True)


@pytest.mark.skipif(os.name != "nt", reason="Windows named mutex contract")
def test_writer_lease_is_enforced_across_processes():
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Queue()
    release = ctx.Event()
    process = ctx.Process(target=_hold_named_desktop_lease, args=(ready, release))
    process.start()
    try:
        assert ready.get(timeout=10) is True
        assert DesktopLease.acquire("parent-run") is False
    finally:
        release.set()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
    assert process.exitcode == 0


@pytest.mark.skipif(os.name != "nt", reason="Windows named mutex contract")
def test_writer_lease_is_abandoned_when_owner_process_dies():
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Queue()
    release = ctx.Event()
    process = ctx.Process(target=_hold_named_desktop_lease, args=(ready, release))
    process.start()
    assert ready.get(timeout=10) is True
    process.kill()
    process.join(timeout=10)
    assert DesktopLease.acquire("recovered-run") is True
    DesktopLease.release("recovered-run")


def test_ninth_action_fails_before_worker_input(tmp_path):
    broker = FakeBroker()
    svc = service(tmp_path, broker)
    for _ in range(8):
        observed = inspect_for(svc, "bounded")
        svc.interact(action(observed), run_id="bounded", approval_verified=True)
    observed = inspect_for(svc, "bounded")
    with pytest.raises(PermissionError, match="count budget"):
        svc.interact(action(observed), run_id="bounded", approval_verified=True)
    assert broker.interactions == 8


def test_late_and_no_progress_runs_fail_before_input(tmp_path):
    broker = FakeBroker()
    svc = service(tmp_path, broker)
    observed = inspect_for(svc, "late")
    svc._runs["late"]["started_at"] = time.time() - 61
    svc._persist()
    with pytest.raises(PermissionError, match="time budget"):
        svc.interact(action(observed), run_id="late", approval_verified=True)
    assert broker.interactions == 0

    observed = inspect_for(svc, "stalled")
    svc.wait({"target": observed["window"], "timeout_seconds": 0.1}, run_id="stalled")
    svc.wait({"target": observed["window"], "timeout_seconds": 0.1}, run_id="stalled")
    with pytest.raises(PermissionError, match="no progress"):
        svc.interact(action(observed), run_id="stalled", approval_verified=True)
    assert broker.interactions == 0


def test_one_action_per_observation_and_typed_postcondition(tmp_path):
    broker = FakeBroker()
    svc = service(tmp_path, broker)
    observed = inspect_for(svc, "one-action")
    malformed = action(observed)
    malformed["postcondition"] = {"please": "look right"}
    with pytest.raises(ValueError, match="postcondition"):
        svc.interact(malformed, run_id="one-action", approval_verified=True)
    svc.interact(action(observed), run_id="one-action", approval_verified=True)
    with pytest.raises(PermissionError, match="one action"):
        svc.interact(action(observed), run_id="one-action", approval_verified=True)
    assert broker.interactions == 1


def test_worker_failure_is_uncertain_and_releases_lease(tmp_path):
    class BrokenBroker(FakeBroker):
        def request(self, method, params):
            if method == "interact":
                raise RuntimeError("worker died")
            return super().request(method, params)

    svc = service(tmp_path, BrokenBroker())
    observed = inspect_for(svc, "crashed")
    with pytest.raises(RuntimeError, match="worker died"):
        svc.interact(action(observed), run_id="crashed", approval_verified=True)
    assert DesktopLease.owner() is None
    assert svc.inspect_run("crashed")["status"] == "needs_attention"


def test_restart_marks_interrupted_run_needs_attention(tmp_path):
    state_path = tmp_path / "desktop-runs.json"
    first = DesktopService(broker=FakeBroker(), state_path=state_path)
    inspect_for(first, "interrupted")
    first._runs["interrupted"]["status"] = "dispatching"
    first._runs["interrupted"]["action_in_flight"] = True
    first._persist()

    restarted = DesktopService(broker=FakeBroker(), state_path=state_path)
    state = restarted.inspect_run("interrupted")
    assert state["status"] == "needs_attention"
    with pytest.raises(PermissionError, match="needs attention"):
        inspect_for(restarted, "interrupted")


def test_explicit_close_releases_writer(tmp_path):
    svc = service(tmp_path)
    observed = inspect_for(svc, "closing")
    svc.interact(action(observed), run_id="closing", approval_verified=True)
    assert DesktopLease.owner() == "closing"
    assert svc.close_run("closing", status="cancelled")["status"] == "cancelled"
    assert DesktopLease.owner() is None


def test_terminal_owner_is_reaped_before_next_run(tmp_path):
    svc = service(tmp_path)
    first = inspect_for(svc, "finished")
    svc.interact(action(first), run_id="finished", approval_verified=True)
    svc._runs["finished"]["status"] = "cancelled"
    svc._persist()
    second = inspect_for(svc, "next")
    svc.interact(action(second), run_id="next", approval_verified=True)
    assert DesktopLease.owner() == "next"

