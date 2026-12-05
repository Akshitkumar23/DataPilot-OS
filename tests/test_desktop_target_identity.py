import json
import io
import subprocess
import sys
import time

import pytest

from backend.desktop.broker import DesktopBroker, DesktopBrokerError
from backend.desktop.uia import AmbiguousSelector, TargetChanged
from backend.desktop.worker import ProtocolError, WorkerServer, decode_frame


class FakeAdapter:
    def list_windows(self):
        return [{"hwnd": 1}]

    def inspect_window(self, target):
        if target.get("process_started_at") != 10.0:
            raise TargetChanged("target identity changed")
        return {"observation": {"observation_id": "o1"}, "elements": []}

    def interact(self, params):
        if params.get("selector_match_count", 1) != 1:
            raise AmbiguousSelector("selector is ambiguous")
        if not params.get("foreground", True):
            raise TargetChanged("focus was stolen")
        return {"executed": True, "postcondition_met": True}

    def wait_for_state(self, params):
        return {"matched": True}


def request(method, params=None):
    return {
        "version": 1,
        "id": "request-1",
        "method": method,
        "params": params or {},
    }


@pytest.mark.parametrize("method", ["eval", "exec", "shell", "__getattribute__", "click_anywhere"])
def test_protocol_rejects_undeclared_methods(method):
    raw = json.dumps(request(method)).encode()
    with pytest.raises(ProtocolError):
        decode_frame(raw)


def test_worker_rejects_reused_hwnd_and_focus_theft():
    server = WorkerServer(adapter_factory=FakeAdapter)
    with pytest.raises(TargetChanged):
        server.dispatch(request("inspect_window", {"target": {"hwnd": 1, "process_started_at": 11.0}}))
    with pytest.raises(TargetChanged):
        server.dispatch(request("interact", {"foreground": False}))


def test_worker_rejects_ambiguous_selector():
    server = WorkerServer(adapter_factory=FakeAdapter)
    with pytest.raises(AmbiguousSelector):
        server.dispatch(request("interact", {"selector_match_count": 2}))


def test_real_worker_ping_uses_fixed_protocol():
    result = DesktopBroker(timeout_seconds=5).request("ping")
    assert result["protocol_version"] == 1
    assert isinstance(result["pid"], int)


def test_broker_rejects_method_before_worker_launch():
    with pytest.raises(DesktopBrokerError, match="not allowed"):
        DesktopBroker().request("shell", {"command": "whoami"})


def test_broker_timeout_terminates_worker(monkeypatch):
    class HungProcess:
        killed = False
        stdin = io.BytesIO()
        stdout = io.BytesIO()
        stderr = io.BytesIO()

        def poll(self):
            return None

        def kill(self):
            self.killed = True

        def wait(self, **_kwargs):
            return 0

    process = HungProcess()
    class Owned:
        def __init__(self):
            self.process = process

        def terminate_tree(self):
            process.kill()

        def close_job(self):
            pass

    monkeypatch.setattr("backend.desktop.broker.launch_job_owned", lambda *_args, **_kwargs: Owned())
    with pytest.raises(DesktopBrokerError, match="timed out"):
        DesktopBroker(timeout_seconds=0.1).request("ping")
    assert process.killed
