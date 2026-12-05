import os
import sys
import time

import psutil
import pytest

from backend.agent.command_broker import command_broker
from backend.agent.command_manifest import CommandLimits, CommandManifest


pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object test")


def _env():
    return {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT") if key in os.environ}


def _manifest(tmp_path, code, **limit_overrides):
    limits = CommandLimits(**limit_overrides) if limit_overrides else CommandLimits(timeout_seconds=30)
    return CommandManifest.create(
        executable=sys.executable,
        argv=(sys.executable, "-c", code),
        cwd=str(tmp_path),
        read_paths=(str(tmp_path),),
        env=_env(),
        stdin_mode="text",
        limits=limits,
    )


def test_reduced_process_is_low_integrity_and_job_owned(tmp_path):
    result = command_broker.run(_manifest(tmp_path, "print('ok')"), allow_reduced_isolation=True)
    assert result.ok
    assert result.job_enforced is True
    assert result.isolation_mode == "reduced_isolation"
    assert "low integrity" in (result.warning or "").lower()


def test_low_integrity_cannot_write_normal_workspace(tmp_path):
    target = tmp_path / "blocked.txt"
    code = (
        "from pathlib import Path; import sys; "
        f"p=Path({str(target)!r}); "
        "\ntry: p.write_text('x'); print('wrote')"
        "\nexcept PermissionError: print('denied')"
    )
    result = command_broker.run(_manifest(tmp_path, code), allow_reduced_isolation=True)
    assert result.stdout.strip() == "denied"
    assert not target.exists()


def test_cancel_terminates_child_and_grandchild(tmp_path):
    code = (
        "import subprocess,sys,time; "
        "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); "
        "print(p.pid, flush=True); time.sleep(30)"
    )
    proc = command_broker.start(_manifest(tmp_path, code), allow_reduced_isolation=True)
    child_pid = int(proc.stdout.readline().strip())
    assert psutil.pid_exists(child_pid)
    proc.terminate_tree()
    deadline = time.time() + 5
    while time.time() < deadline and psutil.pid_exists(child_pid):
        time.sleep(0.05)
    assert not psutil.pid_exists(child_pid)


def test_executable_change_invalidates_manifest(tmp_path):
    target = tmp_path / "python-copy.exe"
    target.write_bytes(open(sys.executable, "rb").read())
    manifest = CommandManifest.create(
        executable=str(target), argv=(str(target), "-V"), cwd=str(tmp_path), env=_env()
    )
    with target.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(Exception, match="changed after"):
        manifest.validate()

