import os
import sys

import pytest

from backend.agent.command_manifest import CommandLimits, CommandManifest
from backend.agent.mcp_bridge import MCPBridgeError, _StdioMCPSession


def _env():
    return {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT") if key in os.environ}


def _manifest_hash(cwd):
    return CommandManifest.create(
        executable=sys.executable,
        argv=(sys.executable, "-u", "-c", "import time;time.sleep(30)"),
        cwd=str(cwd), read_paths=(str(cwd),), write_paths=(str(cwd),), env=_env(),
        stdin_mode="text",
        limits=CommandLimits(timeout_seconds=300, memory_limit_bytes=1024 * 1024 * 1024, cpu_time_seconds=300, max_processes=8),
        effect_class="non_reversible",
    ).manifest_hash


def test_stdio_mcp_refuses_unapproved_reduced_isolation(tmp_path):
    session = _StdioMCPSession("test", sys.executable, ["-V"], str(tmp_path), _env())
    with pytest.raises(MCPBridgeError, match="MCP_ISOLATION_UNAVAILABLE"):
        session._spawn()


def test_stdio_mcp_approval_is_bound_to_exact_manifest(tmp_path):
    session = _StdioMCPSession(
        "test", sys.executable, ["-V"], str(tmp_path), _env(),
        allow_reduced_isolation=True, approved_manifest_hash="0" * 64,
    )
    with pytest.raises(MCPBridgeError, match="MCP_ISOLATION_APPROVAL_REQUIRED"):
        session._spawn()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process broker")
def test_approved_stdio_mcp_is_job_owned(tmp_path):
    args = ["-u", "-c", "import time;time.sleep(30)"]
    digest = _manifest_hash(tmp_path)
    session = _StdioMCPSession(
        "test", sys.executable, args, str(tmp_path), _env(),
        allow_reduced_isolation=True, approved_manifest_hash=digest,
    )
    session._spawn()
    try:
        assert session._proc is not None
        assert session._proc.job_enforced is True
        assert session._proc.isolation_mode == "reduced_isolation"
    finally:
        session.close()

