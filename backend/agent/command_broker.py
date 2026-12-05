"""Single entry point for foreground and background command launches."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass

from backend.agent.command_manifest import CommandManifest
from backend.agent.windows_sandbox import SandboxedProcess, SandboxUnavailableError, sandbox_runner


@dataclass(frozen=True)
class CommandExecutionResult:
    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    isolation_mode: str
    manifest_hash: str
    duration_ms: int
    job_enforced: bool
    warning: str | None = None


class CommandBroker:
    def start(self, manifest: CommandManifest, *, allow_reduced_isolation: bool) -> SandboxedProcess:
        return sandbox_runner.launch(
            manifest,
            allow_reduced_isolation=allow_reduced_isolation,
            background=True,
        )

    def start_streaming(
        self, manifest: CommandManifest, *, allow_reduced_isolation: bool, binary: bool = True
    ) -> SandboxedProcess:
        """Start a broker-owned stdio session while retaining Job ownership."""
        return sandbox_runner.launch(
            manifest,
            allow_reduced_isolation=allow_reduced_isolation,
            background=True,
            binary_streams=binary,
            merge_stderr=False,
        )

    def run(self, manifest: CommandManifest, *, allow_reduced_isolation: bool) -> CommandExecutionResult:
        started = time.monotonic()
        proc = sandbox_runner.launch(
            manifest,
            allow_reduced_isolation=allow_reduced_isolation,
            background=False,
        )
        stdout = stderr = ""
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=manifest.limits.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.terminate_tree()
            stdout, stderr = proc.communicate()
        return CommandExecutionResult(
            ok=not timed_out and proc.returncode == 0,
            exit_code=-1 if timed_out else int(proc.returncode or 0),
            stdout=stdout or "",
            stderr=stderr or "",
            timed_out=timed_out,
            isolation_mode=proc.isolation_mode,
            manifest_hash=proc.manifest_hash,
            duration_ms=int((time.monotonic() - started) * 1000),
            job_enforced=proc.job_enforced,
            warning=proc.warning,
        )


command_broker = CommandBroker()

__all__ = ["CommandBroker", "CommandExecutionResult", "SandboxUnavailableError", "command_broker"]
