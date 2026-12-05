"""Windows process isolation adapter used only through CommandBroker.

AppContainer is feature-detected. The reduced adapter never activates without
an explicit caller grant and always reports that it is not a filesystem/network
security boundary.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from typing import IO, Literal

from backend.agent.command_manifest import CommandManifest
from backend.agent.windows_native import (
    JobOwnedProcess,
    WindowsNativeUnavailable,
    appcontainer_api_available,
    launch_job_owned,
)

IsolationMode = Literal["appcontainer", "reduced_isolation"]


class SandboxUnavailableError(RuntimeError):
    pass


@dataclass
class SandboxedProcess:
    owned: JobOwnedProcess
    isolation_mode: IsolationMode
    manifest_hash: str
    job_enforced: bool
    warning: str | None = None

    @property
    def pid(self) -> int:
        return self.owned.process.pid

    @property
    def process(self):
        return self.owned.process

    @property
    def stdin(self) -> IO[str] | None:
        return self.process.stdin

    @property
    def stdout(self) -> IO[str] | None:
        return self.process.stdout

    @property
    def stderr(self) -> IO[str] | None:
        return self.process.stderr

    @property
    def returncode(self) -> int | None:
        return self.process.returncode

    def communicate(self, *args: object, **kwargs: object):
        try:
            return self.process.communicate(*args, **kwargs)
        finally:
            if self.process.poll() is not None:
                self.owned.close_job()

    def wait(self, *args: object, **kwargs: object):
        try:
            return self.process.wait(*args, **kwargs)
        finally:
            if self.process.poll() is not None:
                self.owned.close_job()

    def poll(self):
        return self.process.poll()

    def terminate_tree(self) -> None:
        if self.process.poll() is not None:
            return
        self.owned.terminate_tree()
        self.process.wait(timeout=5)
        self.owned.close_job()

    def terminate(self) -> None:
        self.terminate_tree()

    def kill(self) -> None:
        self.terminate_tree()


class WindowsSandboxRunner:
    def appcontainer_available(self) -> bool:
        return appcontainer_api_available()

    def launch(
        self,
        manifest: CommandManifest,
        *,
        allow_reduced_isolation: bool,
        background: bool = False,
        binary_streams: bool = False,
        merge_stderr: bool = True,
    ) -> SandboxedProcess:
        manifest.validate()
        if self.appcontainer_available():
            # The OS export alone is not enough: policy binding needs a native
            # adapter that is not silently substituted with an ordinary token.
            raise SandboxUnavailableError("AppContainer is present but policy-bound launch is unavailable in this build.")
        if not allow_reduced_isolation:
            raise SandboxUnavailableError(
                "AppContainer is unavailable; explicit reduced-isolation approval is required."
            )
        if sys.platform != "win32":
            raise SandboxUnavailableError("Windows isolation is unavailable on this platform.")
        try:
            owned = launch_job_owned(
                list(manifest.argv), cwd=manifest.cwd, env=manifest.sanitized_env(),
                stdin=subprocess.PIPE if (background or manifest.stdin_mode == "text") else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT if (background and merge_stderr) else subprocess.PIPE,
                text=not binary_streams,
                encoding=None if binary_streams else "utf-8",
                errors=None if binary_streams else "replace",
                bufsize=0 if binary_streams else (1 if background else -1),
                max_processes=manifest.limits.max_processes,
                memory_limit_bytes=manifest.limits.memory_limit_bytes,
                cpu_time_seconds=manifest.limits.cpu_time_seconds,
                low_integrity=True,
                expected_executable_sha256=manifest.executable_sha256,
            )
        except WindowsNativeUnavailable as exc:
            raise SandboxUnavailableError(f"Reduced isolation could not be enforced: {exc}") from exc
        return SandboxedProcess(
            owned=owned,
            isolation_mode="reduced_isolation",
            manifest_hash=manifest.manifest_hash,
            job_enforced=True,
            warning=(
                "Reduced isolation uses low integrity plus a non-breakaway Job Object; "
                "filesystem and network allowlists are not AppContainer-enforced."
            ),
        )


sandbox_runner = WindowsSandboxRunner()
