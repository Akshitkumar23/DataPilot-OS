"""Windows process isolation adapter used only through CommandBroker.

AppContainer is feature-detected. The reduced adapter never activates without
an explicit caller grant and always reports that it is not a filesystem/network
security boundary.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import IO, Literal

from backend.agent.command_manifest import CommandManifest

IsolationMode = Literal["appcontainer", "reduced_isolation"]


class SandboxUnavailableError(RuntimeError):
    pass


@dataclass
class SandboxedProcess:
    process: subprocess.Popen[str]
    isolation_mode: IsolationMode
    manifest_hash: str
    job_enforced: bool
    warning: str | None = None

    @property
    def pid(self) -> int:
        return self.process.pid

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
        return self.process.communicate(*args, **kwargs)

    def wait(self, *args: object, **kwargs: object):
        return self.process.wait(*args, **kwargs)

    def poll(self):
        return self.process.poll()

    def terminate_tree(self) -> None:
        if self.process.poll() is not None:
            return
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(self.process.pid)],
                capture_output=True,
                check=False,
                shell=False,
            )
        else:
            self.process.kill()


class WindowsSandboxRunner:
    def appcontainer_available(self) -> bool:
        # CreateProcessInSandbox requires a platform API not shipped with the
        # current Python runtime. False is safer than pretending ordinary Popen
        # is AppContainer-isolated.
        return False

    def launch(
        self,
        manifest: CommandManifest,
        *,
        allow_reduced_isolation: bool,
        background: bool = False,
    ) -> SandboxedProcess:
        manifest.validate()
        if self.appcontainer_available():
            raise SandboxUnavailableError("AppContainer adapter is not installed in this build.")
        if not allow_reduced_isolation:
            raise SandboxUnavailableError(
                "AppContainer is unavailable; explicit reduced-isolation approval is required."
            )

        creationflags = 0
        popen_kwargs: dict[str, object] = {}
        if sys.platform == "win32":
            creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
            creationflags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            popen_kwargs["creationflags"] = creationflags
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(
            list(manifest.argv),
            cwd=manifest.cwd,
            stdin=subprocess.PIPE if (background or manifest.stdin_mode == "text") else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if background else subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1 if background else -1,
            shell=False,
            env=manifest.sanitized_env(),
            **popen_kwargs,
        )
        return SandboxedProcess(
            process=proc,
            isolation_mode="reduced_isolation",
            manifest_hash=manifest.manifest_hash,
            job_enforced=False,
            warning="Reduced isolation does not enforce filesystem or network containment.",
        )


sandbox_runner = WindowsSandboxRunner()
