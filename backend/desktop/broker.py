"""Timeout-bound broker for the fixed desktop worker protocol."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from .worker import ALLOWED_METHODS, MAX_FRAME_BYTES, PROTOCOL_VERSION
from backend.agent.command_manifest import executable_digest
from backend.agent.windows_native import WindowsNativeUnavailable, launch_job_owned


class DesktopBrokerError(RuntimeError):
    pass


class DesktopBroker:
    def __init__(self, *, timeout_seconds: float = 15.0, python_executable: str | None = None) -> None:
        self.timeout_seconds = min(max(timeout_seconds, 0.1), 60.0)
        self.python_executable = python_executable or sys.executable
        self._process = None
        self._owned_process = None
        self._python_sha256 = executable_digest(self.python_executable)
        self._worker_path = Path(__file__).with_name("worker.py").resolve()
        self._entry_path = Path(__file__).with_name("worker_entry.py").resolve()
        self._worker_sha256 = executable_digest(str(self._worker_path))
        self._uia_path = self._worker_path.with_name("uia.py")
        self._contracts_path = self._worker_path.with_name("contracts.py")
        self._uia_sha256 = executable_digest(str(self._uia_path))
        self._contracts_sha256 = executable_digest(str(self._contracts_path))
        self._entry_sha256 = executable_digest(str(self._entry_path))
        self._repo_root = self._worker_path.parents[2]
        self._responses: queue.Queue[bytes] = queue.Queue()
        self._lock = threading.Lock()

    def _ensure_process(self):
        if self._process is not None and self._process.poll() is None:
            return self._process
        if executable_digest(self.python_executable) != self._python_sha256:
            raise DesktopBrokerError("desktop worker interpreter identity changed")
        if executable_digest(str(self._worker_path)) != self._worker_sha256:
            raise DesktopBrokerError("desktop worker module identity changed")
        if executable_digest(str(self._entry_path)) != self._entry_sha256:
            raise DesktopBrokerError("desktop worker entry identity changed")
        if (
            executable_digest(str(self._uia_path)) != self._uia_sha256
            or executable_digest(str(self._contracts_path)) != self._contracts_sha256
        ):
            raise DesktopBrokerError("desktop worker dependency identity changed")
        env = {
            key: os.environ[key]
            for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT")
            if key in os.environ
        }
        try:
            self._owned_process = launch_job_owned(
                [
                    self.python_executable, str(self._entry_path), self._entry_sha256,
                    self._worker_sha256, self._uia_sha256, self._contracts_sha256,
                ],
                cwd=str(self._repo_root), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=False, encoding=None, errors=None, bufsize=0,
                max_processes=2, memory_limit_bytes=512 * 1024 * 1024,
                cpu_time_seconds=60, low_integrity=False,
                expected_executable_sha256=self._python_sha256,
            )
        except WindowsNativeUnavailable as exc:
            raise DesktopBrokerError(f"desktop worker isolation unavailable: {exc}") from exc
        self._process = self._owned_process.process
        process = self._process

        def read_responses() -> None:
            while process.stdout is not None:
                line = process.stdout.readline(MAX_FRAME_BYTES + 2)
                if not line:
                    break
                self._responses.put(line)

        threading.Thread(target=read_responses, daemon=True, name="desktop-worker-reader").start()
        return process

    def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if method not in ALLOWED_METHODS:
            raise DesktopBrokerError("worker method is not allowed")
        request_id = str(uuid.uuid4())
        frame = json.dumps(
            {"version": PROTOCOL_VERSION, "id": request_id, "method": method, "params": params or {}},
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8") + b"\n"
        if len(frame) > MAX_FRAME_BYTES:
            raise DesktopBrokerError("worker request is too large")
        with self._lock:
            process = self._ensure_process()
            if process.stdin is None:
                raise DesktopBrokerError("desktop worker stdin is unavailable")
            process.stdin.write(frame)
            process.stdin.flush()
            try:
                stdout = self._responses.get(timeout=self.timeout_seconds)
            except queue.Empty as exc:
                self.close(force=True)
                raise DesktopBrokerError("desktop worker timed out and was terminated") from exc
        if len(stdout) > MAX_FRAME_BYTES:
            raise DesktopBrokerError("desktop worker returned an oversized response")
        try:
            response = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise DesktopBrokerError("desktop worker returned invalid JSON") from exc
        if response.get("version") != PROTOCOL_VERSION or response.get("id") != request_id:
            raise DesktopBrokerError("desktop worker response identity mismatch")
        if not response.get("ok"):
            error = response.get("error") or {}
            raise DesktopBrokerError(f"{error.get('code', 'worker_error')}: {error.get('message', '')}")
        return response.get("result")

    def close(self, *, force: bool = False) -> None:
        process, self._process = self._process, None
        owned, self._owned_process = self._owned_process, None
        if process is None:
            return
        if force:
            if owned is not None:
                owned.terminate_tree()
            else:
                process.kill()
            process.wait(timeout=1)
            if owned is not None:
                owned.close_job()
            return
        if process.stdin is not None:
            process.stdin.close()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            if owned is not None:
                owned.terminate_tree()
            else:
                process.kill()
            process.wait(timeout=1)
        finally:
            if owned is not None:
                owned.close_job()

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        self.close()
