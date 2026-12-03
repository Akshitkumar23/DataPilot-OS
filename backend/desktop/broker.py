"""Timeout-bound broker for the fixed desktop worker protocol."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import uuid
from typing import Any

from .worker import ALLOWED_METHODS, MAX_FRAME_BYTES, PROTOCOL_VERSION


class DesktopBrokerError(RuntimeError):
    pass


class DesktopBroker:
    def __init__(self, *, timeout_seconds: float = 15.0, python_executable: str | None = None) -> None:
        self.timeout_seconds = min(max(timeout_seconds, 0.1), 60.0)
        self.python_executable = python_executable or sys.executable
        self._process = None
        self._responses: queue.Queue[bytes] = queue.Queue()
        self._lock = threading.Lock()

    def _ensure_process(self):
        if self._process is not None and self._process.poll() is None:
            return self._process
        self._process = subprocess.Popen(
            [self.python_executable, "-m", "backend.desktop.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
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
        if process is None:
            return
        if force:
            process.kill()
            process.wait(timeout=1)
            return
        if process.stdin is not None:
            process.stdin.close()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=1)

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        self.close()
