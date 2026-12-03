"""Timeout-bound broker for the fixed desktop worker protocol."""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from typing import Any

from .worker import ALLOWED_METHODS, MAX_FRAME_BYTES, PROTOCOL_VERSION


class DesktopBrokerError(RuntimeError):
    pass


class DesktopBroker:
    def __init__(self, *, timeout_seconds: float = 15.0, python_executable: str | None = None) -> None:
        self.timeout_seconds = min(max(timeout_seconds, 0.1), 60.0)
        self.python_executable = python_executable or sys.executable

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
        process = subprocess.Popen(
            [self.python_executable, "-m", "backend.desktop.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            stdout, stderr = process.communicate(frame, timeout=self.timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.communicate()
            raise DesktopBrokerError("desktop worker timed out and was terminated") from exc
        if len(stdout) > MAX_FRAME_BYTES:
            raise DesktopBrokerError("desktop worker returned an oversized response")
        try:
            response = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise DesktopBrokerError(f"desktop worker returned invalid JSON: {stderr[:300]!r}") from exc
        if response.get("version") != PROTOCOL_VERSION or response.get("id") != request_id:
            raise DesktopBrokerError("desktop worker response identity mismatch")
        if not response.get("ok"):
            error = response.get("error") or {}
            raise DesktopBrokerError(f"{error.get('code', 'worker_error')}: {error.get('message', '')}")
        return response.get("result")
