"""One-request desktop worker with a bounded newline-delimited JSON protocol."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Callable

from .uia import UIAAdapter


PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 1_048_576
ALLOWED_METHODS = frozenset({"ping", "list_windows", "inspect_window", "interact", "wait_for_state"})


class ProtocolError(ValueError):
    pass


def decode_frame(raw: bytes) -> dict[str, Any]:
    if not raw or len(raw) > MAX_FRAME_BYTES or b"\n" in raw.rstrip(b"\n"):
        raise ProtocolError("invalid frame size or delimiter")
    try:
        request = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("frame is not valid JSON") from exc
    if not isinstance(request, dict) or set(request) != {"version", "id", "method", "params"}:
        raise ProtocolError("request schema mismatch")
    if request["version"] != PROTOCOL_VERSION:
        raise ProtocolError("unsupported protocol version")
    if not isinstance(request["id"], str) or not request["id"] or len(request["id"]) > 128:
        raise ProtocolError("invalid request id")
    if request["method"] not in ALLOWED_METHODS:
        raise ProtocolError("method is not allowed")
    if not isinstance(request["params"], dict):
        raise ProtocolError("params must be an object")
    return request


class WorkerServer:
    def __init__(self, adapter_factory: Callable[[], Any] = UIAAdapter) -> None:
        self._adapter_factory = adapter_factory
        self._adapter = None

    @property
    def adapter(self):
        if self._adapter is None:
            self._adapter = self._adapter_factory()
        return self._adapter

    def dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        method = request["method"]
        if method == "ping":
            result = {"pid": os.getpid(), "protocol_version": PROTOCOL_VERSION}
        elif method == "list_windows":
            result = self.adapter.list_windows()
        elif method == "inspect_window":
            result = self.adapter.inspect_window(request["params"].get("target") or {})
        elif method == "interact":
            result = self.adapter.interact(request["params"])
        elif method == "wait_for_state":
            result = self.adapter.wait_for_state(request["params"])
        else:  # Defensive even though decode_frame already rejects it.
            raise ProtocolError("method is not allowed")
        return {"version": PROTOCOL_VERSION, "id": request["id"], "ok": True, "result": result}


def main() -> int:
    raw = sys.stdin.buffer.readline(MAX_FRAME_BYTES + 2)
    request_id = None
    try:
        request = decode_frame(raw)
        request_id = request["id"]
        response = WorkerServer().dispatch(request)
    except Exception as exc:
        response = {
            "version": PROTOCOL_VERSION,
            "id": request_id,
            "ok": False,
            "error": {"code": type(exc).__name__, "message": str(exc)[:1000]},
        }
    encoded = json.dumps(response, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()
    return 0 if response["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
