"""
DataPilot OS — Model Context Protocol (MCP) Bridge Manager.
Reads server definitions from `.datapilot/mcp_servers.json` and enabled plugins,
manages real local stdio MCP servers speaking JSON-RPC 2.0 with dual framing
(newline-delimited JSON-RPC and `Content-Length` headers), enforces workspace/project
containment for `cwd`/commands/env, and fails closed (`AIRGAP_BLOCKED`) on remote
HTTP/SSE servers unless explicitly authorized.
"""
from __future__ import annotations

import atexit
import collections
import copy
import json
import logging
import math
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

from backend.agent.network_policy import NetworkPolicyManager, network_policy_manager
from backend.agent.plugin_manager import PluginManager, plugin_manager as default_plugin_manager
from backend.agent.security import is_path_contained, redact_secrets, resolve_canonical_path
from backend.agent.tools import _kill_process_tree, resolve_trusted_executable
from backend.agent.command_broker import command_broker
from backend.agent.command_manifest import CommandLimits, CommandManifest, CommandManifestError
from backend.agent.windows_sandbox import SandboxedProcess, SandboxUnavailableError, sandbox_runner

logger = logging.getLogger(__name__)

_ORIGINAL_URLOPEN = urllib.request.urlopen

MAX_MCP_MESSAGE_BYTES = 32 * 1024 * 1024  # 32 MiB framing guard
MAX_MCP_HEADER_BYTES = 16 * 1024
MAX_MCP_LIST_PAGES = 20
PROTOCOL_VERSION = "2024-11-05"

_REMOTE_TRANSPORTS = {"http", "https", "sse", "streamable_http", "streamable-http", "ws", "wss", "remote"}
_SUPPORTED_ADD_REMOTE_TRANSPORTS = {"http", "https", "sse", "streamable_http", "streamable-http"}
_DISALLOWED_ENV_KEYS = {
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "PYTHONINSPECT",
    "PYTHONSTARTUP",
    "PERL5OPT",
    "RUBYOPT",
    "BASH_ENV",
    "ENV",
    "IFS",
    "COMSPEC",
    "NODE_OPTIONS",
}
_STRIPPED_PARENT_ENV_KEYS = {
    "DATAPILOT_SIGNING_KEY",
    "DATAPILOT_MASTER_KEY",
    "DATAPILOT_LICENSE_TOKEN",
}


class MCPBridgeError(RuntimeError):
    """Fail-closed error raised by MCPBridgeManager operations."""

    def __init__(self, code: str, message: str, server_name: Optional[str] = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.server_name = server_name


@dataclass
class _PendingRequest:
    event: threading.Event = field(default_factory=threading.Event)
    response: Optional[Dict[str, Any]] = None
    error: Optional[MCPBridgeError] = None


def _read_exact(stream: Any, length: int) -> Optional[bytes]:
    chunks: List[bytes] = []
    remaining = length
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _extract_text_blocks(items: Any) -> str:
    if not isinstance(items, list):
        return ""
    texts: List[str] = []
    for item in items:
        if isinstance(item, dict):
            if isinstance(item.get("text"), str):
                texts.append(item["text"])
            elif isinstance(item.get("data"), str):
                texts.append(item["data"])
    return "\n".join(texts)


def _is_html_mime(mime: str) -> bool:
    norm = mime.strip().lower()
    return norm == "text/html" or norm.startswith("text/html;")


def _is_mcp_app_html_mime(mime: str) -> bool:
    norm = mime.strip().lower()
    return _is_html_mime(norm) and "profile=mcp-app" in norm


def _validate_ui_resource_uri(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    uri = value.strip()
    if not uri or len(uri) > 2048 or not uri.lower().startswith("ui://"):
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in uri):
        return None
    try:
        parsed = urllib.parse.urlparse(uri)
    except ValueError:
        return None
    if parsed.scheme.lower() != "ui":
        return None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return None
    if not parsed.netloc and (not parsed.path or parsed.path == "/"):
        return None
    return uri


def _validate_resource_uri(uri: Any, server_name: Optional[str] = None) -> str:
    if not isinstance(uri, str) or not uri.strip():
        raise MCPBridgeError("INVALID_URI", "Resource URI must be a non-empty string.", server_name)
    clean_uri = uri.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in clean_uri):
        raise MCPBridgeError("INVALID_URI", "Resource URI contains disallowed control characters.", server_name)
    try:
        parsed = urllib.parse.urlparse(clean_uri)
    except ValueError as exc:
        raise MCPBridgeError("INVALID_URI", f"Invalid resource URI: {exc}", server_name) from exc
    scheme_lower = parsed.scheme.lower()
    if scheme_lower in ("javascript", "vbscript", "data"):
        raise MCPBridgeError("INVALID_URI", f"Disallowed resource URI scheme '{scheme_lower}'.", server_name)
    if scheme_lower == "ui" and _validate_ui_resource_uri(clean_uri) is None:
        raise MCPBridgeError("INVALID_URI", "Invalid ui:// resource URI.", server_name)
    return clean_uri


def _extract_ui_uri_from_meta(meta: Any) -> Optional[str]:
    if not isinstance(meta, dict):
        return None
    for key in ("ui", "io.modelcontextprotocol/ui"):
        section = meta.get(key)
        if isinstance(section, dict):
            uri = _validate_ui_resource_uri(section.get("resourceUri") or section.get("resource_uri"))
            if uri:
                return uri
    return _validate_ui_resource_uri(meta.get("ui/resourceUri"))


def _extract_ui_uri_from_content(content: Any) -> Optional[str]:
    if not isinstance(content, list):
        return None
    for item in content:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "").strip().lower()
        if item_type == "resource" and isinstance(item.get("resource"), dict):
            res_obj = item["resource"]
            mime = str(res_obj.get("mimeType") or "").strip().lower()
            uri = _validate_ui_resource_uri(res_obj.get("uri"))
            if uri and (not mime or _is_html_mime(mime)):
                return uri
        elif item_type == "resource_link":
            mime = str(item.get("mimeType") or "").strip().lower()
            uri = _validate_ui_resource_uri(item.get("uri"))
            if uri and (not mime or _is_html_mime(mime)):
                return uri
    return None


def _extract_html_from_contents(contents: Any) -> Tuple[Optional[str], Optional[str]]:
    if not isinstance(contents, list):
        return None, None
    fallback_html: Optional[str] = None
    fallback_mime: Optional[str] = None
    for item in contents:
        if not isinstance(item, dict):
            continue
        raw_mime = item.get("mimeType")
        raw_text = item.get("text")
        if not isinstance(raw_mime, str) or not isinstance(raw_text, str) or not raw_text.strip():
            continue
        norm_mime = raw_mime.strip()
        if _is_mcp_app_html_mime(norm_mime):
            return raw_text, norm_mime
        if fallback_html is None and _is_html_mime(norm_mime):
            fallback_html = raw_text
            fallback_mime = norm_mime
    return fallback_html, fallback_mime


def _merge_meta_dicts(cached_meta: Optional[Dict[str, Any]], res_meta: Any) -> Optional[Dict[str, Any]]:
    has_cached = isinstance(cached_meta, dict)
    has_res = isinstance(res_meta, dict)
    if not has_cached and not has_res:
        return None
    merged: Dict[str, Any] = copy.deepcopy(cached_meta) if has_cached else {}
    if has_res:
        for k, v in res_meta.items():
            if k in ("ui", "io.modelcontextprotocol/ui") and isinstance(merged.get(k), dict) and isinstance(v, dict):
                merged[k] = {**merged[k], **copy.deepcopy(v)}
            else:
                merged[k] = copy.deepcopy(v)
    return merged


def _normalize_tool_entry(server_name: str, tool: Dict[str, Any]) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "server": server_name,
        "name": str(tool.get("name") or ""),
        "description": str(tool.get("description") or ""),
        "inputSchema": tool.get("inputSchema") or {"type": "object", "properties": {}},
    }
    annotations = tool.get("annotations")
    if isinstance(annotations, dict):
        entry["annotations"] = copy.deepcopy(annotations)
    meta = tool.get("_meta")
    if isinstance(meta, dict):
        entry["_meta"] = copy.deepcopy(meta)
    return entry


def _normalize_resource_entry(server_name: str, item: Dict[str, Any]) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "server": server_name,
        "uri": str(item.get("uri") or ""),
        "name": str(item.get("name") or ""),
        "description": str(item.get("description") or ""),
        "mimeType": item.get("mimeType"),
    }
    meta = item.get("_meta")
    if isinstance(meta, dict):
        entry["_meta"] = copy.deepcopy(meta)
    return entry


def _paginate_mcp_list(
    request_fn: Callable[[str, Dict[str, Any], float], Dict[str, Any]],
    method: str,
    items_key: str,
    server_name: str,
    server_capabilities: Dict[str, Any],
    timeout: float,
    allow_missing_resources: bool = False,
) -> List[Dict[str, Any]]:
    raw_items: List[Dict[str, Any]] = []
    cursor: Optional[str] = None
    seen_cursors: set[str] = set()
    pages = 0

    while pages < MAX_MCP_LIST_PAGES:
        params: Dict[str, Any] = {"cursor": cursor} if cursor else {}
        try:
            res = request_fn(method, params, timeout)
        except MCPBridgeError as exc:
            if (
                allow_missing_resources
                and pages == 0
                and exc.code == "JSONRPC_-32601"
                and "resources" not in server_capabilities
            ):
                return []
            raise
        pages += 1

        for item in res.get(items_key) or []:
            if isinstance(item, dict):
                raw_items.append(item)

        next_cursor = res.get("nextCursor")
        if not next_cursor or not isinstance(next_cursor, str) or next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    else:
        logger.warning(
            "MCP server '%s' %s pagination hit max page guard (%d).",
            server_name,
            method,
            MAX_MCP_LIST_PAGES,
        )
    return raw_items


def _build_call_tool_result(
    server_name: str,
    tool_name: str,
    res: Dict[str, Any],
    cached_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    is_error = bool(res.get("isError", False))
    content = res.get("content") if isinstance(res.get("content"), list) else []
    res_meta = res.get("_meta") if isinstance(res.get("_meta"), dict) else None
    effective_cached = None if is_error else (cached_meta if isinstance(cached_meta, dict) else None)
    merged_meta = _merge_meta_dicts(effective_cached, res_meta)
    ui_uri = (
        _extract_ui_uri_from_meta(res_meta)
        or _extract_ui_uri_from_content(content)
        or _extract_ui_uri_from_meta(merged_meta)
    )
    out: Dict[str, Any] = {
        "ok": not is_error,
        "server": server_name,
        "tool": tool_name,
        "isError": is_error,
        "content": content,
        "structuredContent": res.get("structuredContent"),
        "text": _extract_text_blocks(content),
        "raw": res,
    }
    if merged_meta is not None:
        out["_meta"] = merged_meta
    if ui_uri:
        out["ui_resource_uri"] = ui_uri
    return out


def _build_read_resource_result(server_name: str, uri: str, res: Dict[str, Any]) -> Dict[str, Any]:
    contents = res.get("contents") if isinstance(res.get("contents"), list) else []
    out: Dict[str, Any] = {
        "ok": True,
        "server": server_name,
        "uri": uri,
        "contents": contents,
        "text": _extract_text_blocks(contents),
        "raw": res,
    }
    html, mime_type = _extract_html_from_contents(contents)
    if html is not None and mime_type is not None:
        out["html"] = html
        out["mimeType"] = mime_type
    if isinstance(res.get("_meta"), dict):
        out["_meta"] = copy.deepcopy(res["_meta"])
    return out


def _stdio_manifest(command: str, args: Sequence[str], cwd: str, env: Dict[str, str]) -> CommandManifest:
    return CommandManifest.create(
        executable=command,
        argv=(command, *args),
        cwd=cwd,
        read_paths=(cwd,),
        write_paths=(cwd,),
        env=env,
        stdin_mode="text",
        limits=CommandLimits(
            timeout_seconds=300,
            memory_limit_bytes=1024 * 1024 * 1024,
            cpu_time_seconds=300,
            max_processes=8,
        ),
        effect_class="non_reversible",
    )


class _StdioMCPSession:
    """Thread-safe local stdio JSON-RPC 2.0 MCP client supporting NDJSON and Content-Length framing."""

    def __init__(
        self,
        server_name: str,
        command: str,
        args: List[str],
        cwd: str,
        env: Dict[str, str],
        framing_mode: str = "auto",
        allow_reduced_isolation: bool = False,
        approved_manifest_hash: str = "",
    ) -> None:
        self.server_name = server_name
        self.command = command
        self.args = list(args)
        self.cwd = cwd
        self.env = dict(env)
        self.framing_mode = framing_mode  # "auto" | "ndjson" | "content_length"
        self.allow_reduced_isolation = bool(allow_reduced_isolation)
        self.approved_manifest_hash = str(approved_manifest_hash or "").strip().lower()

        self._proc: Optional[SandboxedProcess] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._stderr_tail: Deque[str] = collections.deque(maxlen=50)
        self._write_lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: Dict[int, _PendingRequest] = {}
        self._next_id = 1
        self._closed = False
        self._initialized = False
        self._write_framing = "content_length" if framing_mode == "content_length" else "ndjson"
        self.server_capabilities: Dict[str, Any] = {}
        self.server_info: Dict[str, Any] = {}
        self._tool_meta_cache: Dict[str, Dict[str, Any]] = {}

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and not self._closed

    def _spawn(self) -> None:
        self._closed = False
        self._initialized = False
        try:
            manifest = _stdio_manifest(self.command, self.args, self.cwd, self.env)
        except CommandManifestError as exc:
            raise MCPBridgeError("INVALID_SERVER_CONFIG", str(exc), self.server_name) from exc
        if self.allow_reduced_isolation and self.approved_manifest_hash != manifest.manifest_hash:
            raise MCPBridgeError(
                "MCP_ISOLATION_APPROVAL_REQUIRED",
                f"Reduced-isolation approval must be bound to manifest {manifest.manifest_hash}.",
                self.server_name,
            )
        try:
            self._proc = command_broker.start_streaming(
                manifest,
                allow_reduced_isolation=(
                    self.allow_reduced_isolation and self.approved_manifest_hash == manifest.manifest_hash
                ),
                binary=True,
            )
        except SandboxUnavailableError as exc:
            raise MCPBridgeError("MCP_ISOLATION_UNAVAILABLE", str(exc), self.server_name) from exc
        self._reader_thread = threading.Thread(
            target=self._stdout_loop,
            name=f"mcp-stdout-{self.server_name}",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop,
            name=f"mcp-stderr-{self.server_name}",
            daemon=True,
        )
        self._reader_thread.start()
        self._stderr_thread.start()

    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                line = proc.stderr.readline()
                if not line:
                    break
                text = redact_secrets(line.decode("utf-8", errors="replace").rstrip("\r\n"))
                if text:
                    self._stderr_tail.append(text)
        except Exception:
            pass

    def _fail_all_pending(self, code: str, reason: str) -> None:
        stderr_hint = " | stderr: " + " ; ".join(list(self._stderr_tail)[-5:]) if self._stderr_tail else ""
        err = MCPBridgeError(code, f"{reason}{stderr_hint}", server_name=self.server_name)
        with self._pending_lock:
            pending_items = list(self._pending.values())
            self._pending.clear()
        for pending in pending_items:
            pending.error = err
            pending.event.set()

    def _read_next_message(self, stream: Any) -> Optional[Tuple[Any, str]]:
        while not self._closed:
            line = stream.readline(MAX_MCP_MESSAGE_BYTES + 1)
            if not line:
                return None
            if len(line) > MAX_MCP_MESSAGE_BYTES:
                raise ValueError("MCP NDJSON frame exceeds maximum message size")
            stripped = line.strip()
            if not stripped:
                continue

            if stripped.startswith(b"{") or stripped.startswith(b"["):
                return json.loads(stripped.decode("utf-8")), "ndjson"

            if b":" in stripped:
                headers: Dict[str, str] = {}
                h_name, _, h_val = stripped.partition(b":")
                headers[h_name.decode("ascii", errors="ignore").strip().lower()] = (
                    h_val.decode("ascii", errors="ignore").strip()
                )
                while True:
                    hdr_line = stream.readline(MAX_MCP_HEADER_BYTES + 1)
                    if not hdr_line:
                        return None
                    if len(hdr_line) > MAX_MCP_HEADER_BYTES:
                        raise ValueError("MCP header exceeds maximum size")
                    if hdr_line in (b"\r\n", b"\n", b""):
                        break
                    h_stripped = hdr_line.strip()
                    if b":" in h_stripped:
                        k, _, v = h_stripped.partition(b":")
                        headers[k.decode("ascii", errors="ignore").strip().lower()] = (
                            v.decode("ascii", errors="ignore").strip()
                        )
                if "content-length" in headers:
                    length = int(headers["content-length"])
                    if length <= 0 or length > MAX_MCP_MESSAGE_BYTES:
                        raise ValueError(f"Invalid Content-Length frame size: {length}")
                    body = _read_exact(stream, length)
                    if body is None or len(body) < length:
                        return None
                    return json.loads(body.decode("utf-8")), "content_length"

            logger.debug("Ignored non-JSON stdout line from MCP server '%s': %r", self.server_name, stripped[:120])

        return None

    def _stdout_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while not self._closed:
                try:
                    parsed = self._read_next_message(proc.stdout)
                except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    logger.warning("Malformed JSON-RPC frame from MCP server '%s': %s", self.server_name, exc)
                    continue

                if parsed is None:
                    break

                payload, detected_framing = parsed
                if self.framing_mode == "auto" and detected_framing == "content_length":
                    self._write_framing = "content_length"

                messages = payload if isinstance(payload, list) else [payload]
                for msg in messages:
                    if not isinstance(msg, dict):
                        continue
                    self._handle_incoming_message(msg)
        except Exception as exc:
            if not self._closed:
                self._fail_all_pending("TRANSPORT_ERROR", f"MCP stdout reader failed: {exc}")
            return

        if not self._closed:
            rc = proc.poll()
            self._fail_all_pending(
                "TRANSPORT_ERROR",
                f"MCP server '{self.server_name}' closed stdout (exit_code={rc}).",
            )

    def _handle_incoming_message(self, msg: Dict[str, Any]) -> None:
        if "id" in msg and msg["id"] is not None:
            if "method" in msg and "result" not in msg and "error" not in msg:
                # Server-initiated request (e.g. ping)
                reply = {"jsonrpc": "2.0", "id": msg["id"], "result": {}}
                try:
                    self._send_raw(reply)
                except Exception:
                    pass
                return

            req_id = msg["id"]
            with self._pending_lock:
                pending = self._pending.pop(req_id, None)
            if pending is not None:
                pending.response = msg
                pending.event.set()
            return

        # Notification from server
        method = msg.get("method")
        if method:
            logger.debug("MCP notification from '%s': %s", self.server_name, method)

    def _send_raw(self, payload: Dict[str, Any], framing_override: Optional[str] = None) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise MCPBridgeError("TRANSPORT_ERROR", f"MCP server '{self.server_name}' is not running.", self.server_name)

        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(body) > MAX_MCP_MESSAGE_BYTES:
            raise MCPBridgeError(
                "MCP_MESSAGE_TOO_LARGE",
                f"MCP request exceeds maximum message size ({MAX_MCP_MESSAGE_BYTES} bytes).",
                self.server_name,
            )
        framing = framing_override or self._write_framing
        if framing == "content_length":
            wire = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        else:
            wire = body + b"\n"

        with self._write_lock:
            try:
                proc.stdin.write(wire)
                proc.stdin.flush()
            except OSError as exc:
                raise MCPBridgeError(
                    "TRANSPORT_ERROR",
                    f"Failed writing to MCP server '{self.server_name}' stdin: {exc}",
                    self.server_name,
                ) from exc

    def _request(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: float = 30.0,
        framing_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.is_alive:
            raise MCPBridgeError("TRANSPORT_ERROR", f"MCP server '{self.server_name}' process is not alive.", self.server_name)

        with self._pending_lock:
            req_id = self._next_id
            self._next_id += 1
            pending = _PendingRequest()
            self._pending[req_id] = pending

        payload: Dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        try:
            self._send_raw(payload, framing_override=framing_override)
        except Exception:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise

        if not pending.event.wait(timeout=max(0.1, float(timeout))):
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise MCPBridgeError(
                "TIMEOUT",
                f"MCP request '{method}' on server '{self.server_name}' timed out after {timeout}s.",
                self.server_name,
            )

        if pending.error is not None:
            raise pending.error

        resp = pending.response or {}
        if "error" in resp and resp["error"] is not None:
            err_obj = resp["error"] if isinstance(resp["error"], dict) else {"message": str(resp["error"])}
            rpc_code = err_obj.get("code")
            rpc_msg = redact_secrets(str(err_obj.get("message") or "JSON-RPC error"))
            raise MCPBridgeError(f"JSONRPC_{rpc_code}" if rpc_code is not None else "JSONRPC_ERROR", rpc_msg, self.server_name)

        result = resp.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def _notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send_raw(payload)

    def ensure_initialized(self, timeout: float = 15.0) -> None:
        with self._init_lock:
            if self._initialized and self.is_alive:
                return

            init_params = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "DataPilotOS", "version": "1.0.0"},
            }

            def _try_init(framing: str, wait_timeout: float) -> Dict[str, Any]:
                self.close()
                self._write_framing = framing
                self._spawn()
                return self._request(
                    "initialize",
                    init_params,
                    timeout=wait_timeout,
                    framing_override=framing,
                )

            if self.framing_mode != "auto":
                try:
                    init_res = _try_init(self._write_framing, timeout)
                except Exception:
                    self.close()
                    raise
            else:
                probe_timeout = min(2.0, max(0.5, float(timeout) * 0.35))
                try:
                    init_res = _try_init("ndjson", probe_timeout)
                except MCPBridgeError as first_exc:
                    if first_exc.code not in ("TRANSPORT_ERROR", "JSONRPC_-32700", "TIMEOUT"):
                        self.close()
                        raise
                    logger.debug(
                        "Retrying MCP initialize for '%s' using Content-Length framing after %s.",
                        self.server_name,
                        first_exc.code,
                    )
                    cl_timeout = min(max(2.0, float(timeout) * 0.4), float(timeout))
                    try:
                        init_res = _try_init("content_length", cl_timeout)
                    except MCPBridgeError as second_exc:
                        # If initial NDJSON probe only timed out due to slow startup (not framing mismatch),
                        # give NDJSON one full-timeout attempt before failing.
                        if first_exc.code == "TIMEOUT" and float(timeout) > probe_timeout + 0.5:
                            logger.debug(
                                "Retrying slow NDJSON MCP initialize for '%s' with full timeout %.1fs.",
                                self.server_name,
                                float(timeout),
                            )
                            try:
                                init_res = _try_init("ndjson", float(timeout))
                            except Exception:
                                self.close()
                                raise
                        else:
                            self.close()
                            raise second_exc

            self.server_capabilities = dict(init_res.get("capabilities") or {})
            self.server_info = dict(init_res.get("serverInfo") or {})
            self._notify("notifications/initialized", {})
            self._initialized = True

    def list_tools(self, timeout: float = 15.0) -> List[Dict[str, Any]]:
        self.ensure_initialized(timeout=timeout)
        raw_tools = _paginate_mcp_list(
            self._request,
            "tools/list",
            "tools",
            self.server_name,
            self.server_capabilities,
            timeout=timeout,
        )
        tools = [_normalize_tool_entry(self.server_name, tool) for tool in raw_tools]
        self._tool_meta_cache = {
            t["name"]: copy.deepcopy(t["_meta"])
            for t in tools
            if t.get("name") and isinstance(t.get("_meta"), dict)
        }
        return tools

    def call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout: float = 30.0,
    ) -> Dict[str, Any]:
        self.ensure_initialized(timeout=min(float(timeout), 15.0))
        res = self._request(
            "tools/call",
            {"name": tool_name, "arguments": arguments or {}},
            timeout=timeout,
        )
        return _build_call_tool_result(
            self.server_name,
            tool_name,
            res,
            cached_meta=self._tool_meta_cache.get(tool_name),
        )

    def list_resources(self, timeout: float = 15.0) -> List[Dict[str, Any]]:
        self.ensure_initialized(timeout=timeout)
        raw_resources = _paginate_mcp_list(
            self._request,
            "resources/list",
            "resources",
            self.server_name,
            self.server_capabilities,
            timeout=timeout,
            allow_missing_resources=True,
        )
        return [_normalize_resource_entry(self.server_name, item) for item in raw_resources]

    def read_resource(self, uri: str, timeout: float = 30.0) -> Dict[str, Any]:
        clean_uri = _validate_resource_uri(uri, self.server_name)
        self.ensure_initialized(timeout=min(float(timeout), 15.0))
        res = self._request("resources/read", {"uri": clean_uri}, timeout=timeout)
        return _build_read_resource_result(self.server_name, clean_uri, res)

    def close(self) -> None:
        self._closed = True
        self._initialized = False
        self._tool_meta_cache = {}
        self._fail_all_pending("TRANSPORT_CLOSED", f"MCP session '{self.server_name}' closed.")
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.wait(timeout=1.5)
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                _kill_process_tree(proc.pid)
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validates HTTP redirect targets against the active outbound network policy."""

    def __init__(self, validator: Callable[[str], Tuple[bool, str]]) -> None:
        self._validator = validator

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        ok, reason = self._validator(newurl)
        if not ok:
            raise urllib.error.URLError(f"Redirect blocked by network policy: {reason}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _sanitize_outbound_value(value: Any, policy_mgr: NetworkPolicyManager) -> Tuple[Any, bool]:
    """Recursively sanitize string arguments for outbound remote MCP calls."""
    if isinstance(value, str):
        return policy_mgr.sanitize_outbound_text(value)
    if isinstance(value, dict):
        out: Dict[Any, Any] = {}
        any_redacted = False
        for k, v in value.items():
            sanitized_v, red_v = _sanitize_outbound_value(v, policy_mgr)
            out[k] = sanitized_v
            any_redacted = any_redacted or red_v
        return out, any_redacted
    if isinstance(value, list):
        out_list: List[Any] = []
        any_redacted = False
        for item in value:
            sanitized_i, red_i = _sanitize_outbound_value(item, policy_mgr)
            out_list.append(sanitized_i)
            any_redacted = any_redacted or red_i
        return out_list, any_redacted
    if isinstance(value, tuple):
        out_tuple: List[Any] = []
        any_redacted = False
        for item in value:
            sanitized_i, red_i = _sanitize_outbound_value(item, policy_mgr)
            out_tuple.append(sanitized_i)
            any_redacted = any_redacted or red_i
        return tuple(out_tuple), any_redacted
    return value, False


class _RemoteMCPSession:
    """Minimal stdlib HTTP/SSE JSON-RPC 2.0 MCP client (only usable when network MCP is authorized)."""

    def __init__(
        self,
        server_name: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        url_validator: Optional[Callable[[str], Tuple[bool, str]]] = None,
    ) -> None:
        self.server_name = server_name
        self.url = url
        self.headers = dict(headers or {})
        self._url_validator = url_validator
        self._init_lock = threading.Lock()
        self._next_id = 1
        self._initialized = False
        self._session_id: Optional[str] = None
        self.server_capabilities: Dict[str, Any] = {}
        self._tool_meta_cache: Dict[str, Dict[str, Any]] = {}

    @property
    def is_alive(self) -> bool:
        return self._initialized

    def _post(self, payload: Dict[str, Any], timeout: float, expect_response: bool = True) -> Optional[Dict[str, Any]]:
        if self._url_validator is not None:
            ok, reason = self._url_validator(self.url)
            if not ok:
                raise MCPBridgeError(
                    "NETWORK_POLICY_BLOCKED",
                    f"Remote MCP server '{self.server_name}' blocked by network policy: {reason}",
                    self.server_name,
                )

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(body) > MAX_MCP_MESSAGE_BYTES:
            raise MCPBridgeError(
                "MCP_MESSAGE_TOO_LARGE",
                f"Remote MCP request exceeds maximum message size ({MAX_MCP_MESSAGE_BYTES} bytes).",
                self.server_name,
            )
        req_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        if self._session_id:
            req_headers["Mcp-Session-Id"] = self._session_id

        req = urllib.request.Request(self.url, data=body, headers=req_headers, method="POST")
        try:
            if self._url_validator is not None and urllib.request.urlopen is _ORIGINAL_URLOPEN:
                opener = urllib.request.build_opener(_SafeRedirectHandler(self._url_validator))
                open_ctx = opener.open(req, timeout=max(0.5, float(timeout)))
            else:
                open_ctx = urllib.request.urlopen(req, timeout=max(0.5, float(timeout)))
            with open_ctx as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self._session_id = sid
                if not expect_response:
                    return None
                content_length = resp.headers.get("Content-Length")
                if content_length:
                    try:
                        parsed_length = int(content_length)
                        if parsed_length < 0:
                            raise ValueError("negative Content-Length")
                        if parsed_length > MAX_MCP_MESSAGE_BYTES:
                            raise MCPBridgeError(
                                "MCP_MESSAGE_TOO_LARGE",
                                f"Remote MCP response exceeds maximum message size ({MAX_MCP_MESSAGE_BYTES} bytes).",
                                self.server_name,
                            )
                    except ValueError:
                        raise MCPBridgeError(
                            "INVALID_RESPONSE",
                            "Remote MCP response has an invalid Content-Length header.",
                            self.server_name,
                        )
                raw_bytes = resp.read(MAX_MCP_MESSAGE_BYTES + 1)
                if len(raw_bytes) > MAX_MCP_MESSAGE_BYTES:
                    raise MCPBridgeError(
                        "MCP_MESSAGE_TOO_LARGE",
                        f"Remote MCP response exceeds maximum message size ({MAX_MCP_MESSAGE_BYTES} bytes).",
                        self.server_name,
                    )
                content_type = (resp.headers.get("Content-Type") or "").lower()
        except urllib.error.HTTPError as exc:
            raise MCPBridgeError("TRANSPORT_ERROR", f"HTTP {exc.code} from '{self.server_name}': {exc.reason}", self.server_name) from exc
        except urllib.error.URLError as exc:
            raise MCPBridgeError("TRANSPORT_ERROR", f"Network error for '{self.server_name}': {exc.reason}", self.server_name) from exc
        except TimeoutError as exc:
            raise MCPBridgeError("TIMEOUT", f"Remote MCP request timed out after {timeout}s.", self.server_name) from exc

        text = raw_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            return None

        if "text/event-stream" in content_type or text.startswith("event:") or text.startswith("data:"):
            last_obj: Optional[Dict[str, Any]] = None
            for line in text.splitlines():
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        parsed = json.loads(data_str)
                        if isinstance(parsed, dict):
                            last_obj = parsed
                    except json.JSONDecodeError:
                        continue
            return last_obj

        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None

    def _request(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> Dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        resp = self._post(payload, timeout=timeout, expect_response=True) or {}
        if "error" in resp and resp["error"] is not None:
            err_obj = resp["error"] if isinstance(resp["error"], dict) else {"message": str(resp["error"])}
            rpc_code = err_obj.get("code")
            rpc_msg = redact_secrets(str(err_obj.get("message") or "JSON-RPC error"))
            raise MCPBridgeError(f"JSONRPC_{rpc_code}" if rpc_code is not None else "JSONRPC_ERROR", rpc_msg, self.server_name)
        result = resp.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def ensure_initialized(self, timeout: float = 15.0) -> None:
        with self._init_lock:
            if self._initialized:
                return
            init_res = self._request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "DataPilotOS", "version": "1.0.0"},
                },
                timeout=timeout,
            )
            self.server_capabilities = dict(init_res.get("capabilities") or {})
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, timeout=timeout, expect_response=False)
            self._initialized = True

    def list_tools(self, timeout: float = 15.0) -> List[Dict[str, Any]]:
        self.ensure_initialized(timeout=timeout)
        raw_tools = _paginate_mcp_list(
            self._request,
            "tools/list",
            "tools",
            self.server_name,
            self.server_capabilities,
            timeout=timeout,
        )
        tools = [_normalize_tool_entry(self.server_name, t) for t in raw_tools]
        self._tool_meta_cache = {
            t["name"]: copy.deepcopy(t["_meta"])
            for t in tools
            if t.get("name") and isinstance(t.get("_meta"), dict)
        }
        return tools

    def call_tool(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> Dict[str, Any]:
        self.ensure_initialized(timeout=min(float(timeout), 15.0))
        res = self._request("tools/call", {"name": tool_name, "arguments": arguments or {}}, timeout=timeout)
        return _build_call_tool_result(
            self.server_name,
            tool_name,
            res,
            cached_meta=self._tool_meta_cache.get(tool_name),
        )

    def list_resources(self, timeout: float = 15.0) -> List[Dict[str, Any]]:
        self.ensure_initialized(timeout=timeout)
        raw_resources = _paginate_mcp_list(
            self._request,
            "resources/list",
            "resources",
            self.server_name,
            self.server_capabilities,
            timeout=timeout,
            allow_missing_resources=True,
        )
        return [_normalize_resource_entry(self.server_name, r) for r in raw_resources]

    def read_resource(self, uri: str, timeout: float = 30.0) -> Dict[str, Any]:
        clean_uri = _validate_resource_uri(uri, self.server_name)
        self.ensure_initialized(timeout=min(float(timeout), 15.0))
        res = self._request("resources/read", {"uri": clean_uri}, timeout=timeout)
        return _build_read_resource_result(self.server_name, clean_uri, res)

    def close(self) -> None:
        self._initialized = False
        self._session_id = None
        self._tool_meta_cache = {}


class MCPBridgeManager:
    """Manages local stdio & gated remote MCP server configurations, lifecycle, and RPC dispatch."""

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        plugin_manager: Optional[PluginManager] = None,
        project_root: Optional[Union[str, Path]] = None,
        allowed_roots: Optional[Sequence[Union[str, Path]]] = None,
        allow_network: bool = False,
        network_policy: Optional[NetworkPolicyManager] = None,
    ) -> None:
        self._config_path_override: Optional[Path] = Path(config_path) if config_path is not None else None
        self._plugin_manager: PluginManager = plugin_manager or default_plugin_manager
        self._project_root_override: Optional[Path] = Path(project_root) if project_root is not None else None
        self._extra_allowed_roots: List[Path] = [Path(r) for r in (allowed_roots or [])]
        self._user_allow_network: bool = bool(allow_network)
        self._network_policy: NetworkPolicyManager = network_policy or network_policy_manager
        self._lock = threading.RLock()
        self._sessions: Dict[str, Union[_StdioMCPSession, _RemoteMCPSession]] = {}
        self._session_fingerprints: Dict[str, str] = {}

    @property
    def config_path(self) -> Path:
        if self._config_path_override is not None:
            return self._config_path_override
        env_cfg = os.getenv("DATAPILOT_MCP_CONFIG", "").strip()
        return Path(env_cfg or ".datapilot/mcp_servers.json")

    @property
    def project_root(self) -> Path:
        if self._project_root_override is not None:
            return self._project_root_override
        return Path.cwd()

    def set_allow_network(self, allowed: bool) -> None:
        with self._lock:
            self._user_allow_network = bool(allowed)

    def _get_allowed_roots(self, extra_root: Optional[str] = None) -> List[str]:
        roots: List[str] = []
        seen: set[str] = set()

        def _add(p: Optional[Union[str, Path]]) -> None:
            if not p:
                return
            try:
                if not os.path.isdir(str(p)):
                    return
                canon = resolve_canonical_path(p)
            except Exception:
                return
            norm = os.path.normcase(canon)
            if norm not in seen:
                seen.add(norm)
                roots.append(canon)

        _add(self.project_root)
        for r in self._extra_allowed_roots:
            _add(r)
        _add(extra_root)

        try:
            from backend.agent.permissions import workspace_registry

            for ws in workspace_registry.get_authorized_workspaces():
                _add(ws)
            _add(workspace_registry.get_active_workspace())
        except Exception as exc:
            logger.debug("Could not read authorized workspaces: %s", exc)

        return roots

    def _load_config_file(self) -> Tuple[Dict[str, Dict[str, Any]], bool]:
        cfg_file = self.config_path
        if not cfg_file.is_file():
            return {}, False

        try:
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse MCP config file '%s': %s", cfg_file, exc)
            return {}, False

        if not isinstance(raw, dict):
            logger.warning("MCP config file '%s' must contain a JSON object.", cfg_file)
            return {}, False

        settings_obj = raw.get("userSettings") if isinstance(raw.get("userSettings"), dict) else raw.get("settings")
        file_user_allow_net = False
        if isinstance(settings_obj, dict):
            file_user_allow_net = bool(
                settings_obj.get("allow_network_mcp") is True or settings_obj.get("allowNetworkMcp") is True
            )
        elif raw.get("allow_network_mcp") is True or raw.get("allowNetworkMcp") is True:
            file_user_allow_net = True

        servers_map: Any = None
        if isinstance(raw.get("mcpServers"), dict):
            servers_map = raw["mcpServers"]
        elif isinstance(raw.get("servers"), dict):
            servers_map = raw["servers"]
        else:
            reserved = {"settings", "userSettings", "allow_network_mcp", "allowNetworkMcp"}
            servers_map = {k: v for k, v in raw.items() if k not in reserved and isinstance(v, dict)}

        parsed: Dict[str, Dict[str, Any]] = {}
        if isinstance(servers_map, dict):
            for name, cfg in servers_map.items():
                if not isinstance(name, str) or not name.strip() or not isinstance(cfg, dict):
                    continue
                entry = dict(cfg)
                entry.setdefault("source", "config")
                parsed[name.strip()] = entry

        return parsed, file_user_allow_net

    def _load_merged_definitions(self) -> Tuple[Dict[str, Dict[str, Any]], bool]:
        config_servers, file_user_allow_net = self._load_config_file()
        plugin_servers = self._plugin_manager.get_enabled_mcp_servers()

        merged: Dict[str, Dict[str, Any]] = {}
        for name, cfg in plugin_servers.items():
            merged[name] = dict(cfg)
        for name, cfg in config_servers.items():
            merged[name] = dict(cfg)

        user_allow_net = bool(self._user_allow_network or file_user_allow_net)
        return merged, user_allow_net

    def _classify_transport(self, cfg: Dict[str, Any]) -> str:
        raw_t = str(cfg.get("transport") or cfg.get("type") or "").strip().lower()
        has_url = any(bool(cfg.get(k)) for k in ("url", "endpoint", "httpUrl", "sseUrl"))
        if raw_t in _REMOTE_TRANSPORTS or has_url:
            return "remote"
        if raw_t in ("", "stdio") and cfg.get("command"):
            return "stdio"
        if raw_t == "stdio":
            return "stdio"
        return "invalid"

    def _is_remote_allowed(self, cfg: Dict[str, Any], user_allow_net: bool = False) -> Tuple[bool, str, str]:
        del user_allow_net  # Enforced strictly via DATAPILOT_ALLOW_NETWORK_MCP or NetworkPolicyManager
        env_raw = os.getenv("DATAPILOT_ALLOW_NETWORK_MCP", "").strip().lower()
        if env_raw in ("0", "false", "no"):
            return False, "AIRGAP_BLOCKED", "Blocked by DATAPILOT_ALLOW_NETWORK_MCP=0."
        if env_raw in ("1", "true", "yes"):
            if cfg.get("allow_network") is False or cfg.get("allowNetwork") is False:
                return False, "AIRGAP_BLOCKED", "Server configuration explicitly sets allow_network=False."
            return True, "", "env_override"

        policy = self._network_policy.get_policy()
        if policy.get("allow_network_mcp") is not True:
            return False, "AIRGAP_BLOCKED", "Remote MCP servers are blocked in air-gap mode (allow_network_mcp=False)."

        server_allow = bool(cfg.get("allow_network") is True or cfg.get("allowNetwork") is True)
        if not server_allow:
            return False, "AIRGAP_BLOCKED", "Remote MCP server must explicitly enable allow_network=True."

        raw_url = str(cfg.get("url") or cfg.get("endpoint") or cfg.get("httpUrl") or cfg.get("sseUrl") or "").strip()
        url_ok, reason = self._network_policy.validate_outbound_url(raw_url)
        if not url_ok:
            return False, "NETWORK_POLICY_BLOCKED", reason
        return True, "", "policy"

    def _validate_stdio_config(
        self,
        server_name: str,
        cfg: Dict[str, Any],
    ) -> Tuple[str, List[str], str, Dict[str, str], str]:
        raw_cmd = cfg.get("command")
        if not isinstance(raw_cmd, str) or not raw_cmd.strip():
            raise MCPBridgeError("INVALID_SERVER_CONFIG", f"MCP stdio server '{server_name}' requires a command.", server_name)
        if any(ch in raw_cmd for ch in ("\0", "\n", "\r")):
            raise MCPBridgeError("UNTRUSTED_SHELL_OPERATOR", f"Invalid control character in command for '{server_name}'.", server_name)

        raw_args = cfg.get("args", [])
        if raw_args is None:
            raw_args = []
        if not isinstance(raw_args, (list, tuple)):
            raise MCPBridgeError("INVALID_SERVER_CONFIG", f"MCP server '{server_name}' args must be a list.", server_name)
        args: List[str] = []
        for item in raw_args:
            s = str(item)
            if "\0" in s:
                raise MCPBridgeError("UNTRUSTED_SHELL_OPERATOR", f"Null byte in args for '{server_name}'.", server_name)
            args.append(s)

        plugin_dir = cfg.get("plugin_dir")
        if plugin_dir and not is_path_contained(plugin_dir, self._plugin_manager.plugins_dir):
            plugin_dir = None

        allowed_roots = self._get_allowed_roots(extra_root=plugin_dir)
        if not allowed_roots:
            raise MCPBridgeError("NO_AUTHORIZED_WORKSPACE", "No authorized workspace or project root available.", server_name)

        raw_cwd = cfg.get("cwd")
        if raw_cwd is None or raw_cwd == "":
            default_base = plugin_dir or allowed_roots[0]
            resolved_cwd = resolve_canonical_path(default_base)
        else:
            if not isinstance(raw_cwd, str) or "\0" in raw_cwd:
                raise MCPBridgeError("INVALID_CWD", f"Invalid cwd for MCP server '{server_name}'.", server_name)
            base_dir = Path(plugin_dir) if plugin_dir else self.project_root
            cwd_candidate = Path(raw_cwd) if Path(raw_cwd).is_absolute() else (base_dir / raw_cwd)
            if not any(is_path_contained(cwd_candidate, root) for root in allowed_roots):
                raise MCPBridgeError(
                    "PATH_NOT_AUTHORIZED",
                    f"MCP server '{server_name}' cwd '{raw_cwd}' is outside authorized workspace/project boundaries.",
                    server_name,
                )
            resolved_cwd = resolve_canonical_path(cwd_candidate)

        if not os.path.isdir(resolved_cwd):
            raise MCPBridgeError("INVALID_CWD", f"MCP server '{server_name}' cwd does not exist: '{resolved_cwd}'.", server_name)

        clean_cmd = raw_cmd.strip().strip('"').strip("'")
        if "/" in clean_cmd or "\\" in clean_cmd:
            cmd_path = Path(clean_cmd)
            if not cmd_path.is_absolute():
                # Resolve relative executable against cwd, plugin_dir, or project_root, enforcing containment
                base_candidates = [Path(resolved_cwd)]
                if plugin_dir:
                    base_candidates.append(Path(plugin_dir))
                base_candidates.append(self.project_root)

                chosen_rel: Optional[Path] = None
                for base in base_candidates:
                    cand = base / clean_cmd
                    if cand.exists():
                        chosen_rel = cand
                        break
                if chosen_rel is None:
                    chosen_rel = Path(resolved_cwd) / clean_cmd

                if not any(is_path_contained(chosen_rel, root) for root in [*allowed_roots, sys.prefix]):
                    raise MCPBridgeError(
                        "PATH_NOT_AUTHORIZED",
                        f"Relative executable '{clean_cmd}' for '{server_name}' escapes authorized boundaries.",
                        server_name,
                    )
                resolved_exe, exe_status, exe_err = resolve_trusted_executable(
                    str(chosen_rel), resolved_cwd, allowed_roots
                )
            else:
                resolved_exe, exe_status, exe_err = resolve_trusted_executable(
                    clean_cmd, resolved_cwd, allowed_roots
                )
        else:
            resolved_exe, exe_status, exe_err = resolve_trusted_executable(
                clean_cmd, resolved_cwd, allowed_roots
            )

        if exe_status not in ("OK", "TRUSTED_BATCH") or not resolved_exe:
            raise MCPBridgeError(exe_status, exe_err or f"Executable '{clean_cmd}' rejected.", server_name)

        if exe_status == "TRUSTED_BATCH":
            for token in args:
                if any(op in token for op in ("%", "!", "&", "|", ">", "<", "^", '"', "\n", "\r")):
                    raise MCPBridgeError(
                        "UNTRUSTED_SHELL_OPERATOR",
                        f"Arguments to batch command '{clean_cmd}' cannot contain shell metacharacters.",
                        server_name,
                    )

        raw_env = cfg.get("env")
        if raw_env is not None and not isinstance(raw_env, dict):
            raise MCPBridgeError("INVALID_SERVER_CONFIG", f"MCP server '{server_name}' env must be a JSON object.", server_name)

        manifest_env_keys = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT"}
        proc_env = {k: v for k, v in os.environ.items() if k.upper() in manifest_env_keys}
        if isinstance(raw_env, dict):
            for k, v in raw_env.items():
                if not isinstance(k, str) or not k.strip() or "\0" in k or "=" in k:
                    raise MCPBridgeError("UNSAFE_ENV_VAR", f"Invalid env variable name '{k}' for '{server_name}'.", server_name)
                upper_k = k.strip().upper()
                if upper_k not in manifest_env_keys:
                    raise MCPBridgeError(
                        "UNSAFE_ENV_VAR",
                        f"Environment variable '{k}' is not permitted for a local stdio MCP process.",
                        server_name,
                    )
                if upper_k in _DISALLOWED_ENV_KEYS:
                    raise MCPBridgeError("UNSAFE_ENV_VAR", f"Disallowed environment variable '{k}' for '{server_name}'.", server_name)
                val_str = str(v) if v is not None else ""
                if "\0" in val_str:
                    raise MCPBridgeError("UNSAFE_ENV_VAR", f"Invalid null byte in env '{k}' for '{server_name}'.", server_name)
                if upper_k == "PYTHONPATH":
                    for entry in val_str.split(os.pathsep):
                        if entry and not any(is_path_contained(entry, root) for root in [*allowed_roots, sys.prefix]):
                            raise MCPBridgeError(
                                "PATH_NOT_AUTHORIZED",
                                f"PYTHONPATH entry '{entry}' is outside authorized boundaries.",
                                server_name,
                            )
                proc_env[k.strip()] = val_str

        raw_framing = str(cfg.get("framing") or cfg.get("protocol_framing") or "auto").strip().lower()
        if raw_framing in ("content-length", "content_length", "lsp"):
            framing_mode = "content_length"
        elif raw_framing in ("ndjson", "newline", "jsonl"):
            framing_mode = "ndjson"
        else:
            framing_mode = "auto"

        return resolved_exe, args, resolved_cwd, proc_env, framing_mode

    def _validate_remote_config(self, server_name: str, cfg: Dict[str, Any]) -> Tuple[str, Dict[str, str]]:
        raw_url = str(cfg.get("url") or cfg.get("endpoint") or cfg.get("httpUrl") or cfg.get("sseUrl") or "").strip()
        if not raw_url or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in raw_url):
            raise MCPBridgeError(
                "INVALID_SERVER_CONFIG",
                f"Remote MCP server '{server_name}' requires a valid http/https URL without whitespace or control chars.",
                server_name,
            )
        try:
            parsed = urllib.parse.urlparse(raw_url)
            _ = parsed.port
        except ValueError as exc:
            raise MCPBridgeError(
                "INVALID_SERVER_CONFIG",
                f"Remote MCP server '{server_name}' has invalid URL: {exc}",
                server_name,
            ) from exc
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise MCPBridgeError(
                "INVALID_SERVER_CONFIG",
                f"Remote MCP server '{server_name}' requires a valid http/https URL.",
                server_name,
            )
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise MCPBridgeError(
                "INVALID_SERVER_CONFIG",
                f"Remote MCP server '{server_name}' URL cannot contain embedded credentials.",
                server_name,
            )
        raw_headers = cfg.get("headers") or {}
        if not isinstance(raw_headers, dict):
            raise MCPBridgeError("INVALID_SERVER_CONFIG", f"Remote MCP server '{server_name}' headers must be an object.", server_name)
        headers = {str(k): str(v) for k, v in raw_headers.items() if isinstance(k, str) and v is not None}
        return raw_url, headers

    def _validate_server_name(self, name: Any) -> str:
        if not isinstance(name, str):
            raise MCPBridgeError("INVALID_SERVER_NAME", "Server name must be a non-empty string.")
        clean = name.strip()
        if not clean or len(clean) > 128 or clean in {".", ".."}:
            raise MCPBridgeError("INVALID_SERVER_NAME", f"Invalid MCP server name '{name}'.")
        if any(ch in clean for ch in ("/", "\\", "\0", "\n", "\r")) or any(ord(ch) < 32 or ord(ch) == 127 for ch in clean):
            raise MCPBridgeError("INVALID_SERVER_NAME", f"MCP server name '{clean}' contains disallowed characters.")
        return clean

    def _read_raw_config_doc(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        cfg_file = self.config_path
        if not cfg_file.is_file():
            doc: Dict[str, Any] = {"mcpServers": {}}
            return doc, doc["mcpServers"]
        try:
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise MCPBridgeError("INVALID_CONFIG_FILE", f"Failed to parse MCP config file '{cfg_file}': {exc}") from exc
        if not isinstance(raw, dict):
            raise MCPBridgeError("INVALID_CONFIG_FILE", f"MCP config file '{cfg_file}' must contain a JSON object.")

        if isinstance(raw.get("mcpServers"), dict):
            return raw, raw["mcpServers"]
        if isinstance(raw.get("servers"), dict):
            return raw, raw["servers"]

        reserved = {"settings", "userSettings", "allow_network_mcp", "allowNetworkMcp"}
        migrated: Dict[str, Any] = {}
        for key in list(raw.keys()):
            if key not in reserved and isinstance(raw[key], dict):
                migrated[key] = raw.pop(key)
        raw["mcpServers"] = migrated
        return raw, raw["mcpServers"]

    def _write_raw_config_doc(self, doc: Dict[str, Any]) -> None:
        cfg_file = self.config_path
        cfg_file.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(doc, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".mcp_servers_", suffix=".tmp", dir=str(cfg_file.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, cfg_file)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise

    def add_server(self, name: str, config: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and persist a stdio or http/sse MCP server definition to mcp_servers.json."""
        clean_name = self._validate_server_name(name)
        if not isinstance(config, dict):
            raise MCPBridgeError("INVALID_SERVER_CONFIG", "Server config must be a JSON object.", clean_name)

        raw_t = str(config.get("transport") or config.get("type") or "").strip().lower()
        has_url = any(bool(config.get(k)) for k in ("url", "endpoint", "httpUrl", "sseUrl"))
        has_cmd = bool(config.get("command"))
        if not raw_t:
            if has_url and not has_cmd:
                raw_t = "http"
            elif has_cmd and not has_url:
                raw_t = "stdio"

        if raw_t == "stdio":
            raw_cmd = config.get("command")
            if not isinstance(raw_cmd, str) or not raw_cmd.strip():
                raise MCPBridgeError("INVALID_SERVER_CONFIG", f"MCP stdio server '{clean_name}' requires a command.", clean_name)
            if any(ch in raw_cmd for ch in ("\0", "\n", "\r")):
                raise MCPBridgeError("UNTRUSTED_SHELL_OPERATOR", f"Invalid control character in command for '{clean_name}'.", clean_name)

            raw_args = config.get("args", [])
            if raw_args is None:
                raw_args = []
            if not isinstance(raw_args, (list, tuple)):
                raise MCPBridgeError("INVALID_SERVER_CONFIG", f"MCP server '{clean_name}' args must be a list.", clean_name)
            clean_args: List[str] = []
            for item in raw_args:
                s = str(item)
                if "\0" in s:
                    raise MCPBridgeError("UNTRUSTED_SHELL_OPERATOR", f"Null byte in args for '{clean_name}'.", clean_name)
                clean_args.append(s)

            persisted_entry: Dict[str, Any] = {
                "transport": "stdio",
                "command": raw_cmd.strip(),
                "args": clean_args,
                "enabled": not (config.get("enabled") is False or config.get("disabled") is True),
            }
            if config.get("cwd") is not None and str(config.get("cwd")).strip():
                raw_cwd = config["cwd"]
                if not isinstance(raw_cwd, str) or "\0" in raw_cwd:
                    raise MCPBridgeError("INVALID_CWD", f"Invalid cwd for MCP server '{clean_name}'.", clean_name)
                persisted_entry["cwd"] = raw_cwd.strip()
            if config.get("env") is not None:
                raw_env = config["env"]
                if not isinstance(raw_env, dict):
                    raise MCPBridgeError("INVALID_SERVER_CONFIG", f"MCP server '{clean_name}' env must be a JSON object.", clean_name)
                clean_env: Dict[str, str] = {}
                for k, v in raw_env.items():
                    if not isinstance(k, str) or not k.strip() or "\0" in k or "=" in k:
                        raise MCPBridgeError("UNSAFE_ENV_VAR", f"Invalid env variable name '{k}' for '{clean_name}'.", clean_name)
                    if k.strip().upper() in _DISALLOWED_ENV_KEYS:
                        raise MCPBridgeError("UNSAFE_ENV_VAR", f"Disallowed environment variable '{k}' for '{clean_name}'.", clean_name)
                    val_str = "" if v is None else str(v)
                    if "\0" in val_str:
                        raise MCPBridgeError("UNSAFE_ENV_VAR", f"Invalid null byte in env '{k}' for '{clean_name}'.", clean_name)
                    clean_env[k.strip()] = val_str
                persisted_entry["env"] = clean_env
            if config.get("framing") or config.get("protocol_framing"):
                persisted_entry["framing"] = str(config.get("framing") or config.get("protocol_framing")).strip()

        elif raw_t in _SUPPORTED_ADD_REMOTE_TRANSPORTS:
            url, headers = self._validate_remote_config(clean_name, config)
            persisted_entry = {
                "transport": raw_t,
                "url": url,
                "allow_network": bool(config.get("allow_network") is True or config.get("allowNetwork") is True),
                "enabled": not (config.get("enabled") is False or config.get("disabled") is True),
            }
            if headers:
                persisted_entry["headers"] = headers
        else:
            raise MCPBridgeError(
                "INVALID_SERVER_CONFIG",
                f"Unsupported MCP transport '{raw_t or 'none'}' for '{clean_name}'. Expected 'stdio' or 'http'.",
                clean_name,
            )

        with self._lock:
            doc, servers_map = self._read_raw_config_doc()
            servers_map[clean_name] = persisted_entry
            self._write_raw_config_doc(doc)
            existing = self._sessions.pop(clean_name, None)
            self._session_fingerprints.pop(clean_name, None)
            if existing is not None:
                existing.close()

            matched = next((s for s in self.list_servers() if s["name"] == clean_name), None)

        result: Dict[str, Any] = {
            "ok": True,
            "name": clean_name,
            "transport": matched["transport"] if matched else ("stdio" if raw_t == "stdio" else "remote"),
            "configured_transport": raw_t,
            "enabled": persisted_entry["enabled"],
            "allowed": matched["allowed"] if matched else persisted_entry["enabled"],
            "blocked_reason": matched["blocked_reason"] if matched else None,
            "config_path": str(self.config_path),
        }
        if raw_t == "stdio":
            result["command"] = persisted_entry["command"]
        else:
            result["url"] = persisted_entry["url"]
            result["allow_network"] = persisted_entry["allow_network"]
        return result

    def remove_server(self, name: str) -> bool:
        """Remove a configured MCP server from mcp_servers.json and close its active session."""
        if not isinstance(name, str) or not name.strip():
            return False
        clean_name = name.strip()
        with self._lock:
            existing = self._sessions.pop(clean_name, None)
            self._session_fingerprints.pop(clean_name, None)
            if existing is not None:
                existing.close()

            if not self.config_path.is_file():
                return False

            doc, servers_map = self._read_raw_config_doc()
            if clean_name not in servers_map:
                return False
            del servers_map[clean_name]
            self._write_raw_config_doc(doc)
            return True

    def test_server(self, name: str) -> Dict[str, Any]:
        """Connect to a configured MCP server and invoke `list_tools`, never crashing."""
        if not isinstance(name, str) or not name.strip():
            return {
                "ok": False,
                "server": str(name or ""),
                "tool_count": 0,
                "tools": [],
                "error": "Server name must be a non-empty string.",
                "error_code": "INVALID_SERVER_NAME",
            }
        clean_name = name.strip()
        try:
            tools = self.list_tools(server_name=clean_name)
            return {
                "ok": True,
                "server": clean_name,
                "tool_count": len(tools),
                "tools": tools,
                "error": None,
            }
        except MCPBridgeError as exc:
            with self._lock:
                sess = self._sessions.get(clean_name)
                if sess is not None and not sess.is_alive:
                    self._sessions.pop(clean_name, None)
                    self._session_fingerprints.pop(clean_name, None)
                    sess.close()
            return {
                "ok": False,
                "server": clean_name,
                "tool_count": 0,
                "tools": [],
                "error": redact_secrets(exc.message),
                "error_code": exc.code,
            }
        except Exception as exc:
            with self._lock:
                sess = self._sessions.get(clean_name)
                if sess is not None and not sess.is_alive:
                    self._sessions.pop(clean_name, None)
                    self._session_fingerprints.pop(clean_name, None)
                    sess.close()
            return {
                "ok": False,
                "server": clean_name,
                "tool_count": 0,
                "tools": [],
                "error": redact_secrets(str(exc) or type(exc).__name__),
                "error_code": "SERVER_TEST_FAILED",
            }

    def _get_or_create_session(
        self,
        server_name: str,
        definitions: Optional[Dict[str, Dict[str, Any]]] = None,
        user_allow_net: Optional[bool] = None,
    ) -> Union[_StdioMCPSession, _RemoteMCPSession]:
        if definitions is None or user_allow_net is None:
            definitions, user_allow_net = self._load_merged_definitions()
            self._evict_stale_sessions(definitions, user_allow_net)
        if server_name not in definitions:
            raise MCPBridgeError("UNKNOWN_SERVER", f"MCP server '{server_name}' is not configured.", server_name)

        cfg = definitions[server_name]
        if cfg.get("enabled") is False or cfg.get("disabled") is True:
            raise MCPBridgeError("SERVER_DISABLED", f"MCP server '{server_name}' is disabled.", server_name)

        transport = self._classify_transport(cfg)
        if transport == "remote":
            allowed_net, block_code, block_detail = self._is_remote_allowed(cfg, user_allow_net)
            if not allowed_net:
                raw_url = str(cfg.get("url") or cfg.get("endpoint") or cfg.get("httpUrl") or cfg.get("sseUrl") or "").strip()
                if block_code == "NETWORK_POLICY_BLOCKED":
                    self._network_policy.record_outbound_audit(
                        "mcp",
                        raw_url or server_name,
                        "blocked",
                        f"server={server_name} reason={block_detail}",
                    )
                raise MCPBridgeError(
                    block_code,
                    (
                        f"Remote MCP server '{server_name}' blocked: {block_detail}"
                        if block_code == "NETWORK_POLICY_BLOCKED"
                        else (
                            f"Remote MCP server '{server_name}' is blocked in air-gap mode. "
                            "Set DATAPILOT_ALLOW_NETWORK_MCP=1 or enable allow_network_mcp in network policy and allow_network=True on the server."
                        )
                    ),
                    server_name,
                )
            url, headers = self._validate_remote_config(server_name, cfg)
            auth_mode = block_detail
            fp = json.dumps({"t": "remote", "url": url, "headers": headers, "mode": auth_mode}, sort_keys=True)
            existing = self._sessions.get(server_name)
            if isinstance(existing, _RemoteMCPSession) and self._session_fingerprints.get(server_name) == fp:
                return existing
            if existing is not None:
                existing.close()
            validator = None if auth_mode == "env_override" else self._network_policy.validate_outbound_url
            session: Union[_StdioMCPSession, _RemoteMCPSession] = _RemoteMCPSession(
                server_name,
                url,
                headers,
                url_validator=validator,
            )
            self._sessions[server_name] = session
            self._session_fingerprints[server_name] = fp
            return session

        if transport == "stdio":
            cmd, args, cwd, env, framing = self._validate_stdio_config(server_name, cfg)
            fp = json.dumps(
                {
                    "t": "stdio",
                    "cmd": cmd,
                    "args": args,
                    "cwd": cwd,
                    "env": cfg.get("env") or {},
                    "framing": framing,
                    "allow_reduced_isolation": cfg.get("allow_reduced_isolation") is True,
                    "reduced_isolation_manifest_hash": str(cfg.get("reduced_isolation_manifest_hash") or ""),
                },
                sort_keys=True,
            )
            existing = self._sessions.get(server_name)
            if isinstance(existing, _StdioMCPSession) and self._session_fingerprints.get(server_name) == fp:
                return existing
            if existing is not None:
                existing.close()
            session = _StdioMCPSession(
                server_name,
                cmd,
                args,
                cwd,
                env,
                framing_mode=framing,
                allow_reduced_isolation=(cfg.get("allow_reduced_isolation") is True),
                approved_manifest_hash=str(cfg.get("reduced_isolation_manifest_hash") or ""),
            )
            self._sessions[server_name] = session
            self._session_fingerprints[server_name] = fp
            return session

        raise MCPBridgeError("INVALID_SERVER_CONFIG", f"MCP server '{server_name}' has invalid transport configuration.", server_name)

    def _evict_stale_sessions(self, definitions: Dict[str, Dict[str, Any]], user_allow_net: bool) -> None:
        for name in list(self._sessions.keys()):
            cfg = definitions.get(name)
            if cfg is None or cfg.get("enabled") is False or cfg.get("disabled") is True:
                sess = self._sessions.pop(name, None)
                self._session_fingerprints.pop(name, None)
                if sess is not None:
                    sess.close()
                continue
            if self._classify_transport(cfg) == "remote":
                allowed_net, _, _ = self._is_remote_allowed(cfg, user_allow_net)
                if not allowed_net:
                    sess = self._sessions.pop(name, None)
                    self._session_fingerprints.pop(name, None)
                    if sess is not None:
                        sess.close()

    def list_servers(self) -> List[Dict[str, Any]]:
        with self._lock:
            definitions, user_allow_net = self._load_merged_definitions()
            self._evict_stale_sessions(definitions, user_allow_net)

            servers: List[Dict[str, Any]] = []
            for name in sorted(definitions.keys(), key=str.lower):
                cfg = definitions[name]
                enabled = not (cfg.get("enabled") is False or cfg.get("disabled") is True)
                transport = self._classify_transport(cfg)

                allowed = enabled
                blocked_reason: Optional[str] = None
                blocked_detail: Optional[str] = None
                if not enabled:
                    blocked_reason = "SERVER_DISABLED"
                elif transport == "remote":
                    allowed_net, block_code, block_detail = self._is_remote_allowed(cfg, user_allow_net)
                    if not allowed_net:
                        allowed = False
                        blocked_reason = block_code
                        blocked_detail = block_detail
                elif transport == "invalid":
                    allowed = False
                    blocked_reason = "INVALID_SERVER_CONFIG"

                manifest_hash: Optional[str] = None
                stdio_isolation_mode: Optional[str] = None
                if enabled and transport == "stdio":
                    try:
                        cmd, args, cwd, env, _framing = self._validate_stdio_config(name, cfg)
                        manifest_hash = _stdio_manifest(cmd, args, cwd, env).manifest_hash
                        reduced_granted = (
                            cfg.get("allow_reduced_isolation") is True
                            and str(cfg.get("reduced_isolation_manifest_hash") or "").lower() == manifest_hash
                        )
                        if not sandbox_runner.appcontainer_available() and not reduced_granted:
                            allowed = False
                            blocked_reason = "MCP_ISOLATION_APPROVAL_REQUIRED"
                            blocked_detail = "AppContainer is unavailable; approve this exact manifest for reduced isolation."
                            stdio_isolation_mode = "unavailable"
                        else:
                            stdio_isolation_mode = "appcontainer" if sandbox_runner.appcontainer_available() else "reduced_isolation"
                    except (MCPBridgeError, CommandManifestError) as exc:
                        allowed = False
                        blocked_reason = getattr(exc, "code", "INVALID_SERVER_CONFIG")
                        blocked_detail = str(exc)

                sess = self._sessions.get(name)
                connected = bool(sess and sess.is_alive)
                item: Dict[str, Any] = {
                    "name": name,
                    "transport": transport,
                    "source": cfg.get("source", "config"),
                    "plugin_id": cfg.get("plugin_id"),
                    "enabled": enabled,
                    "allowed": allowed,
                    "blocked_reason": blocked_reason,
                    "connected": connected,
                }
                if blocked_detail:
                    item["blocked_detail"] = blocked_detail
                if transport == "stdio":
                    item["command"] = str(cfg.get("command") or "")
                    if manifest_hash:
                        item["manifest_hash"] = manifest_hash
                    item["isolation_mode"] = stdio_isolation_mode or "unavailable"
                elif transport == "remote":
                    item["url"] = str(cfg.get("url") or cfg.get("endpoint") or cfg.get("httpUrl") or cfg.get("sseUrl") or "")
                    item["allow_network"] = bool(cfg.get("allow_network") is True or cfg.get("allowNetwork") is True)
                servers.append(item)

            return servers

    def _collect_sessions(
        self,
        server_name: Optional[str],
        op_name: str,
    ) -> List[Tuple[str, Union[_StdioMCPSession, _RemoteMCPSession]]]:
        with self._lock:
            definitions, user_allow_net = self._load_merged_definitions()
            self._evict_stale_sessions(definitions, user_allow_net)
            if server_name is not None:
                return [(server_name, self._get_or_create_session(server_name, definitions, user_allow_net))]

            targets: List[Tuple[str, Union[_StdioMCPSession, _RemoteMCPSession]]] = []
            for name in sorted(definitions.keys(), key=str.lower):
                cfg = definitions[name]
                if cfg.get("enabled") is False or cfg.get("disabled") is True:
                    continue
                if self._classify_transport(cfg) == "remote":
                    allowed_net, _, _ = self._is_remote_allowed(cfg, user_allow_net)
                    if not allowed_net:
                        continue
                try:
                    targets.append((name, self._get_or_create_session(name, definitions, user_allow_net)))
                except MCPBridgeError as exc:
                    logger.warning("Skipping MCP server '%s' during %s: %s", name, op_name, exc)
            return targets

    def _list_tools_for_session(self, name: str, session: Union[_StdioMCPSession, _RemoteMCPSession]) -> List[Dict[str, Any]]:
        if not isinstance(session, _RemoteMCPSession):
            return session.list_tools()
        try:
            tools = session.list_tools()
        except Exception as exc:
            self._network_policy.record_outbound_audit(
                "mcp_list_tools",
                session.url,
                "error",
                f"server={name} error={exc}",
            )
            raise
        self._network_policy.record_outbound_audit(
            "mcp_list_tools",
            session.url,
            "allowed",
            f"server={name} tool_count={len(tools)}",
        )
        return tools

    def list_tools(self, server_name: Optional[str] = None) -> List[Dict[str, Any]]:
        targets = self._collect_sessions(server_name, "list_tools")
        if server_name is not None:
            return self._list_tools_for_session(targets[0][0], targets[0][1])

        all_tools: List[Dict[str, Any]] = []
        for name, session in targets:
            try:
                all_tools.extend(self._list_tools_for_session(name, session))
            except MCPBridgeError as exc:
                logger.warning("Skipping MCP server '%s' during list_tools: %s", name, exc)
        return all_tools

    @staticmethod
    def _validate_timeout(timeout: Any, server_name: str) -> float:
        try:
            timeout_val = float(timeout)
        except (TypeError, ValueError) as exc:
            raise MCPBridgeError("INVALID_TIMEOUT", "Timeout must be positive.", server_name) from exc
        if not math.isfinite(timeout_val) or timeout_val <= 0:
            raise MCPBridgeError("INVALID_TIMEOUT", "Timeout must be positive.", server_name)
        return timeout_val

    def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout: float = 30.0,
    ) -> Dict[str, Any]:
        if not server_name or not isinstance(server_name, str):
            raise MCPBridgeError("INVALID_SERVER_NAME", "Server name must be a non-empty string.")
        if not tool_name or not isinstance(tool_name, str):
            raise MCPBridgeError("INVALID_TOOL_NAME", "Tool name must be a non-empty string.", server_name)
        if arguments is not None and not isinstance(arguments, dict):
            raise MCPBridgeError("INVALID_ARGUMENTS", "MCP tool arguments must be a JSON object.", server_name)

        timeout_val = self._validate_timeout(timeout, server_name)

        with self._lock:
            session = self._get_or_create_session(server_name)
        if isinstance(session, _RemoteMCPSession):
            sanitized_args, was_redacted = _sanitize_outbound_value(arguments or {}, self._network_policy)
            try:
                res = session.call_tool(tool_name, arguments=sanitized_args, timeout=timeout_val)
            except Exception as exc:
                self._network_policy.record_outbound_audit(
                    "mcp_call",
                    session.url,
                    "error",
                    f"server={server_name} tool={tool_name} error={exc}",
                    redacted=was_redacted,
                )
                raise
            self._network_policy.record_outbound_audit(
                "mcp_call",
                session.url,
                "allowed" if res.get("ok") else "tool_error",
                f"server={server_name} tool={tool_name}",
                redacted=was_redacted,
            )
            return res
        return session.call_tool(tool_name, arguments=arguments or {}, timeout=timeout_val)

    def list_resources(self, server_name: Optional[str] = None) -> List[Dict[str, Any]]:
        targets = self._collect_sessions(server_name, "list_resources")
        if server_name is not None:
            return targets[0][1].list_resources()

        all_resources: List[Dict[str, Any]] = []
        for name, session in targets:
            try:
                all_resources.extend(session.list_resources())
            except MCPBridgeError as exc:
                logger.warning("Skipping MCP server '%s' during list_resources: %s", name, exc)
        return all_resources

    def read_resource(self, server_name: str, uri: str, timeout: float = 30.0) -> Dict[str, Any]:
        if not server_name or not isinstance(server_name, str):
            raise MCPBridgeError("INVALID_SERVER_NAME", "Server name must be a non-empty string.")
        clean_uri = _validate_resource_uri(uri, server_name)
        timeout_val = self._validate_timeout(timeout, server_name)

        with self._lock:
            session = self._get_or_create_session(server_name)
        if isinstance(session, _RemoteMCPSession):
            try:
                res = session.read_resource(clean_uri, timeout=timeout_val)
            except Exception as exc:
                self._network_policy.record_outbound_audit(
                    "mcp_read_resource",
                    session.url,
                    "error",
                    f"server={server_name} uri={clean_uri} error={exc}",
                )
                raise
            self._network_policy.record_outbound_audit(
                "mcp_read_resource",
                session.url,
                "allowed",
                f"server={server_name} uri={clean_uri}",
            )
            return res
        return session.read_resource(clean_uri, timeout=timeout_val)

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
            self._session_fingerprints.clear()
        for session in sessions:
            try:
                session.close()
            except Exception:
                pass

    def __enter__(self) -> "MCPBridgeManager":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close_all()


mcp_bridge = MCPBridgeManager()
atexit.register(mcp_bridge.close_all)
