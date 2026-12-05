"""DataPilot OS — Execution Trace & Logging Hygiene Foundation.

Provides async/thread-safe request trace correlation via contextvars,
side-effect-free PII and secret sanitization for log lines, origin/target
resolution for error diagnostics, quiet health-probe access log filtering, and
idempotent root logging configuration.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import json
import logging
import os
import re
import sys
import traceback
from collections.abc import Mapping
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set
from uuid import uuid4

trace_request_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "trace_request_id", default=None
)

_WORKSPACE_ROOT: Path = Path(__file__).resolve().parents[2]
_LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

_SENSITIVE_KEY_SUBSTRINGS = (
    "token",
    "password",
    "passwd",
    "secret",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "cookie",
    "private_key",
)
_OMITTED_KEY_NAMES = frozenset({"image_base64", "plot_image", "data_url", "images"})

_QUIET_PROBE_PATHS = frozenset({"/health", "/livez", "/api/v2/health", "/favicon.ico"})
_QUIET_PROBE_METHODS = frozenset({"GET", "HEAD"})
_ACCESS_MSG_RE = re.compile(
    r'"?(GET|HEAD)\s+([^\s?"#]+)(?:\?[^\s"]*)?(?:\s+HTTP/\S+)?"?\s+(\d{3})\b',
    re.IGNORECASE,
)

_PII_SCANNER: Any = None


def _get_pii_scanner() -> Any:
    global _PII_SCANNER
    if _PII_SCANNER is None:
        from backend.governance.pii_sanitizer import PIIScanner

        _PII_SCANNER = PIIScanner()
    return _PII_SCANNER


def get_trace_request_id(default: str = "ephemeral") -> str:
    """Return the active trace request ID, or ``default`` when unset/empty."""
    value = trace_request_id.get()
    if value is not None:
        stripped = str(value).strip()
        if stripped:
            return stripped
    return default


def set_trace_request_id(req_id: Optional[str]) -> contextvars.Token:
    """Set the active trace request ID in the current execution context."""
    normalized = _collapse_whitespace(str(req_id)).strip() if req_id is not None else None
    if normalized == "":
        normalized = None
    return trace_request_id.set(normalized)


def reset_trace_request_id(token: Optional[contextvars.Token] = None) -> None:
    """Reset the active trace request ID to the previous token or ``None``."""
    if token is not None:
        trace_request_id.reset(token)
    else:
        trace_request_id.set(None)


@contextmanager
def trace_scope(req_id: Optional[str] = None) -> Iterator[str]:
    """Bind a trace request ID for the duration of a block and restore on exit."""
    resolved = _collapse_whitespace(str(req_id)).strip() if req_id is not None else ""
    if not resolved:
        resolved = f"req-{uuid4().hex[:8]}"
    token = trace_request_id.set(resolved)
    try:
        yield resolved
    finally:
        trace_request_id.reset(token)


def _collapse_whitespace(text: str) -> str:
    return re.sub(r"[\r\n\t]+", " ", text)


def _sanitize_text(text: str, max_len: int = 240) -> str:
    """Redact secrets and PII from text without mutating pii_vault state."""
    from backend.agent.security import redact_secrets

    cleaned = _collapse_whitespace(text)
    cleaned = redact_secrets(cleaned)
    scanner = _get_pii_scanner()
    try:
        detections = scanner.scan_text(cleaned)
    except re.error:
        detections = []
    if detections:
        for det in sorted(detections, key=lambda d: d.start_idx, reverse=True):
            cleaned = f"{cleaned[:det.start_idx]}{det.masked_value}{cleaned[det.end_idx:]}"
    if max_len <= 0:
        return ""
    if len(cleaned) > max_len:
        if max_len <= 3:
            return cleaned[:max_len]
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _key_override(key: Any) -> Optional[str]:
    key_lower = str(key).lower()
    if key_lower.strip() in _OMITTED_KEY_NAMES:
        return "<omitted>"
    if any(sub in key_lower for sub in _SENSITIVE_KEY_SUBSTRINGS):
        return "[REDACTED]"
    return None


def sanitize_for_trace(value: Any, max_len: int = 240, max_depth: int = 3) -> Any:
    """Return a side-effect-free, redacted, bounded representation for trace logs."""
    seen: Set[int] = set()

    def _sanitize(val: Any, depth: int) -> Any:
        if val is None or isinstance(val, (bool, int, float)):
            return val
        if isinstance(val, str):
            return _sanitize_text(val, max_len=max_len)
        if isinstance(val, (bytes, bytearray)):
            return f"<bytes len={len(val)}>"
        if isinstance(val, Mapping):
            obj_id = id(val)
            if obj_id in seen:
                return "<cycle>"
            if depth >= max_depth:
                return f"<dict len={len(val)}>"
            seen.add(obj_id)
            try:
                items = list(val.items())
                out: Dict[str, Any] = {}
                for k, v in items[:12]:
                    safe_k = _sanitize_text(str(k), max_len=max_len)
                    override = _key_override(k)
                    out[safe_k] = override if override is not None else _sanitize(v, depth + 1)
                if len(items) > 12:
                    out["…"] = f"(+{len(items) - 12})"
                return out
            finally:
                seen.discard(obj_id)
        if isinstance(val, (list, tuple, set)):
            obj_id = id(val)
            if obj_id in seen:
                return "<cycle>"
            seq = list(val)
            if depth >= max_depth:
                return f"<list len={len(seq)}>"
            seen.add(obj_id)
            try:
                out_list: List[Any] = [_sanitize(item, depth + 1) for item in seq[:8]]
                if len(seq) > 8:
                    out_list.append(f"…(+{len(seq) - 8})")
                return out_list
            finally:
                seen.discard(obj_id)
        return _sanitize_text(str(val), max_len=max_len)

    return _sanitize(value, 0)


def _unwrap_target(target: Any) -> Any:
    obj = getattr(target, "__func__", target)
    while isinstance(obj, functools.partial):
        obj = obj.func
    return obj


def format_target(target: Any) -> Optional[str]:
    """Return ``module.qualname`` for a function, bound method, class, or callable."""
    if target is None:
        return None
    obj = _unwrap_target(target)
    qualname = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
    module = getattr(obj, "__module__", None)
    if qualname is None:
        cls = type(obj)
        module = getattr(cls, "__module__", None)
        qualname = getattr(cls, "__qualname__", None) or getattr(cls, "__name__", None)
    if not qualname:
        return None
    return f"{module}.{qualname}" if module else str(qualname)


def _to_workspace_relpath(filename: Optional[str]) -> Optional[str]:
    if not filename:
        return None
    try:
        resolved = Path(filename).resolve()
        return resolved.relative_to(_WORKSPACE_ROOT).as_posix()
    except (OSError, ValueError):
        return None


def resolve_origin(exc: Optional[BaseException] = None, target: Any = None) -> Optional[str]:
    """Resolve ``relpath:lineno`` from an exception traceback or inspectable target."""
    if exc is not None and exc.__traceback__ is not None:
        frames = traceback.extract_tb(exc.__traceback__)
        if frames:
            for frame in reversed(frames):
                rel = _to_workspace_relpath(frame.filename)
                if (
                    rel
                    and Path(rel).name != "execution_trace.py"
                    and (rel.startswith("backend/") or rel.startswith("modules/"))
                ):
                    return f"{rel}:{frame.lineno}"
            for frame in reversed(frames):
                rel = _to_workspace_relpath(frame.filename)
                if rel and Path(rel).name != "execution_trace.py":
                    return f"{rel}:{frame.lineno}"
            last = frames[-1]
            return f"{Path(last.filename).name}:{last.lineno}"

    if target is not None:
        obj = _unwrap_target(target)
        try:
            source_file = inspect.getsourcefile(obj)
            _, lineno = inspect.getsourcelines(obj)
        except (TypeError, OSError):
            return None
        if not source_file:
            return None
        rel = _to_workspace_relpath(source_file)
        display_path = rel if rel is not None else Path(source_file).name
        return f"{display_path}:{lineno}"

    return None


def _format_trace_field(key: str, value: Any) -> str:
    safe_key = _collapse_whitespace(str(key)).strip()
    override = _key_override(safe_key)
    if override is not None:
        return f"{safe_key}={override}"
    sanitized = sanitize_for_trace(value)
    if isinstance(sanitized, (dict, list)):
        rendered = _collapse_whitespace(
            json.dumps(sanitized, separators=(",", ":"), ensure_ascii=False, default=str)
        )
    else:
        rendered = _collapse_whitespace(str(sanitized))
    return f"{safe_key}={rendered}"


def trace_event(
    hop: str,
    *,
    req_id: Optional[str] = None,
    level: int = logging.INFO,
    **fields: Any,
) -> str:
    """Emit a single-line sanitized trace record to ``datapilot.trace`` (and session log)."""
    raw_req = _collapse_whitespace(str(req_id)).strip() if req_id is not None else ""
    resolved_req = raw_req or _collapse_whitespace(get_trace_request_id()).strip() or "ephemeral"
    hop_clean = _collapse_whitespace(str(hop)).strip()
    parts = [_format_trace_field(k, v) for k, v in fields.items() if v is not None]
    line = f"TRACE | req={resolved_req} | hop={hop_clean}"
    if parts:
        line = f"{line} | {' '.join(parts)}"

    logging.getLogger("datapilot.trace").log(level, line)

    if os.getenv("DATAPILOT_SESSION_LOG", "").strip():
        try:
            from backend.core import session_telemetry

            session_telemetry.write_session_line(line)
        except ImportError:
            pass

    return line


class HealthProbeAccessFilter(logging.Filter):
    """Suppress routine successful GET/HEAD access logs on health probes."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 5:
            _, raw_method, raw_path, _, raw_status = args
            method = str(raw_method).upper().strip()
            path = str(raw_path).split("?", 1)[0].strip()
            try:
                status_code = int(raw_status)
            except (TypeError, ValueError):
                return True
            if method in _QUIET_PROBE_METHODS and path in _QUIET_PROBE_PATHS and status_code < 400:
                return False
            return True

        try:
            msg = record.getMessage()
        except Exception:
            return True
        match = _ACCESS_MSG_RE.search(msg)
        if match:
            method = match.group(1).upper()
            path = match.group(2).strip()
            status_code = int(match.group(3))
            if method in _QUIET_PROBE_METHODS and path in _QUIET_PROBE_PATHS and status_code < 400:
                return False
        return True


def attach_uvicorn_access_filter(logger_name: str = "uvicorn.access") -> bool:
    """Attach ``HealthProbeAccessFilter`` idempotently to ``logger_name``."""
    uv_logger = logging.getLogger(logger_name)
    if any(isinstance(f, HealthProbeAccessFilter) for f in uv_logger.filters):
        return False
    uv_logger.addFilter(HealthProbeAccessFilter())
    return True


def configure_root_logging(*, console: Optional[bool] = None, level: int = logging.INFO) -> None:
    """Configure root rotating-file and console logging idempotently."""
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    formatter = logging.Formatter(_LOG_FORMAT)

    log_path = os.getenv("DATAPILOT_LOG_FILE", "").strip()
    if log_path:
        abs_path = os.path.abspath(log_path)
        norm_path = os.path.normcase(abs_path)
        has_file_handler = any(
            isinstance(h, RotatingFileHandler)
            and os.path.normcase(os.path.abspath(getattr(h, "baseFilename", ""))) == norm_path
            for h in root_logger.handlers
        )
        if not has_file_handler:
            try:
                log_dir = os.path.dirname(abs_path)
                if log_dir:
                    os.makedirs(log_dir, exist_ok=True)
                file_handler = RotatingFileHandler(
                    abs_path,
                    maxBytes=2 * 1024 * 1024,
                    backupCount=3,
                    encoding="utf-8",
                )
                file_handler.setFormatter(formatter)
                root_logger.addHandler(file_handler)
            except OSError as exc:
                sys.stderr.write(f"Warning: could not open DATAPILOT_LOG_FILE '{abs_path}': {exc}\n")

    disable_console = (console is False) or (os.getenv("DATAPILOT_NO_CONSOLE_LOG", "").strip() == "1")
    if not disable_console:
        console_handlers = [
            h
            for h in root_logger.handlers
            if isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
            and not type(h).__module__.startswith("_pytest")
        ]
        if not console_handlers:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            root_logger.addHandler(console_handler)
        elif len(console_handlers) > 1:
            for extra in console_handlers[1:]:
                root_logger.removeHandler(extra)
