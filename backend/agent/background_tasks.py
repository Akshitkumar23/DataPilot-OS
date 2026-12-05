"""
DataPilot OS — Workspace-Governed Background Task Manager.
Launches non-blocking subprocesses inside authorized workspaces with fail-closed
command validation, bounded stdout/stderr ring buffers, stdin forwarding, and
clean Windows/POSIX process-tree termination.
"""

from __future__ import annotations

import collections
import os
import shlex
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Literal, Optional, Set, Tuple

from backend.agent import tools as agent_tools
from backend.agent.audit import agent_audit
from backend.agent.command_broker import SandboxUnavailableError, command_broker
from backend.agent.command_manifest import CommandManifest
from backend.agent.windows_sandbox import SandboxedProcess
from backend.agent.permissions import workspace_registry
from backend.agent.security import (
    SecurityContainmentError,
    clean_windows_path,
    redact_secrets,
    revalidate_path_containment,
)

BackgroundTaskStatus = Literal["running", "completed", "failed", "stopped"]

MAX_OUTPUT_BUFFER_LINES = 400
MAX_LINE_LENGTH = 16384

_EXTRA_SHELL_INTERPRETERS: Set[str] = {
    "zsh",
    "zsh.exe",
    "fish",
    "wsl",
    "wsl.exe",
    "mshta",
    "mshta.exe",
}

_DESTRUCTIVE_COMMANDS: Set[str] = {
    "rm",
    "shred",
    "mkfs",
    "dd",
    "format",
    "diskpart",
    "fdisk",
    "shutdown",
    "reboot",
    "halt",
    "poweroff",
    "taskkill",
    "kill",
    "pkill",
    "killall",
    "chmod",
    "chown",
    "sudo",
    "su",
    "runas",
    "env",
    "xargs",
    "nohup",
    "reg",
    "regedit",
    "sc",
    "net",
    "netsh",
    "bcdedit",
    "takeown",
    "icacls",
    "cipher",
    "attrib",
}

_BLOCKED_GLOBAL_CHARS: Tuple[str, ...] = ("&", "|", ">", "<", "^", "`", "\n", "\r", "\0")
_BLOCKED_BATCH_ARG_CHARS: Tuple[str, ...] = ("%", "!", "&", "|", ">", "<", "^", '"', "\n", "\r")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _has_unquoted_operator(command: str, targets: Set[str]) -> bool:
    """Detect shell operators or expansion tokens appearing outside quotes."""
    quote_char: Optional[str] = None
    escaped = False
    for ch in command:
        if escaped:
            escaped = False
            continue
        if quote_char == '"' and ch == "\\":
            escaped = True
            continue
        if quote_char is None:
            if ch in ('"', "'"):
                quote_char = ch
            elif ch in targets:
                return True
        elif ch == quote_char:
            quote_char = None
    return False


def _parse_command_tokens(command: str) -> List[str]:
    """Tokenize command safely without silent fallback on malformed quotes."""
    tokens = shlex.split(command, posix=False if sys.platform == "win32" else True)
    cleaned: List[str] = []
    for token in tokens:
        if len(token) >= 2 and (
            (token.startswith('"') and token.endswith('"'))
            or (token.startswith("'") and token.endswith("'"))
        ):
            cleaned.append(token[1:-1])
        else:
            cleaned.append(token)
    return cleaned


def is_command_blocked(command: str) -> Tuple[bool, Optional[str], Optional[str]]:
    """Validate command syntax and fail closed on shell escapes or destructive commands.

    Returns (blocked, error_code, error_message).
    """
    if not isinstance(command, str) or not command.strip():
        return True, "EMPTY_COMMAND", "Command string cannot be empty."

    tools_checker = getattr(agent_tools, "is_command_blocked", None)
    if callable(tools_checker):
        res = tools_checker(command)
        if isinstance(res, tuple):
            blocked = bool(res[0])
            reason = str(res[1]) if len(res) > 1 and res[1] else "Command is blocked by policy."
            if blocked:
                return True, "COMMAND_BLOCKED", reason
        elif res:
            return True, "COMMAND_BLOCKED", "Command is blocked by policy."

    if any(ch in command for ch in _BLOCKED_GLOBAL_CHARS) or "$(" in command or "${" in command:
        return (
            True,
            "UNTRUSTED_SHELL_OPERATOR",
            "Command contains untrusted shell chaining, redirection, or command substitution operators.",
        )

    if _has_unquoted_operator(command, {";", "%"}):
        return (
            True,
            "UNTRUSTED_SHELL_OPERATOR",
            "Command contains unquoted shell separator or variable expansion characters.",
        )

    try:
        cmd_list = _parse_command_tokens(command)
    except ValueError as exc:
        return True, "INVALID_COMMAND_SYNTAX", f"Malformed command quoting: {exc}"

    if not cmd_list:
        return True, "EMPTY_COMMAND", "Command string cannot be empty."

    first_raw = cmd_list[0].split(";")[0].split(",")[0].split("=")[0].strip("() \t'\"")
    first_lower = first_raw.lower().rstrip(".")
    first_base = os.path.basename(first_lower).rstrip(".")
    first_stem = first_base[:-4] if first_base.endswith(".exe") else first_base

    shell_interpreters = agent_tools._SHELL_INTERPRETERS | _EXTRA_SHELL_INTERPRETERS
    if first_base in shell_interpreters or first_lower in shell_interpreters or first_stem in shell_interpreters:
        return (
            True,
            "UNTRUSTED_SHELL_OPERATOR",
            f"Direct invocation of shell interpreter '{first_base}' is disallowed.",
        )

    disallowed_builtins = agent_tools._DISALLOWED_SHELL_BUILTINS
    if first_base in disallowed_builtins or first_stem in disallowed_builtins:
        return (
            True,
            "BUILTIN_DISALLOWED",
            f"Destructive shell builtin '{cmd_list[0]}' is disallowed in background tasks.",
        )

    if first_base in _DESTRUCTIVE_COMMANDS or first_stem in _DESTRUCTIVE_COMMANDS:
        return (
            True,
            "COMMAND_BLOCKED",
            f"Destructive command '{first_base}' is disallowed in background tasks.",
        )

    return False, None, None


def _kill_process_tree(pid: int) -> None:
    """Terminate a background process and all descendants on Windows or POSIX."""
    if pid > 0:
        agent_tools._kill_process_tree(pid)


@dataclass
class _BackgroundTaskRecord:
    task_id: str
    command: str
    label: str
    workspace_path: str
    proc: SandboxedProcess
    started_at: str
    status: BackgroundTaskStatus = "running"
    exit_code: Optional[int] = None
    finished_at: Optional[str] = None
    stop_requested: bool = False
    output_buffer: Deque[str] = field(
        default_factory=lambda: collections.deque(maxlen=MAX_OUTPUT_BUFFER_LINES)
    )
    io_lock: threading.Lock = field(default_factory=threading.Lock)
    reader_thread: Optional[threading.Thread] = None
    notified: bool = False


class BackgroundTaskManager:
    """Thread-safe manager for authorized non-blocking workspace background processes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: Dict[str, _BackgroundTaskRecord] = {}
        self._notifications: List[Dict[str, Any]] = []
        self._notify_cond = threading.Condition(self._lock)

    def _record_completion_notification_locked(self, task: _BackgroundTaskRecord) -> None:
        if task.notified or task.status == "running":
            return
        task.notified = True
        summary = self._serialize_summary(task)
        tail_lines = list(task.output_buffer)[-10:]
        summary["event"] = "background_task_finished"
        summary["killed"] = bool(task.stop_requested)
        summary["output_tail"] = "\n".join(tail_lines)
        self._notifications.append(summary)
        if len(self._notifications) > 500:
            del self._notifications[: len(self._notifications) - 500]
        self._notify_cond.notify_all()

    def drain_notifications(self) -> List[Dict[str, Any]]:
        """Atomically drain and clear pending completion notifications."""
        with self._lock:
            drained = [dict(item) for item in self._notifications]
            self._notifications.clear()
            return drained

    def _resolve_workspace(self, workspace_path: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        authorized = workspace_registry.get_authorized_workspaces()
        target_ws = (
            workspace_path
            if workspace_path is not None
            else workspace_registry.get_active_workspace()
        )
        if not authorized or not target_ws or not str(target_ws).strip():
            return None, "NO_WORKSPACE", "No authorized workspace is active."

        try:
            canon_ws = revalidate_path_containment(target_ws, authorized)
        except SecurityContainmentError as exc:
            code = "NO_WORKSPACE" if exc.code == "NO_AUTHORIZED_WORKSPACE" else exc.code
            return None, code, exc.message

        if not os.path.isdir(canon_ws):
            return None, "NOT_A_DIRECTORY", f"Workspace path is not an existing directory: {canon_ws}"

        return canon_ws, None, None

    def _prepare_executable(
        self,
        command: str,
        canon_ws: str,
    ) -> Tuple[Optional[List[str]], Optional[str], Optional[str]]:
        blocked, err_code, err_msg = is_command_blocked(command)
        if blocked:
            return None, err_code, err_msg

        cmd_list = _parse_command_tokens(command)
        authorized = workspace_registry.get_authorized_workspaces()
        exe_token = clean_windows_path(cmd_list[0])

        # Enforce workspace containment for explicit relative executable paths (e.g. ../outside/bin)
        if ("/" in exe_token or "\\" in exe_token) and not os.path.isabs(exe_token):
            candidate = os.path.join(canon_ws, exe_token)
            try:
                revalidate_path_containment(candidate, authorized)
            except SecurityContainmentError as exc:
                return None, exc.code, exc.message

        resolved_exe, exe_status, exe_err = agent_tools.resolve_trusted_executable(
            cmd_list[0],
            canon_ws,
            authorized,
        )
        if exe_status in ("UNTRUSTED_BATCH_FILE", "UNTRUSTED_SHELL_OPERATOR", "EXECUTABLE_NOT_FOUND") or not resolved_exe:
            return None, exe_status, exe_err or f"Unable to resolve trusted executable '{cmd_list[0]}'."

        if exe_status == "TRUSTED_BATCH":
            for arg in cmd_list[1:]:
                if any(op in arg for op in _BLOCKED_BATCH_ARG_CHARS):
                    return (
                        None,
                        "UNTRUSTED_SHELL_OPERATOR",
                        "Arguments to batch executables cannot contain shell expansion or redirection operators.",
                    )

        cmd_list[0] = resolved_exe
        return cmd_list, None, None

    def _stream_output(self, task: _BackgroundTaskRecord) -> None:
        proc = task.proc
        try:
            if proc.stdout is not None:
                while True:
                    raw_line = proc.stdout.readline(MAX_LINE_LENGTH)
                    if raw_line == "":
                        break
                    clean_line = redact_secrets(raw_line.rstrip("\r\n"))
                    with self._lock:
                        task.output_buffer.append(clean_line)
        except Exception as exc:
            with self._lock:
                task.output_buffer.append(f"[STREAM_ERROR] {redact_secrets(str(exc))}")
        finally:
            returncode: Optional[int]
            try:
                returncode = proc.wait()
            except Exception:
                returncode = proc.poll()

            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if proc.stdin is not None:
                with task.io_lock:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass

            with self._lock:
                if task.status == "running":
                    task.exit_code = returncode
                    task.finished_at = _utc_now_iso()
                    if task.stop_requested:
                        task.status = "stopped"
                    elif returncode == 0:
                        task.status = "completed"
                    else:
                        task.status = "failed"
                    self._record_completion_notification_locked(task)

            agent_audit.log(
                task_id=task.task_id,
                operation="background_task_exit",
                path=task.workspace_path,
                command=task.command,
                exit_code=returncode,
                status="CANCELLED" if task.stop_requested else ("SUCCESS" if returncode == 0 else "FAILED"),
                details={"label": task.label, "final_status": task.status},
            )

    @staticmethod
    def _serialize_summary(task: _BackgroundTaskRecord) -> Dict[str, Any]:
        return {
            "task_id": task.task_id,
            "label": task.label,
            "command": task.command,
            "workspace_path": task.workspace_path,
            "pid": task.proc.pid,
            "status": task.status,
            "exit_code": task.exit_code,
            "started_at": task.started_at,
            "finished_at": task.finished_at,
            "line_count": len(task.output_buffer),
        }

    def start(
        self,
        command: str,
        workspace_path: Optional[str] = None,
        label: str = "",
        reduced_isolation_approved: bool = False,
    ) -> Dict[str, Any]:
        """Validate workspace and command safety, then launch a non-blocking subprocess."""
        canon_ws, ws_code, ws_err = self._resolve_workspace(workspace_path)
        if ws_code or not canon_ws:
            return {
                "ok": False,
                "error_code": ws_code or "NO_WORKSPACE",
                "error": ws_err or "No authorized workspace is active.",
            }

        cmd_list, cmd_code, cmd_err = self._prepare_executable(command, canon_ws)
        if cmd_code or not cmd_list:
            return {
                "ok": False,
                "error_code": cmd_code or "COMMAND_BLOCKED",
                "error": cmd_err or "Command rejected by workspace security policy.",
            }

        try:
            safe_env = {
                key: os.environ[key]
                for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT")
                if key in os.environ
            }
            manifest = CommandManifest.create(
                executable=cmd_list[0],
                argv=cmd_list,
                cwd=canon_ws,
                read_paths=(canon_ws,),
                write_paths=(canon_ws,),
                env=safe_env,
                stdin_mode="text",
                effect_class="non_reversible",
            )
            proc = command_broker.start(
                manifest,
                allow_reduced_isolation=bool(reduced_isolation_approved),
            )
        except SandboxUnavailableError as exc:
            return {
                "ok": False,
                "error_code": "REDUCED_ISOLATION_APPROVAL_REQUIRED",
                "error": str(exc),
            }
        except Exception as exc:
            return {
                "ok": False,
                "error_code": "SPAWN_FAILED",
                "error": redact_secrets(str(exc)),
            }

        task_id = f"bg_{uuid.uuid4().hex[:12]}"
        clean_command = redact_secrets(command.strip())
        clean_label = str(label or "").strip() or clean_command[:80]
        record = _BackgroundTaskRecord(
            task_id=task_id,
            command=clean_command,
            label=clean_label,
            workspace_path=canon_ws,
            proc=proc,
            started_at=_utc_now_iso(),
        )
        reader = threading.Thread(
            target=self._stream_output,
            args=(record,),
            name=f"datapilot-bg-{task_id}",
            daemon=True,
        )
        record.reader_thread = reader

        with self._lock:
            self._tasks[task_id] = record

        reader.start()
        agent_audit.log(
            task_id=task_id,
            operation="background_task_start",
            path=canon_ws,
            command=clean_command,
            status="SUCCESS",
            details={"label": clean_label, "pid": proc.pid},
        )

        with self._lock:
            summary = self._serialize_summary(record)
        return {
            "ok": True,
            **summary,
            "isolation_mode": proc.isolation_mode,
            "manifest_hash": proc.manifest_hash,
            "job_enforced": proc.job_enforced,
            "isolation_warning": proc.warning,
        }

    def list_tasks(self) -> List[Dict[str, Any]]:
        """List all tracked background tasks with current lifecycle status."""
        with self._lock:
            return [self._serialize_summary(task) for task in self._tasks.values()]

    def status(self, task_id: str, tail_lines: int = 40) -> Optional[Dict[str, Any]]:
        """Return task metadata and the latest tail_lines from its bounded output buffer."""
        if not isinstance(task_id, str) or not task_id.strip():
            return None
        key = task_id.strip()
        try:
            count = int(tail_lines)
        except (TypeError, ValueError):
            count = 40

        with self._lock:
            task = self._tasks.get(key)
            if task is None:
                return None
            summary = self._serialize_summary(task)
            if count <= 0:
                lines: List[str] = []
            else:
                lines = list(task.output_buffer)[-count:]

        return {
            **summary,
            "output_lines": lines,
            "output": "\n".join(lines),
        }

    def send_input(self, task_id: str, data: str) -> Dict[str, Any]:
        """Write text input to a running background task's stdin."""
        if not isinstance(data, str):
            return {
                "ok": False,
                "error_code": "INVALID_INPUT",
                "error": "Input data must be a string.",
            }
        if not isinstance(task_id, str) or not task_id.strip():
            return {
                "ok": False,
                "error_code": "TASK_NOT_FOUND",
                "error": "Task ID must be a non-empty string.",
            }

        key = task_id.strip()
        with self._lock:
            task = self._tasks.get(key)
            if task is None:
                return {
                    "ok": False,
                    "error_code": "TASK_NOT_FOUND",
                    "error": f"Background task '{key}' not found.",
                }
            if task.status != "running" or task.proc.poll() is not None:
                return {
                    "ok": False,
                    "error_code": "TASK_NOT_RUNNING",
                    "error": f"Background task '{key}' is not running (status={task.status}).",
                }
            io_lock = task.io_lock
            stdin = task.proc.stdin

        with io_lock:
            if stdin is None or stdin.closed:
                return {
                    "ok": False,
                    "error_code": "STDIN_UNAVAILABLE",
                    "error": f"Standard input is unavailable for task '{key}'.",
                }
            try:
                stdin.write(data)
                stdin.flush()
            except Exception as exc:
                return {
                    "ok": False,
                    "error_code": "STDIN_ERROR",
                    "error": redact_secrets(str(exc)),
                }

        return {
            "ok": True,
            "task_id": key,
            "bytes_written": len(data.encode("utf-8", errors="replace")),
        }

    def stop(self, task_id: str) -> Dict[str, Any]:
        """Terminate a background task's entire process tree cleanly on Windows or POSIX."""
        if not isinstance(task_id, str) or not task_id.strip():
            return {
                "ok": False,
                "error_code": "TASK_NOT_FOUND",
                "error": "Task ID must be a non-empty string.",
            }

        key = task_id.strip()
        with self._lock:
            task = self._tasks.get(key)
            if task is None:
                return {
                    "ok": False,
                    "error_code": "TASK_NOT_FOUND",
                    "error": f"Background task '{key}' not found.",
                }
            if task.status != "running":
                return {"ok": True, "already_stopped": True, **self._serialize_summary(task)}

            proc = task.proc
            reader = task.reader_thread
            already_exited = proc.poll() is not None
            if not already_exited:
                task.stop_requested = True

        if not already_exited:
            _kill_process_tree(proc.pid)
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=3)
            except Exception:
                pass

        if reader is not None and reader.is_alive():
            reader.join(timeout=2)

        with self._lock:
            if task.status == "running":
                task.status = "stopped" if task.stop_requested else ("completed" if proc.poll() == 0 else "failed")
                task.exit_code = proc.poll()
                task.finished_at = _utc_now_iso()
                self._record_completion_notification_locked(task)
            summary = self._serialize_summary(task)

        return {"ok": True, "already_stopped": already_exited and not task.stop_requested, **summary}


background_task_manager = BackgroundTaskManager()

__all__ = [
    "BackgroundTaskStatus",
    "MAX_OUTPUT_BUFFER_LINES",
    "is_command_blocked",
    "BackgroundTaskManager",
    "background_task_manager",
]
