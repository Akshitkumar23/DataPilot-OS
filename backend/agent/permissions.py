"""
DataPilot OS — Granular Permission Engine & Workspace Governance.
Enforces execution-time permissions inside the trusted backend tool boundary.
Model-generated plans are strictly treated as untrusted candidate proposals.
"""

from __future__ import annotations

import os
import hashlib
import hmac
import json
import re
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from pydantic import BaseModel, Field

from backend.agent.security import (
    SecurityContainmentError,
    clean_windows_path,
    is_path_contained,
    resolve_canonical_path,
    revalidate_path_containment,
    set_full_access_enabled,
)
from backend.core.session_context import current_session


class AgentPolicy(str, Enum):
    REVIEW = "review"
    AUTO_EDIT = "auto_edit"
    AUTONOMOUS = "autonomous"


# System-level commands keep the approval gate even under AUTONOMOUS policy.
_SYSTEM_LEVEL_COMMAND_TOKENS: Set[str] = {
    "shutdown", "restart", "logoff", "format", "diskpart", "fdisk",
    "bcdedit", "bootrec", "reg", "regedit", "sc", "net", "netsh",
    "taskkill", "tskill", "cipher", "takeown", "icacls", "cacls",
    "mountvol", "wmic", "msconfig", "sfc", "chkdsk", "defrag",
}

# Interpreters that can smuggle system-level actions through an inline payload
# (e.g. ``python -c "os.system('shutdown /s')"``) instead of a direct command.
_INTERPRETER_EXECUTABLES: Set[str] = {
    "python", "python3", "py", "node", "nodejs", "perl", "ruby", "php",
    "lua", "powershell", "pwsh", "cmd", "bash", "sh", "zsh", "dash",
    "ksh", "wscript", "cscript", "mshta", "rundll32", "regsvr32", "osascript",
}

# Flags that make an interpreter execute an inline payload rather than a file.
_INLINE_EVAL_FLAGS: Set[str] = {
    "-c", "/c", "/k", "-e", "-r", "--eval", "-command", "-encodedcommand",
    "-enc", "-ec", "-e",
}

# Wrappers that prefix the real command; skip them (and their options) when
# identifying the effective executable of a command segment.
_PRIVILEGE_WRAPPERS: Set[str] = {
    "sudo", "runas", "start", "call", "exec", "nohup", "env", "command", "builtin",
}

_COMMAND_SEGMENT_SPLIT = re.compile(r"&&|\|\||[;|&\n\r]")
_COMMAND_TOKEN_SPLIT = re.compile(r"[\s\"'`;&|<>(),]+")

# Dangerous operations appearing inside an interpreter payload or script text.
_PAYLOAD_RISK_PATTERN = re.compile(
    r"(?i)(?:"
    r"\b(?:shutdown|logoff|format|diskpart|fdisk|mkfs|bcdedit|bootrec|vssadmin|"
    r"regedit|taskkill|tskill|msconfig|chkdsk|defrag)(?:\.exe)?\b"
    r"|\b(?:stop|restart)-computer\b"
    r"|\bremove-item\b[^\n]*-(?:recurse|force)"
    r"|\bdel\b[^\n]*/[fsq]"
    r"|\b(?:rd|rmdir)\b[^\n]*/s\b"
    r"|\brm\s+-[a-z]*[rf][a-z]*\s+[/~]"
    r"|\b(?:net\s+user|sc\s+(?:stop|delete|config)|cipher\s+/w|takeown|icacls|cacls)\b"
    r"|\bwmic\b[^\n]*\bdelete\b"
    r"|\b(?:os\.system|os\.popen|os\.remove|os\.rmdir|shutil\.rmtree|pty\.spawn"
    r"|subprocess\.(?:run|call|popen|check_output|check_call))\b"
    r")"
)


def _normalized_executable(token: str) -> str:
    name = os.path.basename(token.strip("\"'` ").lower())
    for suffix in (".exe", ".com", ".bat", ".cmd", ".ps1"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _iter_command_segments(command: str) -> List[List[str]]:
    segments: List[List[str]] = []
    for raw in _COMMAND_SEGMENT_SPLIT.split(command):
        tokens = [token.strip("\"'`") for token in raw.split() if token.strip("\"'`")]
        if tokens:
            segments.append(tokens)
    return segments


def _segment_executable(tokens: Sequence[str]) -> Tuple[str, List[str]]:
    """Returns (effective executable, remaining tokens) after skipping wrappers
    and leading environment assignments/options."""
    index = 0
    skipped_wrapper = False
    while index < len(tokens):
        token = tokens[index]
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", token):
            index += 1
            continue
        executable = _normalized_executable(token)
        if executable in _PRIVILEGE_WRAPPERS:
            skipped_wrapper = True
            index += 1
            continue
        if skipped_wrapper and token[:1] in {"-", "/"} and ":" not in token:
            index += 1
            continue
        return executable, tokens[index + 1:]
    return "", []


def _is_system_level_command(command: Optional[str]) -> bool:
    text = (command or "").strip()
    if not text:
        return False
    inline_interpreter = False
    for tokens in _iter_command_segments(text):
        executable, rest = _segment_executable(tokens)
        if executable in _SYSTEM_LEVEL_COMMAND_TOKENS:
            return True
        lowered = [token.lower() for token in rest]
        # Encoded/opaque payloads cannot be statically verified, so they always gate.
        if any(flag in {"-encodedcommand", "-enc", "-ec"} for flag in lowered):
            return True
        if executable in _INTERPRETER_EXECUTABLES and any(
            flag in _INLINE_EVAL_FLAGS for flag in lowered
        ):
            inline_interpreter = True
    # Inline payloads are scanned against the whole command because quoted
    # ``;``/``&&`` inside the payload would otherwise split the risky token away.
    return inline_interpreter and bool(_PAYLOAD_RISK_PATTERN.search(text))


def _command_references_denied_path(command: Optional[str]) -> Tuple[bool, str]:
    """Scans every token of a command for explicit-deny filenames (e.g. ``type .env``)."""
    for token in _COMMAND_TOKEN_SPLIT.split(command or ""):
        candidate = token.strip().strip("\\/")
        if not candidate:
            continue
        denied, reason = workspace_registry.is_explicitly_denied(candidate)
        if denied:
            return True, reason
    return False, ""


class AgentAction(str, Enum):
    READ = "read"
    WRITE = "write"
    CREATE = "create"
    PATCH = "patch"
    DELETE = "delete"
    MOVE = "move"
    EXECUTE_COMMAND = "execute_command"
    LIST_DIR = "list_directory"


class CapabilityType(str, Enum):
    READ = "read"
    WRITE = "write"
    PROCESS = "process"
    NETWORK = "network"


class CapabilityGrant(BaseModel):
    """A task-scoped capability. Path-bearing grants are enforced canonically."""

    grant_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    capability: CapabilityType
    scope_path: Optional[str] = None
    expires_at: Optional[datetime] = None
    active: bool = True

    def usable(self, now: Optional[datetime] = None) -> bool:
        current = now or datetime.now(timezone.utc)
        expiry = self.expires_at
        if expiry and expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        return self.active and (expiry is None or expiry > current)


class BoundApproval(BaseModel):
    """One-use approval bound to an exact normalized tool call."""

    token: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    plan_version: str = Field(min_length=1)
    tool_id: str = Field(min_length=1)
    arguments_hash: str = Field(min_length=64, max_length=64)
    grant_ids: Tuple[str, ...] = ()
    expires_at: datetime
    consumed_at: Optional[datetime] = None


def hash_tool_arguments(normalized_args: Mapping[str, Any]) -> str:
    """Return a stable digest for JSON-compatible normalized tool arguments."""
    payload = json.dumps(normalized_args, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _required_capability(tool_id: str) -> CapabilityType:
    tool = tool_id.lower()
    if tool in {"execute_command", "run_verification", "restart_backend"}:
        return CapabilityType.PROCESS
    if tool.startswith(("web_", "http_", "network_")):
        return CapabilityType.NETWORK
    if any(word in tool for word in ("create", "write", "patch", "delete", "move")):
        return CapabilityType.WRITE
    return CapabilityType.READ


class PermissionDeniedError(Exception):
    """Raised when an operation is rejected by policy, boundary containment, or lacks approval."""

    def __init__(
        self,
        code: str,
        message: str,
        action: Optional[str] = None,
        path: Optional[str] = None,
        requires_approval: bool = False,
        approval_details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.action = action
        self.path = path
        self.requires_approval = requires_approval
        self.approval_details = approval_details or {}


class AuthorizationDecision(BaseModel):
    allowed: bool
    requires_approval: bool
    action: AgentAction
    resolved_path: Optional[str] = None
    policy: AgentPolicy
    reason: str = ""
    approval_prompt: Optional[str] = None


class WorkspaceRegistry:
    """Manages active authorized workspaces, permission policies, and explicit deny lists."""

    def __init__(self):
        self._authorized_workspaces: List[str] = []
        self._expanded_roots: List[str] = []
        self._active_workspace: Optional[str] = None
        self._session_authorized: Dict[str, List[str]] = {}
        self._session_active: Dict[str, str] = {}
        self._lock = threading.RLock()
        self._policy: AgentPolicy = AgentPolicy.REVIEW
        self._full_access: bool = False
        self._network_enabled: bool = False
        self._explicit_denies: List[str] = [
            ".datapilot",
            ".env",
            ".env_token",
            "id_rsa",
            "id_ed25519",
        ]
        self._approved_tokens: Set[str] = set()
        self._capability_grants: Dict[str, CapabilityGrant] = {}
        self._bound_approvals: Dict[str, BoundApproval] = {}
        self._policy_version: int = 1
        self._scope_version: int = 1

    def get_policy_version(self) -> int:
        with self._lock:
            return self._policy_version

    def get_scope_version(self) -> int:
        with self._lock:
            return self._scope_version

    def _bump_policy_version(self) -> None:
        with self._lock:
            self._policy_version += 1

    def _bump_scope_version(self) -> None:
        with self._lock:
            self._scope_version += 1

    def authorize_workspace(self, workspace_path: str) -> str:
        """Authorizes a local directory as a valid workspace root.
        
        Rejects root drives as a whole (e.g. 'C:\\') to prevent accidental whole-machine exposure.
        """
        clean = clean_windows_path(workspace_path)
        if not clean or not os.path.exists(clean):
            raise SecurityContainmentError("WORKSPACE_NOT_FOUND", f"Directory does not exist: {workspace_path}")

        canonical = resolve_canonical_path(clean)
        if not os.path.isdir(canonical):
            raise SecurityContainmentError("NOT_A_DIRECTORY", f"Path is not a directory: {workspace_path}")

        # Check against authorizing root drive directly unless whole-laptop access is on
        drive, tail = os.path.splitdrive(canonical)
        if drive and (tail in ("\\", "/", "") or tail.strip("\\/") == ""):
            raise SecurityContainmentError(
                "ROOT_DRIVE_DISALLOWED",
                f"Authorizing an entire root drive ({drive}\\) is disallowed. Select a specific project directory.",
            )

        session = current_session()
        with self._lock:
            if session:
                session_list = self._session_authorized.setdefault(session, [])
                if canonical not in session_list:
                    session_list.append(canonical)
                    self._scope_version += 1
                if session not in self._session_active:
                    self._session_active[session] = canonical
            else:
                if canonical not in self._authorized_workspaces:
                    self._authorized_workspaces.append(canonical)
                    self._scope_version += 1
                if not self._active_workspace:
                    self._active_workspace = canonical

        return canonical

    def revoke_workspace(self, workspace_path: str) -> bool:
        """Revokes authorization for a directory across every session."""
        canonical = os.path.normcase(clean_windows_path(workspace_path))
        removed = False
        with self._lock:
            for w in list(self._authorized_workspaces):
                if os.path.normcase(w) == canonical:
                    self._authorized_workspaces.remove(w)
                    if self._active_workspace and os.path.normcase(self._active_workspace) == canonical:
                        self._active_workspace = self._authorized_workspaces[0] if self._authorized_workspaces else None
                    removed = True
                    break
            for session, workspaces in self._session_authorized.items():
                for w in list(workspaces):
                    if os.path.normcase(w) == canonical:
                        workspaces.remove(w)
                        removed = True
                active = self._session_active.get(session)
                if active and os.path.normcase(active) == canonical:
                    self._session_active.pop(session, None)
            if removed:
                self._scope_version += 1
        return removed

    def get_authorized_workspaces(self) -> List[str]:
        session = current_session()
        with self._lock:
            merged = list(self._authorized_workspaces)
            if self._full_access:
                for root in self._expanded_roots:
                    if root not in merged:
                        merged.append(root)
            if session:
                for w in self._session_authorized.get(session, []):
                    if w not in merged:
                        merged.append(w)
            return merged

    def get_active_workspace(self) -> Optional[str]:
        session = current_session()
        with self._lock:
            if session and session in self._session_active:
                return self._session_active[session]
            return self._active_workspace

    def set_active_workspace(self, workspace_path: str) -> str:
        clean = clean_windows_path(workspace_path)
        canonical = resolve_canonical_path(clean)
        session = current_session()
        if canonical not in self.get_authorized_workspaces():
            self.authorize_workspace(canonical)
        with self._lock:
            if session:
                changed = self._session_active.get(session) != canonical
                self._session_active[session] = canonical
            else:
                changed = self._active_workspace != canonical
                self._active_workspace = canonical
            if changed:
                self._scope_version += 1
        return canonical

    def get_policy(self) -> AgentPolicy:
        return self._policy

    def set_policy(self, policy: AgentPolicy | str) -> AgentPolicy:
        if isinstance(policy, str):
            policy = AgentPolicy(policy.lower())
        if self._policy != policy:
            self._policy = policy
            self._bump_policy_version()
        return self._policy

    def set_access_state(
        self,
        policy: AgentPolicy | str,
        full_access: bool,
        *,
        fail_closed: bool = True,
    ) -> Tuple[AgentPolicy, bool]:
        """Apply one of the three user-visible access states as one atomic decision."""
        try:
            normalized_policy = policy if isinstance(policy, AgentPolicy) else AgentPolicy(str(policy).lower())
            normalized_full_access = bool(full_access)
            valid = (
                (normalized_policy == AgentPolicy.REVIEW and not normalized_full_access)
                or (normalized_policy == AgentPolicy.AUTO_EDIT and not normalized_full_access)
                or (normalized_policy == AgentPolicy.AUTONOMOUS and normalized_full_access)
            )
            if not valid:
                raise ValueError(
                    "Access state must be review+false, auto_edit+false, or autonomous+true."
                )
        except (TypeError, ValueError):
            self._policy = AgentPolicy.REVIEW
            self.set_expanded_filesystem_scope(False)
            if fail_closed:
                raise
            return self._policy, self._full_access

        policy_changed = self._policy != normalized_policy
        self._policy = normalized_policy
        self.set_expanded_filesystem_scope(normalized_full_access)
        if policy_changed:
            self._bump_policy_version()
        return self._policy, self._full_access

    def update_access_state(
        self,
        *,
        policy: AgentPolicy | str | None = None,
        full_access: Optional[bool] = None,
    ) -> Tuple[AgentPolicy, bool]:
        """Resolve partial API updates into a legal user-visible access state."""
        if policy is None and full_access is None:
            raise ValueError("Provide policy and/or full_access.")

        if policy is not None:
            try:
                target_policy = policy if isinstance(policy, AgentPolicy) else AgentPolicy(str(policy).lower())
            except (TypeError, ValueError):
                self.set_access_state(AgentPolicy.REVIEW, False)
                raise
        else:
            target_policy = self._policy

        if policy is not None and full_access is None:
            target_full_access = target_policy == AgentPolicy.AUTONOMOUS
        elif policy is None and full_access is not None:
            target_full_access = bool(full_access)
            if target_full_access:
                target_policy = AgentPolicy.AUTONOMOUS
            elif target_policy == AgentPolicy.AUTONOMOUS:
                target_policy = AgentPolicy.REVIEW
        else:
            target_full_access = bool(full_access)

        return self.set_access_state(target_policy, target_full_access)

    def get_full_access(self) -> bool:
        return self._full_access

    def set_full_access(self, enabled: bool) -> bool:
        """Backward-compatible alias for expanded filesystem scope.

        Expanded scope authorizes local filesystem roots. It never disables
        canonical containment, approval, sandbox, journal, or network checks.
        """
        if enabled:
            self._policy = AgentPolicy.AUTONOMOUS
        elif self._policy == AgentPolicy.AUTONOMOUS:
            self._policy = AgentPolicy.REVIEW
        return self.set_expanded_filesystem_scope(enabled)

    def get_expanded_filesystem_scope(self) -> bool:
        return self._full_access

    def set_expanded_filesystem_scope(self, enabled: bool) -> bool:
        enable = bool(enabled)
        previous = self._full_access
        expanded_roots: List[str] = []
        if enable:
            if os.name == "nt":
                try:
                    import ctypes

                    drive_mask = int(ctypes.windll.kernel32.GetLogicalDrives())
                    get_drive_type = ctypes.windll.kernel32.GetDriveTypeW
                    for index in range(26):
                        if not (drive_mask & (1 << index)):
                            continue
                        root = f"{chr(65 + index)}:\\"
                        # Local fixed/removable disks only; never silently include network shares.
                        if int(get_drive_type(root)) in {2, 3} and os.path.isdir(root):
                            expanded_roots.append(resolve_canonical_path(root))
                except Exception:
                    expanded_roots = []
            if not expanded_roots:
                home = os.path.expanduser("~")
                if home and os.path.isdir(home):
                    expanded_roots.append(resolve_canonical_path(home))

        with self._lock:
            self._full_access = enable
            self._expanded_roots = expanded_roots
        # Legacy global remains off so downstream containment can never bypass roots.
        set_full_access_enabled(False)
        if self._full_access:
            home = os.path.expanduser("~")
            if home and os.path.isdir(home):
                canonical_home = resolve_canonical_path(home)
                session = current_session()
                with self._lock:
                    if session:
                        self._session_active[session] = canonical_home
                    else:
                        self._active_workspace = canonical_home
        else:
            session = current_session()
            with self._lock:
                allowed = list(self._authorized_workspaces)
                if session:
                    allowed.extend(self._session_authorized.get(session, []))
                active = self._session_active.get(session) if session else self._active_workspace
                if active and not any(is_path_contained(active, root) for root in allowed):
                    if session:
                        self._session_active.pop(session, None)
                    else:
                        self._active_workspace = allowed[0] if allowed else None
        if previous != enable:
            self._bump_scope_version()
        return self._full_access

    def get_network_enabled(self) -> bool:
        return self._network_enabled

    def set_network_enabled(self, enabled: bool) -> bool:
        self._network_enabled = bool(enabled)
        return self._network_enabled

    def add_explicit_deny(self, pattern_or_filename: str) -> None:
        if pattern_or_filename not in self._explicit_denies:
            self._explicit_denies.append(pattern_or_filename)

    def is_explicitly_denied(self, target_path: str) -> Tuple[bool, str]:
        """Checks if target_path matches any explicit deny rule. Deny strictly overrides allow."""
        normalized = os.path.normpath(str(target_path)).replace("/", os.sep).replace("\\", os.sep)
        parts = {part.lower() for part in normalized.split(os.sep) if part}
        norm_name = os.path.basename(normalized).lower()
        for deny in self._explicit_denies:
            denied = deny.lower()
            if denied in parts or denied in norm_name or denied == norm_name:
                return True, f"Target matches explicit security deny rule '{deny}'."
        return False, ""

    def register_approval_token(self, token: str) -> None:
        self._approved_tokens.add(token)

    def consume_approval_token(self, token: Optional[str]) -> bool:
        if not token:
            return False
        if token in self._approved_tokens:
            self._approved_tokens.remove(token)
            return True
        return False

    def register_capability_grant(self, grant: CapabilityGrant) -> CapabilityGrant:
        if grant.scope_path:
            canonical = resolve_canonical_path(grant.scope_path) if os.path.exists(grant.scope_path) else clean_windows_path(grant.scope_path)
            grant = grant.model_copy(update={"scope_path": canonical})
        self._capability_grants[grant.grant_id] = grant
        return grant

    def get_capability_grant(self, grant_id: str) -> Optional[CapabilityGrant]:
        return self._capability_grants.get(grant_id)

    def register_bound_approval(self, approval: BoundApproval) -> BoundApproval:
        if approval.token in self._bound_approvals:
            raise ValueError("Approval token already exists.")
        self._bound_approvals[approval.token] = approval
        return approval

    def authorize_tool_call(
        self,
        *,
        task_id: str,
        plan_version: str,
        tool_id: str,
        normalized_args: Mapping[str, Any],
        grant_ids: Sequence[str],
        approval_token: Optional[str],
    ) -> BoundApproval:
        if not approval_token:
            raise PermissionDeniedError(
                code="APPROVAL_REQUIRED",
                message="This tool call requires a bound approval.",
                requires_approval=True,
            )

        approval = self._bound_approvals.get(approval_token)
        now = datetime.now(timezone.utc)
        expected_grants = tuple(sorted(set(grant_ids)))
        if not approval or approval.consumed_at is not None:
            raise PermissionDeniedError(code="INVALID_APPROVAL", message="Approval is missing, unknown, or already consumed.")

        expiry = approval.expires_at
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        if expiry <= now:
            raise PermissionDeniedError(code="APPROVAL_EXPIRED", message="Approval has expired.")

        supplied_hash = hash_tool_arguments(normalized_args)
        if (
            approval.task_id != task_id
            or approval.plan_version != plan_version
            or approval.tool_id != tool_id
            or not secrets_compare(approval.arguments_hash, supplied_hash)
            or tuple(sorted(approval.grant_ids)) != expected_grants
        ):
            raise PermissionDeniedError(code="APPROVAL_BINDING_MISMATCH", message="Approval does not match this exact tool call.")

        grants: List[CapabilityGrant] = []
        for grant_id in expected_grants:
            grant = self._capability_grants.get(grant_id)
            if not grant or grant.task_id != task_id or not grant.usable(now):
                raise PermissionDeniedError(code="INVALID_CAPABILITY_GRANT", message=f"Capability grant '{grant_id}' is unavailable.")
            grants.append(grant)

        required = _required_capability(tool_id)
        usable_capabilities = {grant.capability for grant in grants}
        if required not in usable_capabilities and not (
            required == CapabilityType.READ and CapabilityType.WRITE in usable_capabilities
        ):
            raise PermissionDeniedError(
                code="CAPABILITY_TYPE_MISMATCH",
                message=f"Tool '{tool_id}' requires a '{required.value}' capability grant.",
            )

        path_values = [
            str(value)
            for key, value in normalized_args.items()
            if value and (key == "path" or key == "cwd" or key.endswith("_path"))
        ]
        path_roots = [
            grant.scope_path
            for grant in grants
            if grant.scope_path and (grant.capability == required or (required == CapabilityType.READ and grant.capability == CapabilityType.WRITE))
        ]
        if path_values and (
            not path_roots or any(not any(is_path_contained(path, root) for root in path_roots) for path in path_values)
        ):
            raise PermissionDeniedError(code="CAPABILITY_SCOPE_MISMATCH", message="Tool arguments exceed granted path scope.")

        consumed = approval.model_copy(update={"consumed_at": now})
        self._bound_approvals[approval_token] = consumed
        return consumed

    def clear(self) -> None:
        with self._lock:
            self._authorized_workspaces.clear()
            self._expanded_roots.clear()
            self._active_workspace = None
            self._session_authorized.clear()
            self._session_active.clear()
        self._policy = AgentPolicy.REVIEW
        self._full_access = False
        self._network_enabled = False
        set_full_access_enabled(False)
        self._approved_tokens.clear()
        self._capability_grants.clear()
        self._bound_approvals.clear()
        self._bump_policy_version()
        self._bump_scope_version()

    # ── Persistence (desktop app only) ──────────────────────────────────────
    def _settings_path(self) -> Optional[str]:
        data_dir = os.getenv("DATAPILOT_DATA_DIR", "").strip()
        if not data_dir:
            return None
        return os.path.join(data_dir, "agent_access.json")

    def save_settings(self) -> None:
        path = self._settings_path()
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            payload = {
                "schema_version": 2,
                "policy": self._policy.value,
                "full_access": self._full_access,
                "expanded_filesystem_scope": self._full_access,
                "network_enabled": self._network_enabled,
                "authorized_workspaces": list(self._authorized_workspaces),
                "active_workspace": self._active_workspace,
            }
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
        except Exception:
            # Persistence must never break permission enforcement.
            pass

    def load_settings(self) -> None:
        """Restore desktop access state; missing or invalid state always fails closed."""
        path = self._settings_path()
        if not path:
            return
        if not os.path.exists(path):
            self.set_policy(AgentPolicy.REVIEW)
            self.set_expanded_filesystem_scope(False)
            self.set_network_enabled(False)
            self.save_settings()
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise ValueError("Permission settings must be a JSON object.")
        except Exception:
            self.set_policy(AgentPolicy.REVIEW)
            self.set_expanded_filesystem_scope(False)
            self.set_network_enabled(False)
            try:
                corrupt_path = f"{path}.corrupt-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
                os.replace(path, corrupt_path)
                self.save_settings()
            except OSError:
                pass
            return
        policy_raw = str(data.get("policy") or "review").lower()
        for ws in data.get("authorized_workspaces") or []:
            try:
                self.authorize_workspace(str(ws))
            except Exception:
                continue
        active = data.get("active_workspace")
        expanded = bool(data.get("expanded_filesystem_scope", data.get("full_access", False)))
        self.set_access_state(policy_raw, expanded, fail_closed=False)
        self.set_network_enabled(bool(data.get("network_enabled", False)))
        if active:
            try:
                self.set_active_workspace(str(active))
            except Exception:
                pass


# Singleton workspace registry
workspace_registry = WorkspaceRegistry()


def secrets_compare(left: str, right: str) -> bool:
    return hmac.compare_digest(left, right)


def authorize_tool_call(
    task_id: str,
    plan_version: str,
    tool_id: str,
    normalized_args: Mapping[str, Any],
    grant_ids: Sequence[str],
    *,
    approval_token: Optional[str] = None,
) -> BoundApproval:
    """Authorize and consume one exact persisted tool-call approval."""
    return workspace_registry.authorize_tool_call(
        task_id=task_id,
        plan_version=plan_version,
        tool_id=tool_id,
        normalized_args=normalized_args,
        grant_ids=grant_ids,
        approval_token=approval_token,
    )


def enforce_operation_permission(
    action: AgentAction | str,
    target_path: Optional[str] = None,
    command: Optional[str] = None,
    approval_token: Optional[str] = None,
    explicit_confirmed: bool = False,
) -> AuthorizationDecision:
    """Authoritative execution-time permission check.
    
    Evaluates:
    1. Action and target path containment against authorized workspaces.
    2. Explicit deny rules (deny overrides allow).
    3. Active policy requirements (Review vs Auto-edit vs Autonomous).
    4. Required approval status: if approval is required and token is absent, raises PermissionDeniedError.
    """
    if isinstance(action, str):
        action = AgentAction(action.lower())

    policy = workspace_registry.get_policy()
    authorized = workspace_registry.get_authorized_workspaces()

    # Special handling for command execution
    if action == AgentAction.EXECUTE_COMMAND:
        # Commands must have an authorized workspace as their working directory
        if not authorized:
            raise PermissionDeniedError(
                code="NO_AUTHORIZED_WORKSPACE",
                message="Cannot execute command without an authorized workspace directory.",
                action=action.value,
            )

        resolved_cwd = workspace_registry.get_active_workspace()
        if target_path:
            try:
                resolved_cwd = revalidate_path_containment(target_path, authorized)
            except SecurityContainmentError as sc_err:
                raise PermissionDeniedError(
                    code=sc_err.code,
                    message=sc_err.message,
                    action=action.value,
                    path=target_path,
                ) from sc_err

        # Explicit deny rules apply to command arguments too (deny overrides allow):
        # a shell command must not read or rewrite protected files such as .env.
        denied_reference, deny_reason = _command_references_denied_path(command)
        if denied_reference:
            raise PermissionDeniedError(
                code="EXPLICITLY_DENIED",
                message=f"Command references a protected path: {deny_reason}",
                action=action.value,
                path=command,
            )

        # AUTONOMOUS runs ordinary commands itself; stricter policies and
        # system-level commands always keep the one-use approval gate.
        needs_approval = policy in (AgentPolicy.REVIEW, AgentPolicy.AUTO_EDIT) or _is_system_level_command(command)
        if needs_approval and not workspace_registry.consume_approval_token(approval_token):
            raise PermissionDeniedError(
                code="APPROVAL_REQUIRED",
                message=f"Command execution '{command}' requires user approval under '{policy.value}' policy.",
                action=action.value,
                requires_approval=True,
                approval_details={"command": command, "policy": policy.value},
            )

        return AuthorizationDecision(
            allowed=True,
            requires_approval=False,
            action=action,
            resolved_path=resolved_cwd,
            policy=policy,
            reason="Command execution authorized.",
        )

    # File and directory operations require target_path
    if not target_path:
        raise PermissionDeniedError(
            code="MISSING_TARGET_PATH",
            message=f"Action '{action.value}' requires a valid target path.",
            action=action.value,
        )

    # 1. Path containment check (fail closed)
    try:
        resolved = revalidate_path_containment(target_path, authorized)
    except SecurityContainmentError as sc_err:
        raise PermissionDeniedError(
            code=sc_err.code,
            message=sc_err.message,
            action=action.value,
            path=target_path,
        ) from sc_err

    # 2. Explicit deny rule check (deny overrides allow)
    denied, reason = workspace_registry.is_explicitly_denied(resolved)
    if denied:
        raise PermissionDeniedError(
            code="EXPLICITLY_DENIED",
            message=f"Access to '{resolved}' is denied: {reason}",
            action=action.value,
            path=resolved,
        )

    # 3. Action-specific approval rules based on policy
    requires_approval = False
    approval_prompt = None

    if action == AgentAction.DELETE:
        # File/dir deletion ALWAYS requires explicit confirmation
        if not explicit_confirmed and not workspace_registry.consume_approval_token(approval_token):
            raise PermissionDeniedError(
                code="APPROVAL_REQUIRED",
                message=f"Deleting '{resolved}' requires explicit confirmation.",
                action=action.value,
                path=resolved,
                requires_approval=True,
                approval_details={"operation": "delete", "target": resolved},
            )

    elif action in (AgentAction.READ, AgentAction.LIST_DIR):
        if policy == AgentPolicy.REVIEW:
            requires_approval = True
            approval_prompt = f"Inspect '{resolved}'"

    elif action in (AgentAction.WRITE, AgentAction.CREATE, AgentAction.PATCH):
        if policy == AgentPolicy.REVIEW:
            requires_approval = True
            approval_prompt = f"Write/modify file '{resolved}'"
        elif policy in (AgentPolicy.AUTO_EDIT, AgentPolicy.AUTONOMOUS):
            requires_approval = False

    elif action == AgentAction.MOVE:
        if policy == AgentPolicy.REVIEW:
            requires_approval = True
            approval_prompt = f"Move file '{resolved}'"

    # Enforce approval if required
    if requires_approval:
        if not workspace_registry.consume_approval_token(approval_token):
            raise PermissionDeniedError(
                code="APPROVAL_REQUIRED",
                message=f"Operation '{action.value}' on '{resolved}' requires user approval under policy '{policy.value}'.",
                action=action.value,
                path=resolved,
                requires_approval=True,
                approval_details={"action": action.value, "path": resolved, "prompt": approval_prompt},
            )

    return AuthorizationDecision(
        allowed=True,
        requires_approval=False,
        action=action,
        resolved_path=resolved,
        policy=policy,
        reason=f"Action '{action.value}' authorized under policy '{policy.value}'.",
    )
