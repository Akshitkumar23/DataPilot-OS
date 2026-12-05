"""Immutable tool-execution context and one canonical approval classifier.

External callers can create only explicitly enumerated request sources.  The
trusted provenance marker is an in-process object identity and cannot be
deserialized from HTTP, IPC, persisted JSON, or model-generated arguments.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Optional


class ExternalToolSource(str, Enum):
    COPILOT = "copilot"
    DIRECT_API = "direct_api"
    FILE_PREVIEW = "file_preview"
    LEGACY_PLAN = "legacy_plan"


class ApprovalOutcome(str, Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


@dataclass(frozen=True)
class ApprovalDecision:
    outcome: ApprovalOutcome
    reason: str
    side_effect_level: str

    @property
    def requires_approval(self) -> bool:
        return self.outcome is ApprovalOutcome.REQUIRE_APPROVAL


_TRUSTED_PROVENANCE = object()
_PENDING_APPROVALS: Dict[str, "PendingToolApproval"] = {}
_PENDING_APPROVALS_LOCK = threading.Lock()
_PENDING_APPROVAL_TTL_SECONDS = 600
_PENDING_APPROVAL_MAX = 512


@dataclass(frozen=True)
class ToolExecutionContext:
    policy: str
    expanded_scope: bool
    policy_version: int
    scope_version: int
    task_id: str
    source: str
    request_id: str = ""
    session_id: str = ""
    approval_token: Optional[str] = None
    _provenance: object = field(default=None, repr=False, compare=False)

    @property
    def is_internal_trusted(self) -> bool:
        return self.source == "internal_trusted" and self._provenance is _TRUSTED_PROVENANCE


@dataclass(frozen=True)
class PendingToolApproval:
    token: str
    tool_name: str
    arguments_hash: str
    task_id: str
    session_id: str
    policy: str
    expanded_scope: bool
    policy_version: int
    scope_version: int
    expires_at: float


@dataclass(frozen=True)
class PendingApprovalValidation:
    ok: bool
    code: str
    message: str
    approval: Optional[PendingToolApproval] = None


def _normalized_approval_arguments(arguments: Mapping[str, Any]) -> Dict[str, Any]:
    from backend.agent.permissions import workspace_registry

    raw = dict(arguments or {})
    raw_base = str(raw.get("workspace_path") or workspace_registry.get_active_workspace() or "").strip()
    base = os.path.normcase(os.path.abspath(os.path.expandvars(os.path.expanduser(raw_base)))) if raw_base else ""

    def _normalize(value: Any, key: str = "") -> Any:
        if isinstance(value, Mapping):
            return {str(k): _normalize(v, str(k)) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
        if isinstance(value, (list, tuple)):
            return [_normalize(item, key) for item in value]
        if isinstance(value, str) and (key == "path" or key == "cwd" or key.endswith("_path")):
            expanded = os.path.expandvars(os.path.expanduser(value.strip()))
            if expanded and not os.path.isabs(expanded) and base and key != "workspace_path":
                expanded = os.path.join(base, expanded)
            return os.path.normcase(os.path.abspath(os.path.normpath(expanded))) if expanded else ""
        return value

    return _normalize(raw)


def _approval_arguments_hash(arguments: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        _normalized_approval_arguments(arguments),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def issue_pending_tool_approval(
    tool_name: str,
    arguments: Mapping[str, Any],
    task_id: str,
    *,
    session_id: str = "",
) -> PendingToolApproval:
    """Issue an opaque, exact, server-stored approval for one later dispatch."""
    from backend.agent.permissions import workspace_registry

    now = time.time()
    approval = PendingToolApproval(
        token=f"pta_{secrets.token_urlsafe(24)}",
        tool_name=str(tool_name or "").strip(),
        arguments_hash=_approval_arguments_hash(arguments),
        task_id=str(task_id or "").strip(),
        session_id=str(session_id or ""),
        policy=workspace_registry.get_policy().value,
        expanded_scope=workspace_registry.get_expanded_filesystem_scope(),
        policy_version=workspace_registry.get_policy_version(),
        scope_version=workspace_registry.get_scope_version(),
        expires_at=now + _PENDING_APPROVAL_TTL_SECONDS,
    )
    with _PENDING_APPROVALS_LOCK:
        expired = [token for token, item in _PENDING_APPROVALS.items() if item.expires_at <= now]
        for token in expired:
            _PENDING_APPROVALS.pop(token, None)
        while len(_PENDING_APPROVALS) >= _PENDING_APPROVAL_MAX:
            _PENDING_APPROVALS.pop(next(iter(_PENDING_APPROVALS)))
        _PENDING_APPROVALS[approval.token] = approval
    return approval


def consume_pending_tool_approval(
    token: Optional[str],
    tool_name: str,
    arguments: Mapping[str, Any],
    task_id: str,
    *,
    session_id: str = "",
) -> PendingApprovalValidation:
    """Atomically validate and consume one exact pending approval."""
    from backend.agent.permissions import workspace_registry

    clean_token = str(token or "")
    with _PENDING_APPROVALS_LOCK:
        approval = _PENDING_APPROVALS.get(clean_token)
        if approval is None:
            return PendingApprovalValidation(False, "INVALID_APPROVAL", "Approval is missing, unknown, or already used.")
        if approval.expires_at <= time.time():
            _PENDING_APPROVALS.pop(clean_token, None)
            return PendingApprovalValidation(False, "APPROVAL_EXPIRED", "Approval has expired.")
        if (
            approval.tool_name != str(tool_name or "").strip()
            or approval.arguments_hash != _approval_arguments_hash(arguments)
            or approval.task_id != str(task_id or "").strip()
            or approval.session_id != str(session_id or "")
        ):
            return PendingApprovalValidation(False, "APPROVAL_BINDING_MISMATCH", "Approval does not match this exact tool call.")
        if (
            approval.policy != workspace_registry.get_policy().value
            or approval.expanded_scope != workspace_registry.get_expanded_filesystem_scope()
            or approval.policy_version != workspace_registry.get_policy_version()
            or approval.scope_version != workspace_registry.get_scope_version()
        ):
            _PENDING_APPROVALS.pop(clean_token, None)
            return PendingApprovalValidation(False, "STALE_APPROVAL", "Access policy or scope changed; request a fresh approval.")
        _PENDING_APPROVALS.pop(clean_token, None)
    return PendingApprovalValidation(True, "APPROVED", "Approval accepted.", approval)


def make_execution_context(
    source: ExternalToolSource | str,
    task_id: str,
    *,
    request_id: str = "",
    session_id: str = "",
    approval_token: Optional[str] = None,
) -> ToolExecutionContext:
    """Build an external request context from current server-side policy state."""
    source_enum = source if isinstance(source, ExternalToolSource) else ExternalToolSource(str(source))
    from backend.agent.permissions import workspace_registry

    return ToolExecutionContext(
        policy=workspace_registry.get_policy().value,
        expanded_scope=workspace_registry.get_expanded_filesystem_scope(),
        policy_version=workspace_registry.get_policy_version(),
        scope_version=workspace_registry.get_scope_version(),
        task_id=str(task_id or "").strip() or "tool_request",
        source=source_enum.value,
        request_id=str(request_id or ""),
        session_id=str(session_id or ""),
        approval_token=str(approval_token) if approval_token else None,
    )


def _trusted_internal_context(task_id: str) -> ToolExecutionContext:
    """Server-only constructor; intentionally private and non-deserializable."""
    from backend.agent.permissions import workspace_registry

    return ToolExecutionContext(
        policy=workspace_registry.get_policy().value,
        expanded_scope=workspace_registry.get_expanded_filesystem_scope(),
        policy_version=workspace_registry.get_policy_version(),
        scope_version=workspace_registry.get_scope_version(),
        task_id=str(task_id or "").strip() or "internal_tool",
        source="internal_trusted",
        _provenance=_TRUSTED_PROVENANCE,
    )


_COMMAND_TOOLS = frozenset({"execute_command", "run_verification", "restart_backend"})
_AUTONOMOUS_SAFE_COMMAND_TOOLS = frozenset({"execute_command", "run_verification"})
_EXTERNAL_TOOLS = frozenset({"web_search", "fetch_web_page", "mcp_tool"})
_DESTRUCTIVE_TOOLS = frozenset({"delete_file", "purge_quarantine", "interact_desktop_pointer"})
_POLICY_FREE_TOOLS = frozenset({"manage_steps", "discover_tools", "ask_user_clarification", "list_skills", "load_skill"})


def _coerce_command_str(raw_command: Any, extra_args: Any = None) -> str:
    if isinstance(raw_command, (list, tuple)):
        cmd_text = " ".join(str(item) for item in raw_command if item is not None).strip()
    else:
        cmd_text = str(raw_command or "").strip()
    if isinstance(extra_args, (list, tuple)) and extra_args:
        joined = " ".join(str(item) for item in extra_args if item is not None).strip()
        if joined:
            cmd_text = f"{cmd_text} {joined}".strip() if cmd_text else joined
    return cmd_text


def _extract_command_inputs(tool_name: str, args: Mapping[str, Any]) -> tuple[list[str], bool]:
    commands: list[str] = []
    check_reduced_isolation = False
    if tool_name == "execute_command":
        cmd = _coerce_command_str(args.get("command"), args.get("args"))
        if cmd:
            commands.append(cmd)
    elif tool_name == "run_verification":
        direct_cmd = _coerce_command_str(args.get("command"), args.get("args"))
        if direct_cmd:
            commands.append(direct_cmd)
        checks = args.get("checks")
        if isinstance(checks, (list, tuple)):
            for chk in checks:
                if isinstance(chk, Mapping):
                    if bool(chk.get("allow_reduced_isolation", False)):
                        check_reduced_isolation = True
                    chk_cmd = _coerce_command_str(chk.get("command"), chk.get("args"))
                    if chk_cmd:
                        commands.append(chk_cmd)
    return commands, check_reduced_isolation


def classify_tool_approval(
    policy: Any,
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    side_effect_level: str,
    *,
    destructive: bool = False,
    expanded_scope: bool = False,
) -> ApprovalDecision:
    """Return the user-visible access decision without executing any action."""
    del expanded_scope  # Scope changes containment, never approval strength.
    policy_value = str(getattr(policy, "value", policy) or "review").strip().lower()
    name = str(tool_name or "").strip()
    args = dict(arguments or {})
    effect = "mutating" if str(side_effect_level).lower() == "mutating" else "read_only"

    if policy_value not in {"review", "auto_edit", "autonomous"}:
        return ApprovalDecision(ApprovalOutcome.DENY, "Unknown access policy.", effect)

    is_destructive = destructive or name in _DESTRUCTIVE_TOOLS
    overwrite = bool(args.get("overwrite", False))
    commands, check_reduced_isolation = _extract_command_inputs(name, args)
    reduced_isolation = bool(args.get("allow_reduced_isolation", False)) or check_reduced_isolation

    if effect == "read_only" and name in _POLICY_FREE_TOOLS:
        return ApprovalDecision(ApprovalOutcome.ALLOW, "Non-executing workflow coordination is allowed.", effect)

    if is_destructive:
        return ApprovalDecision(ApprovalOutcome.REQUIRE_APPROVAL, "Destructive actions always require approval.", effect)
    if policy_value == "review":
        return ApprovalDecision(ApprovalOutcome.REQUIRE_APPROVAL, "Ask for approval applies to this exact tool call.", effect)
    if overwrite:
        return ApprovalDecision(ApprovalOutcome.REQUIRE_APPROVAL, "Replacing existing data requires approval.", effect)
    if reduced_isolation:
        return ApprovalDecision(ApprovalOutcome.REQUIRE_APPROVAL, "Reduced isolation requires explicit approval.", effect)
    if name in _COMMAND_TOOLS:
        if policy_value == "autonomous" and name in _AUTONOMOUS_SAFE_COMMAND_TOOLS:
            from backend.agent.permissions import _is_system_level_command

            if any(_is_system_level_command(cmd) for cmd in commands):
                return ApprovalDecision(ApprovalOutcome.REQUIRE_APPROVAL, "System-level command requires approval.", effect)
            return ApprovalDecision(ApprovalOutcome.ALLOW, "Non-system-level command allowed under autonomous policy.", effect)
        return ApprovalDecision(ApprovalOutcome.REQUIRE_APPROVAL, "Command execution requires approval.", effect)
    if name in _EXTERNAL_TOOLS:
        return ApprovalDecision(ApprovalOutcome.REQUIRE_APPROVAL, "Command or external action requires approval.", effect)
    return ApprovalDecision(ApprovalOutcome.ALLOW, "Allowed by the selected access policy.", effect)

