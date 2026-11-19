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
)


class AgentPolicy(str, Enum):
    REVIEW = "review"
    AUTO_EDIT = "auto_edit"
    AUTONOMOUS = "autonomous"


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
    if tool in {"execute_command", "run_verification"}:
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
        self._active_workspace: Optional[str] = None
        self._policy: AgentPolicy = AgentPolicy.REVIEW
        self._explicit_denies: List[str] = [
            ".env",
            ".env_token",
            "id_rsa",
            "id_ed25519",
        ]
        self._approved_tokens: Set[str] = set()
        self._capability_grants: Dict[str, CapabilityGrant] = {}
        self._bound_approvals: Dict[str, BoundApproval] = {}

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

        # Check against authorizing root drive directly
        drive, tail = os.path.splitdrive(canonical)
        if drive and (tail in ("\\", "/", "") or tail.strip("\\/") == ""):
            raise SecurityContainmentError(
                "ROOT_DRIVE_DISALLOWED",
                f"Authorizing an entire root drive ({drive}\\) is disallowed. Select a specific project directory.",
            )

        if canonical not in self._authorized_workspaces:
            self._authorized_workspaces.append(canonical)

        if not self._active_workspace:
            self._active_workspace = canonical

        return canonical

    def revoke_workspace(self, workspace_path: str) -> bool:
        """Revokes authorization for a directory."""
        canonical = clean_windows_path(workspace_path)
        for w in list(self._authorized_workspaces):
            if os.path.normcase(w) == os.path.normcase(canonical):
                self._authorized_workspaces.remove(w)
                if self._active_workspace and os.path.normcase(self._active_workspace) == os.path.normcase(w):
                    self._active_workspace = self._authorized_workspaces[0] if self._authorized_workspaces else None
                return True
        return False

    def get_authorized_workspaces(self) -> List[str]:
        return list(self._authorized_workspaces)

    def get_active_workspace(self) -> Optional[str]:
        return self._active_workspace

    def set_active_workspace(self, workspace_path: str) -> str:
        clean = clean_windows_path(workspace_path)
        canonical = resolve_canonical_path(clean)
        if canonical not in self._authorized_workspaces:
            self.authorize_workspace(canonical)
        self._active_workspace = canonical
        return canonical

    def get_policy(self) -> AgentPolicy:
        return self._policy

    def set_policy(self, policy: AgentPolicy | str) -> AgentPolicy:
        if isinstance(policy, str):
            policy = AgentPolicy(policy.lower())
        self._policy = policy
        return self._policy

    def add_explicit_deny(self, pattern_or_filename: str) -> None:
        if pattern_or_filename not in self._explicit_denies:
            self._explicit_denies.append(pattern_or_filename)

    def is_explicitly_denied(self, target_path: str) -> Tuple[bool, str]:
        """Checks if target_path matches any explicit deny rule. Deny strictly overrides allow."""
        norm_name = os.path.basename(target_path).lower()
        for deny in self._explicit_denies:
            if deny.lower() in norm_name or deny.lower() == norm_name:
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
        if path_values and (not path_roots or any(not any(is_path_contained(path, root) for root in path_roots) for path in path_values)):
            raise PermissionDeniedError(code="CAPABILITY_SCOPE_MISMATCH", message="Tool arguments exceed granted path scope.")

        consumed = approval.model_copy(update={"consumed_at": now})
        self._bound_approvals[approval_token] = consumed
        return consumed

    def clear(self) -> None:
        self._authorized_workspaces.clear()
        self._active_workspace = None
        self._policy = AgentPolicy.REVIEW
        self._approved_tokens.clear()
        self._capability_grants.clear()
        self._bound_approvals.clear()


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

        # A contained cwd is not an OS sandbox: every subprocess needs approval.
        if not workspace_registry.consume_approval_token(approval_token):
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
