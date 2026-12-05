"""
DataPilot OS — Agent API Router.
REST endpoints for workspace management, permission policy, natural language task planning,
step approvals/rejections, task cancellation, direct tool invocation, and audit inspection.
Returns standard ErrorEnvelope contracts on failures.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.agent.audit import agent_audit
from backend.agent.permissions import (
    AgentAction,
    AgentPolicy,
    PermissionDeniedError,
    workspace_registry,
)
from backend.agent.planner import PlannerError, WorkspaceTaskPlan, generate_task_plan
from backend.agent.orchestrator import task_orchestrator
from backend.agent.security import SecurityContainmentError
from backend.agent import tools
from backend.agent.execution_context import (
    ExternalToolSource,
    consume_pending_tool_approval,
    issue_pending_tool_approval,
    make_execution_context,
)
from backend.agent.registry import agent_tool_registry
from backend.core.error_contract import create_error_envelope
from backend.persistence.investigation_store import InvestigationStore, InvestigationStoreError, VersionConflict

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/agent", tags=["agent"])

_investigation_store: Optional[InvestigationStore] = None


def _get_investigation_store() -> InvestigationStore:
    global _investigation_store
    if _investigation_store is None:
        data_dir = os.getenv("DATAPILOT_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
        _investigation_store = InvestigationStore(os.path.join(data_dir, "investigations.sqlite3"))
    return _investigation_store


# ─────────────────────────────────────────────────────────────────────────────
# Request / Response Schemas
# ─────────────────────────────────────────────────────────────────────────────

class AuthorizeWorkspaceRequest(BaseModel):
    path: str = Field(..., description="Absolute local directory path to authorize")


class RevokeWorkspaceRequest(BaseModel):
    path: str = Field(..., description="Directory path to revoke from authorized workspaces")


class PolicyRequest(BaseModel):
    policy: Optional[str] = Field(None, description="Policy mode: review | auto_edit | autonomous")
    full_access: Optional[bool] = Field(None, description="Whole-laptop access toggle")


class PlanTaskRequest(BaseModel):
    prompt: str = Field(..., description="Natural language task or command objective")
    workspace_path: Optional[str] = Field(None, description="Target workspace path")
    context_files: Optional[List[str]] = Field(default_factory=list, description="Known context files")
    model: Optional[str] = Field(None, description="Optional explicit Ollama model to use for planning")
    adaptive: bool = Field(False, description="Whether plan is executed in an adaptive model-driven loop")


class ExecuteTaskRequest(BaseModel):
    task_id: str = Field(..., description="Unique ID of task to execute")
    adaptive: Optional[bool] = Field(None, description="Whether to execute as an adaptive model-driven agent loop")


class StepApprovalRequest(BaseModel):
    step_id: str = Field(..., description="Step ID to approve")


class StepRejectRequest(BaseModel):
    step_id: str = Field(..., description="Step ID to reject")
    reason: Optional[str] = Field(None, description="Optional explanation for rejection")


class ToolInvokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool_name: str = Field(..., description="Name of the tool to invoke")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="Tool arguments")
    approval_token: Optional[str] = Field(default=None, description="One-use approval token bound by the backend")
    request_id: Optional[str] = Field(default=None, description="Optional request correlation ID")


# ─────────────────────────────────────────────────────────────────────────────
# Workspace & Policy Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/workspaces")
def get_workspaces():
    """Returns currently authorized workspace roots and the active workspace."""
    return {
        "authorized_workspaces": workspace_registry.get_authorized_workspaces(),
        "active_workspace": workspace_registry.get_active_workspace(),
        "policy": workspace_registry.get_policy().value,
        "full_access": workspace_registry.get_full_access(),
    }


@router.post("/workspaces/authorize")
def authorize_workspace(req: AuthorizeWorkspaceRequest):
    """Authorizes a local directory for filesystem agent inspection and operations."""
    try:
        canonical = workspace_registry.authorize_workspace(req.path)
        workspace_registry.save_settings()
        return {
            "success": True,
            "authorized_path": canonical,
            "workspaces": workspace_registry.get_authorized_workspaces(),
            "active_workspace": workspace_registry.get_active_workspace(),
        }
    except SecurityContainmentError as sce:
        envelope = create_error_envelope(
            code=sce.code,
            message=sce.message,
            required_action="Select a valid existing folder to authorize.",
            stage="authorization",
        )
        return JSONResponse(status_code=400, content=envelope.to_dict())
    except Exception as exc:
        envelope = create_error_envelope(code="AUTHORIZE_ERROR", message=str(exc), stage="authorization")
        return JSONResponse(status_code=500, content=envelope.to_dict())


@router.post("/workspaces/revoke")
def revoke_workspace(req: RevokeWorkspaceRequest):
    """Revokes authorization for a directory."""
    revoked = workspace_registry.revoke_workspace(req.path)
    workspace_registry.save_settings()
    return {
        "success": revoked,
        "revoked_path": req.path,
        "workspaces": workspace_registry.get_authorized_workspaces(),
        "active_workspace": workspace_registry.get_active_workspace(),
    }


@router.get("/policy")
def get_policy():
    """Gets the active agent permission policy and whole-laptop access state."""
    return {
        "policy": workspace_registry.get_policy().value,
        "full_access": workspace_registry.get_full_access(),
        "active_workspace": workspace_registry.get_active_workspace(),
        "authorized_workspaces": workspace_registry.get_authorized_workspaces(),
    }


@router.post("/policy")
def set_policy(req: PolicyRequest):
    """Updates the permission policy and/or whole-laptop access toggle."""
    if req.policy is None and req.full_access is None:
        envelope = create_error_envelope(
            code="INVALID_POLICY",
            message="Provide 'policy' and/or 'full_access'.",
            required_action="Specify one of 'review', 'auto_edit', or 'autonomous', and/or 'full_access'.",
            stage="policy",
        )
        return JSONResponse(status_code=400, content=envelope.to_dict())
    try:
        workspace_registry.update_access_state(
            policy=req.policy,
            full_access=req.full_access,
        )
        workspace_registry.save_settings()
        return {
            "success": True,
            "policy": workspace_registry.get_policy().value,
            "full_access": workspace_registry.get_full_access(),
            "active_workspace": workspace_registry.get_active_workspace(),
        }
    except Exception as exc:
        workspace_registry.save_settings()
        envelope = create_error_envelope(
            code="INVALID_POLICY",
            message=f"Invalid policy update: {exc}. Valid policies: review, auto_edit, autonomous.",
            required_action="Specify one of 'review', 'auto_edit', or 'autonomous'.",
            stage="policy",
        )
        return JSONResponse(status_code=400, content=envelope.to_dict())


# ─────────────────────────────────────────────────────────────────────────────
# Task Planning & Orchestration
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/plan")
def plan_task(req: PlanTaskRequest):
    """Generates a structured, validated task plan from natural language.
    Model output is treated strictly as an untrusted candidate proposal.
    """
    try:
        plan = generate_task_plan(
            user_prompt=req.prompt,
            workspace_path=req.workspace_path,
            context_files=req.context_files,
            model=req.model,
        )
        plan.summary["is_adaptive"] = req.adaptive
        task_orchestrator.register_plan(plan)
        return plan.model_dump()
    except PlannerError as pe:
        envelope = create_error_envelope(
            code=pe.code,
            message=pe.message,
            required_action=pe.required_action,
            stage="planning",
            recoverable=True,
        )
        status_code = 503 if pe.code == "OLLAMA_SERVICE_UNAVAILABLE" else 422
        return JSONResponse(status_code=status_code, content=envelope.to_dict())
    except Exception as exc:
        envelope = create_error_envelope(
            code="PLAN_GENERATION_FAILED",
            message=str(exc),
            required_action="Check agent inputs and try again.",
            stage="planning",
        )
        return JSONResponse(status_code=500, content=envelope.to_dict())


@router.post("/execute")
def execute_task(req: ExecuteTaskRequest):
    """Executes or resumes a registered task plan."""
    try:
        existing = task_orchestrator.get_task(req.task_id)
        run_adaptive = req.adaptive if req.adaptive is not None else bool(existing and existing.summary.get("is_adaptive"))
        if run_adaptive:
            plan = task_orchestrator.execute_agent_loop(req.task_id)
        else:
            plan = task_orchestrator.execute_task(req.task_id)
        return plan.model_dump()
    except ValueError as ve:
        envelope = create_error_envelope(code="TASK_NOT_FOUND", message=str(ve), stage="execution")
        return JSONResponse(status_code=404, content=envelope.to_dict())
    except PermissionDeniedError as pde:
        envelope = create_error_envelope(
            code=pde.code,
            message=pde.message,
            required_action="Review and approve the pending step to proceed.",
            stage="permission",
            recoverable=pde.requires_approval,
            diagnostics=pde.approval_details,
        )
        return JSONResponse(status_code=403, content=envelope.to_dict())
    except Exception as exc:
        envelope = create_error_envelope(code="EXECUTION_ERROR", message=str(exc), stage="execution")
        return JSONResponse(status_code=500, content=envelope.to_dict())


@router.get("/tasks/{task_id}")
def get_task_status(task_id: str):
    """Returns task status, steps, diffs, outputs, and summary."""
    plan = task_orchestrator.get_task(task_id)
    if not plan:
        envelope = create_error_envelope(code="TASK_NOT_FOUND", message=f"Task '{task_id}' not found.", stage="lookup")
        return JSONResponse(status_code=404, content=envelope.to_dict())
    return plan.model_dump()


@router.get("/durable/tasks/{task_id}")
def get_durable_task_status(task_id: str):
    """Returns restart-safe task state, latest checkpoint, and artifacts."""
    try:
        task = _get_investigation_store().resume_task(task_id)
    except InvestigationStoreError as exc:
        return JSONResponse(status_code=503, content=create_error_envelope(
            code="TASK_STORE_UNAVAILABLE", message=str(exc), stage="lookup"
        ).to_dict())
    if task is None:
        return JSONResponse(status_code=404, content=create_error_envelope(
            code="TASK_NOT_FOUND", message=f"Task '{task_id}' not found.", stage="lookup"
        ).to_dict())
    return task


@router.get("/durable/tasks/{task_id}/events")
def get_durable_task_events(task_id: str, cursor: int = Query(0, ge=0)):
    """Returns ordered task events after a client cursor for resumable polling."""
    try:
        store = _get_investigation_store()
        if store.resume_task(task_id) is None:
            return JSONResponse(status_code=404, content=create_error_envelope(
                code="TASK_NOT_FOUND", message=f"Task '{task_id}' not found.", stage="lookup"
            ).to_dict())
        events = store.list_events_after(task_id, cursor)
        return {"task_id": task_id, "events": events, "next_cursor": events[-1]["cursor"] if events else cursor}
    except InvestigationStoreError as exc:
        return JSONResponse(status_code=503, content=create_error_envelope(
            code="TASK_STORE_UNAVAILABLE", message=str(exc), stage="lookup"
        ).to_dict())


@router.post("/durable/tasks/{task_id}/cancel")
def cancel_durable_task(task_id: str):
    """Persists a cancellation request so it survives process restart."""
    try:
        store = _get_investigation_store()
        task = store.resume_task(task_id)
        if task is None:
            return JSONResponse(status_code=404, content=create_error_envelope(
                code="TASK_NOT_FOUND", message=f"Task '{task_id}' not found.", stage="cancellation"
            ).to_dict())
        if str(task["status"]).lower() in {"succeeded", "failed", "cancelled"}:
            return JSONResponse(status_code=409, content=create_error_envelope(
                code="TASK_ALREADY_TERMINAL",
                message=f"Task '{task_id}' is already {task['status']} and cannot be cancelled.",
                stage="cancellation",
            ).to_dict())
        cursor = store.append_event(
            task_id,
            "cancellation_requested",
            {"requested": True},
            idempotency_key=f"cancel:{task_id}",
            expected_version=task["version"],
            task_status="cancellation_requested",
        )
        tools.cancel_running_command(task_id)
        return {"task_id": task_id, "status": "cancellation_requested", "cursor": cursor}
    except VersionConflict as exc:
        return JSONResponse(status_code=409, content=create_error_envelope(
            code="TASK_STATE_CONFLICT", message=str(exc), stage="cancellation"
        ).to_dict())
    except InvestigationStoreError as exc:
        return JSONResponse(status_code=503, content=create_error_envelope(
            code="TASK_STORE_UNAVAILABLE", message=str(exc), stage="cancellation"
        ).to_dict())


@router.post("/tasks/{task_id}/approve")
def approve_step(task_id: str, req: StepApprovalRequest):
    """Approves a sensitive step and resumes execution."""
    try:
        plan = task_orchestrator.approve_step(task_id=task_id, step_id=req.step_id)
        return plan.model_dump()
    except ValueError as ve:
        envelope = create_error_envelope(code="STEP_NOT_FOUND", message=str(ve), stage="approval")
        return JSONResponse(status_code=404, content=envelope.to_dict())
    except Exception as exc:
        envelope = create_error_envelope(code="APPROVAL_ERROR", message=str(exc), stage="approval")
        return JSONResponse(status_code=500, content=envelope.to_dict())


@router.post("/tasks/{task_id}/reject")
def reject_step(task_id: str, req: StepRejectRequest):
    """Rejects a step and halts the task."""
    try:
        plan = task_orchestrator.reject_step(task_id=task_id, step_id=req.step_id, reason=req.reason or "")
        return plan.model_dump()
    except ValueError as ve:
        envelope = create_error_envelope(code="STEP_NOT_FOUND", message=str(ve), stage="rejection")
        return JSONResponse(status_code=404, content=envelope.to_dict())
    except Exception as exc:
        envelope = create_error_envelope(code="REJECTION_ERROR", message=str(exc), stage="rejection")
        return JSONResponse(status_code=500, content=envelope.to_dict())


@router.post("/tasks/{task_id}/cancel")
def cancel_task(task_id: str):
    """Cancels a running task and terminates any active subprocess."""
    try:
        plan = task_orchestrator.cancel_task(task_id)
        return plan.model_dump()
    except ValueError as ve:
        envelope = create_error_envelope(code="TASK_NOT_FOUND", message=str(ve), stage="cancellation")
        return JSONResponse(status_code=404, content=envelope.to_dict())


@router.post("/tasks/{task_id}/rollback")
def rollback_task(task_id: str):
    """Roll back verified durable effects for this task."""
    success = task_orchestrator.rollback_task(task_id)
    return {"success": success, "task_id": task_id}


# ─────────────────────────────────────────────────────────────────────────────
# Direct Tool Invocation (Filesystem Exploration & Inspection)
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/tools/invoke")
def invoke_tool(req: ToolInvokeRequest):
    """Directly invokes an inspection or browsing tool governed by workspace permissions."""
    name = req.tool_name.strip()
    args = req.arguments

    task_id = "direct_invoke"
    session_id = req.request_id or ""
    if req.approval_token:
        validation = consume_pending_tool_approval(
            req.approval_token,
            name,
            args,
            task_id,
            session_id=session_id,
        )
        if not validation.ok:
            return {
                "ok": False,
                "status": "APPROVAL_INVALID",
                "code": validation.code,
                "message": validation.message,
            }
        workspace_registry.register_approval_token(req.approval_token)
    execution_context = make_execution_context(
        ExternalToolSource.DIRECT_API,
        task_id,
        request_id=req.request_id or "",
        session_id=session_id,
        approval_token=req.approval_token,
    )
    res = agent_tool_registry.dispatch(name, args, task_id=task_id, execution_context=execution_context)
    if not res.success:
        if res.error_code == "APPROVAL_REQUIRED":
            tool = agent_tool_registry.get(name)
            side_effect = "read_only" if tool and tool.category.value in {"READ_ONLY", "VERIFICATION"} else "mutating"
            approval = issue_pending_tool_approval(
                name,
                args,
                task_id,
                session_id=session_id,
            )
            return {
                "ok": False,
                "status": "AWAITING_APPROVAL",
                "code": "APPROVAL_REQUIRED",
                "message": res.error or "This exact tool call requires approval.",
                "approval_id": approval.token,
                "approval_token": approval.token,
                "proposed_tool_calls": [{
                    "id": req.request_id or "direct-tool-call",
                    "name": name,
                    "arguments": args,
                    "side_effect_level": side_effect,
                    "destructive": bool(tool and tool.category.value == "DESTRUCTIVE"),
                    "policy": workspace_registry.get_policy().value,
                }],
                "approval_required": {
                    **res.metadata,
                    "approval_id": approval.token,
                    "approval_token": approval.token,
                    "expires_at": approval.expires_at,
                },
            }
        status_code = 403 if res.error_code in ("PATH_NOT_AUTHORIZED", "APPROVAL_REQUIRED", "EXPLICITLY_DENIED") else 400
        envelope = create_error_envelope(
            code=res.error_code or "TOOL_ERROR",
            message=res.error or f"Tool '{name}' failed.",
            required_action="Verify tool arguments and workspace authorization.",
            stage="tool_invocation",
            recoverable=True,
            diagnostics=res.metadata,
        )
        return JSONResponse(status_code=status_code, content=envelope.to_dict())

    return res.model_dump()


# ─────────────────────────────────────────────────────────────────────────────
# Audit Log Inspection
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/audit")
def get_audit_log(limit: int = Query(default=100, ge=1, le=1000), task_id: Optional[str] = None):
    """Retrieves redacted audit log records."""
    records = agent_audit.get_records(limit=limit, task_id=task_id)
    return {"records": records, "count": len(records)}


# ─────────────────────────────────────────────────────────────────────────────
# Unified Agent & Cross-Domain Coordination Endpoints
# ─────────────────────────────────────────────────────────────────────────────

from backend.agent.coordinator import (
    TaskDomain,
    UnifiedTaskEnvelope,
    UnifiedTaskReport,
    unified_task_coordinator,
)


@router.post("/unified/task", response_model=UnifiedTaskReport)
def execute_unified_task(envelope: UnifiedTaskEnvelope):
    """Coordinates and executes a task across Workspace and Data Science domains."""
    return unified_task_coordinator.coordinate_task(envelope)


@router.get("/unified/capabilities")
def get_unified_capabilities():
    """Returns the unified discoverable capability catalog across all domains."""
    return unified_task_coordinator.get_unified_capabilities()


@router.get("/unified/evidence/{task_id}")
def get_task_evidence(task_id: str):
    """Retrieves the factual evidence ledger collected for a task."""
    ledger = unified_task_coordinator.get_ledger(task_id)
    return {"task_id": task_id, "evidence": ledger.export_summary()}
