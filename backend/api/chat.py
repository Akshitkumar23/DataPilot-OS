"""
DataPilot OS — Single Authoritative Chat & Query API Router.
Handles POST /api/chat and POST /api/query requests.
Returns canonical query response contracts with appropriate HTTP status codes:
- HTTP 503: Ollama / Intent Planner Unavailable
- HTTP 422: Plan Invalid / Column Resolution Error / Ambiguous Intent / Code Validation Error
- HTTP 500: Sandbox Execution Error / Result Validation Error
- HTTP 200: Query Succeeded
"""

import ast
import hashlib
import logging
import json
import os
import re
import time
import uuid
from pathlib import Path
from datetime import datetime, timedelta, timezone
import pandas as pd
from typing import Dict, Any, Optional, List, Literal
from fastapi import APIRouter, HTTPException, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.core.execution_trace import (
    resolve_origin,
    sanitize_for_trace,
    trace_event,
    trace_scope,
)
from backend.core.request_context import request_context_scope
from backend.core.workflow_state import WorkflowMode
from backend.persistence.chat_threads import chat_thread_store

try:
    from backend.core.dataset_registry import dataset_registry
except ImportError:
    dataset_registry = None

from modules.query_orchestrator import QueryOrchestrator
from modules.models.execution_result import CanonicalQueryResponse, QueryErrorDetail
from modules.planning_agent import planning_agent
from backend.persistence.investigation_store import (
    ApprovalUnavailable,
    InvestigationStore,
    InvestigationStoreError,
    VersionConflict,
)

try:
    from backend.persistence.workflow_store import workflow_store
except ImportError:
    workflow_store = None

logger = logging.getLogger(__name__)

_investigation_store: Optional[InvestigationStore] = None

_COLUMN_KEYS = {"column", "columns", "target_column", "time_column", "feature_columns", "dimensions", "metrics", "group_by"}


def _get_investigation_store() -> InvestigationStore:
    global _investigation_store
    if _investigation_store is None:
        data_dir = os.getenv("DATAPILOT_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
        _investigation_store = InvestigationStore(os.path.join(data_dir, "investigations.sqlite3"))
    return _investigation_store


def _task_envelope(req: "ChatRequest", query: str, plan_id: str) -> Dict[str, Any]:
    from backend.agent.coordinator import unified_task_coordinator

    context = req.context or {}
    workspace_path = context.get("workspace_path")
    domain = unified_task_coordinator.determine_domain(query, req.dataset_id, workspace_path)
    return {
        "task_id": plan_id,
        "prompt": query,
        "domain": domain.value,
        "workspace_path": workspace_path,
        "dataset_id": req.dataset_id,
        "context": context,
    }


def _build_execution_bindings(commands: List[Dict[str, Any]], task_id: str, scope: str) -> List[Dict[str, Any]]:
    from backend.agent.permissions import CapabilityType, hash_tool_arguments
    from backend.agent.registry import ToolCategory, agent_tool_registry

    expires_at = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
    bindings = []
    for index, command in enumerate(commands):
        tool_id = str(command.get("tool") or "")
        tool = agent_tool_registry.get(tool_id)
        category = tool.category if tool else ToolCategory.READ_ONLY
        capability = CapabilityType.PROCESS if category == ToolCategory.EXECUTE_COMMAND else (
            CapabilityType.WRITE if category in {ToolCategory.WORKSPACE_WRITE, ToolCategory.DESTRUCTIVE} else CapabilityType.READ
        )
        bindings.append({
            "step_index": index,
            "approval_id": f"approval-{uuid.uuid4().hex}",
            "task_id": task_id,
            "tool_id": tool_id,
            "arguments_hash": hash_tool_arguments(dict(command.get("arguments") or {})),
            "grant_ids": [f"grant-{uuid.uuid4().hex}"],
            "capability": capability.value,
            "scope": scope,
            "expires_at": expires_at,
        })
    return bindings


def _persist_durable_plan(req: "ChatRequest", plan: Dict[str, Any], request_id: str) -> int:
    try:
        store = _get_investigation_store()
        plan_id = str(plan["plan_id"])
        envelope = _task_envelope(req, req.query, plan_id)
        task_id = f"task-{uuid.uuid4().hex[:12]}"
        workspace_scope = envelope.get("workspace_path")
        source_scope = None
        if req.dataset_id and dataset_registry:
            entry = dataset_registry.get(req.dataset_id)
            source_scope = getattr(entry, "file_path", None) if entry else None
        bindings = _build_execution_bindings(
            list(plan.get("commands") or []),
            task_id,
            str(workspace_scope or source_scope or plan_id),
        )
        plan["execution_approvals"] = bindings
        store.create_investigation(
            {"goal": req.query, "task_envelope": envelope},
            investigation_id=plan_id,
            idempotency_key=f"{request_id}:investigation",
            status="planned",
        )
        plan["task_envelope"] = envelope
        version = store.append_plan_version(
            plan_id,
            plan,
            expected_version=0,
            idempotency_key=f"{request_id}:plan:1",
        )
        plan["plan_version"] = version
        store.create_task_run(
            plan_id,
            version,
            task_id=task_id,
            idempotency_key=f"{request_id}:task",
            status="awaiting_approval",
        )
        for binding in bindings:
            store.record_grant(
                plan_id, binding["capability"], binding["scope"],
                grant_id=binding["grant_ids"][0],
                idempotency_key=f"{request_id}:grant:{binding['step_index']}",
                metadata={"task_id": task_id, "tool_id": binding["tool_id"]},
            )
            store.record_approval(
                task_id, version, binding["tool_id"], binding["arguments_hash"], binding["grant_ids"], binding["expires_at"],
                approval_id=binding["approval_id"],
                idempotency_key=f"{request_id}:approval:{binding['step_index']}",
            )
        return version
    except (InvestigationStoreError, KeyError, TypeError, ValueError) as exc:
        _stored_plan_error(
            request_id,
            "PLAN_STORE_UNAVAILABLE",
            f"The durable plan could not be persisted: {exc}",
            503,
        )


def _authorize_plan_command(plan: Dict[str, Any], step_index: int) -> str:
    from backend.agent.permissions import (
        BoundApproval,
        CapabilityGrant,
        CapabilityType,
        PermissionDeniedError,
        authorize_tool_call,
        workspace_registry,
    )
    from backend.agent.permissions import hash_tool_arguments

    bindings = plan.get("execution_approvals") or []
    commands = plan.get("commands") or []
    if step_index >= len(bindings) or step_index >= len(commands) or not isinstance(bindings[step_index], dict):
        raise PermissionDeniedError("APPROVAL_BINDING_MISSING", "The plan step has no bound execution approval.")
    command = commands[step_index]
    actual_tool_id = str(command.get("tool") or "")
    normalized_args = dict(command.get("arguments") or {})
    normalized_args_hash = hash_tool_arguments(normalized_args)
    plan_version = int(plan.get("plan_version") or 0)
    store = _get_investigation_store()

    durable = store.get_plan_version(str(plan.get("plan_id") or ""), plan_version)
    durable_plan = dict((durable or {}).get("plan") or {})
    durable_bindings = durable_plan.get("execution_approvals") or []
    if step_index >= len(durable_bindings) or not isinstance(durable_bindings[step_index], dict):
        raise ApprovalUnavailable("Durable plan approval binding is missing")
    durable_binding = durable_bindings[step_index]
    approval_id = str(durable_binding.get("approval_id") or "")
    expected_task_id = str(durable_binding.get("task_id") or "")
    expected_grant_ids = sorted(set(str(item) for item in durable_binding.get("grant_ids") or []))

    # Resolve authorization only from durable rows. The plan contributes the
    # actual command, never capability/scope bindings.
    with store._transaction() as connection:
        approval_row = connection.execute(
            "SELECT approvals.*, task_runs.investigation_id FROM approvals "
            "JOIN task_runs ON task_runs.task_id = approvals.task_id "
            "WHERE approvals.approval_id = ?",
            (approval_id,),
        ).fetchone()
        if approval_row is None:
            raise ApprovalUnavailable("Approval is missing, expired, or already consumed")
        if str(approval_row["task_id"]) != expected_task_id:
            raise ApprovalUnavailable("Approval task binding does not match the durable plan")
        grant_ids = sorted(set(str(item) for item in json.loads(approval_row["grant_ids_json"])))
        if grant_ids != expected_grant_ids:
            raise ApprovalUnavailable("Approval grant binding does not match the durable plan")
        placeholders = ",".join("?" for _ in grant_ids)
        grant_rows = connection.execute(
            f"SELECT * FROM source_grants WHERE grant_id IN ({placeholders}) "
            "AND investigation_id = ? AND revoked_at IS NULL",
            (*grant_ids, approval_row["investigation_id"]),
        ).fetchall() if grant_ids else []
    grants_by_id = {str(row["grant_id"]): row for row in grant_rows}
    if len(grants_by_id) != len(set(grant_ids)):
        raise ApprovalUnavailable("Approval references an unavailable capability grant")

    task_id = expected_task_id
    for grant_id in grant_ids:
        metadata = json.loads(grants_by_id[str(grant_id)]["metadata_json"] or "{}")
        if metadata.get("task_id") not in {None, task_id} or metadata.get("tool_id") not in {None, actual_tool_id}:
            raise ApprovalUnavailable("Approval grant does not match this exact tool call")
    consumed = store.consume_bound_approval(
        approval_id,
        task_id=task_id,
        plan_version=plan_version,
        tool_id=actual_tool_id,
        normalized_args_hash=normalized_args_hash,
        grant_ids=grant_ids,
    )
    for grant_id in consumed["grant_ids"]:
        persisted_grant = grants_by_id[str(grant_id)]
        workspace_registry.register_capability_grant(CapabilityGrant(
            grant_id=str(grant_id),
            task_id=task_id,
            capability=CapabilityType(str(persisted_grant["capability"])),
            scope_path=str(persisted_grant["scope"]),
        ))
    workspace_registry.register_bound_approval(BoundApproval(
        token=approval_id,
        task_id=str(consumed["task_id"]),
        plan_version=str(consumed["plan_version"]),
        tool_id=str(consumed["tool_id"]),
        arguments_hash=str(consumed["normalized_args_hash"]),
        grant_ids=tuple(consumed["grant_ids"]),
        expires_at=datetime.fromisoformat(str(approval_row["expires_at"])),
    ))
    authorize_tool_call(
        task_id,
        str(plan_version),
        actual_tool_id,
        normalized_args,
        consumed["grant_ids"],
        approval_token=approval_id,
    )
    workspace_registry.register_approval_token(approval_id)
    return task_id


def _begin_durable_task(plan: Dict[str, Any], request_id: str) -> str:
    store = _get_investigation_store()
    bindings = plan.get("execution_approvals") or []
    if not bindings:
        raise InvestigationStoreError("Plan has no per-command approval bindings")
    task_id = str(bindings[0].get("task_id") or "")
    task = store.resume_task(task_id)
    if task is None:
        raise InvestigationStoreError("Approved task does not exist")
    if str(task["status"]).lower() in {"succeeded", "failed", "cancelled", "cancellation_requested"}:
        raise ApprovalUnavailable(f"Task cannot be executed from terminal state: {task['status']}")
    store.append_event(
        task_id,
        "execution_started",
        {"plan_id": plan["plan_id"], "plan_version": plan["plan_version"]},
        idempotency_key=f"{request_id}:started",
        expected_version=task["version"],
        task_status="running",
    )
    return task_id


def _task_cancel_requested(task_id: str) -> bool:
    task = _get_investigation_store().resume_task(task_id)
    return bool(task and str(task["status"]).lower() in {"cancellation_requested", "cancelled"})


def _mark_task_cancelled(task_id: str, request_id: str) -> None:
    store = _get_investigation_store()
    task = store.resume_task(task_id)
    if not task or str(task["status"]).lower() == "cancelled":
        return
    store.append_event(
        task_id,
        "execution_cancelled",
        {"cancelled": True},
        idempotency_key=f"{request_id}:cancelled",
        expected_version=task["version"],
        task_status="cancelled",
    )


def _finish_durable_task(task_id: str, request_id: str, status: str, payload: Dict[str, Any]) -> None:
    store = _get_investigation_store()
    task = store.resume_task(task_id)
    if task is None:
        raise InvestigationStoreError("Task disappeared before terminal transition")
    if str(task["status"]).lower() in {"succeeded", "failed", "cancelled"}:
        raise VersionConflict(f"Task is already terminal: {task['status']}")
    store.append_event(
        task_id,
        "execution_finished" if status == "succeeded" else "execution_failed",
        payload,
        idempotency_key=f"{request_id}:finished",
        expected_version=task["version"],
        task_status=status,
    )


def _collect_required_columns(value: Any, key: Optional[str] = None) -> List[str]:
    """Extract explicit column references from the persisted semantic plan."""
    columns: List[str] = []
    if isinstance(value, dict):
        for child_key, child_value in value.items():
            columns.extend(_collect_required_columns(child_value, child_key))
    elif isinstance(value, list):
        for item in value:
            columns.extend(_collect_required_columns(item, key))
    elif key in _COLUMN_KEYS and isinstance(value, str) and value.strip():
        columns.append(value.strip())
    return list(dict.fromkeys(columns))


def _persist_workflow(req: "ChatRequest", response: CanonicalQueryResponse, request_id: str) -> None:
    if not workflow_store:
        return
    try:
        workflow_id = str(response.workflow_id or (req.context or {}).get("workflow_id") or f"wf_{request_id}")
        result = response.result or {}
        plan = dict(response.plan or {})
        plan.setdefault("mode", req.mode.value)
        plan.setdefault("plan_version", 1)
        plan.setdefault("approvals", [])
        plan.setdefault("artifacts", response.artifacts or {})
        response.plan = plan
        dataset_name = ""
        if req.dataset_id and dataset_registry:
            entry = dataset_registry.get(req.dataset_id)
            dataset_name = getattr(entry, "name", "") if entry else ""
        workflow_store.save({
            "workflow_id": workflow_id,
            "session_id": request_id,
            "user_query": req.query,
            "dataset_ids": [req.dataset_id] if req.dataset_id else [],
            "dataset_name": dataset_name,
            "intent": plan,
            "required_columns": _collect_required_columns(plan),
            "code": result.get("code") if isinstance(result, dict) else None,
            "insight_summary": (result.get("response") or result.get("answer") or "")[:500] if isinstance(result, dict) else "",
            "status": response.status,
        })
        response.workflow_id = workflow_id
    except Exception as exc:
        logger.warning("WORKFLOW_PERSIST_FAILED | request_id=%s | %s", request_id, exc)


def _strip_plan_slash_command(query_raw: str) -> tuple[str, bool]:
    """Detect leading '/plan ' slash command, returning (stripped_query, forced_plan)."""
    if query_raw and query_raw.lower().startswith("/plan "):
        return query_raw[6:].strip(), True
    return query_raw, False


def _is_workspace_or_file_query(
    query_raw: str,
    *,
    resolved_workspace: Optional[str],
    has_workspace_domain: bool,
) -> bool:
    if has_workspace_domain:
        return True
    q_low = (query_raw or "").lower()
    has_ds_kw = bool(re.search(
        r"\b(sql|duckdb|kmeans|regression|classification|random forest|forecast|timeseries|impute|correlate|correlation|histogram|scatter|bar chart|eda|outliers|cluster|variance|standard deviation)\b",
        q_low,
    ))
    has_explicit_path = bool(re.search(r'(?:^|[\s"\'(])~[\\/]|[A-Za-z]:[\\/][^\r\n:*?"<>|]+', query_raw or ""))
    if has_explicit_path and not has_ds_kw:
        return True
    ws_verbs = bool(re.search(
        r"\b(read|list|ls|open|show|inspect|find|search|grep|edit|write|create|patch|delete|move|run|execute|file|files|directory|folder|repo|codebase|script)\b"
        r"|\.(py|js|ts|jsx|tsx|md|txt|json|yaml|yml|toml|ini|cfg|log|sh|bat|ps1)\b",
        q_low,
    ))
    return bool(resolved_workspace and ws_verbs and not has_ds_kw)


router = APIRouter(prefix="/api", tags=["chat"])

class ChatRequest(BaseModel):
    query: str = Field(..., description="User natural language or structured analytical prompt")
    dataset_id: Optional[str] = Field(None, description="Optional active dataset ID")
    conversation_history: Optional[List[Dict[str, str]]] = Field(default_factory=list)
    context: Optional[Dict[str, Any]] = Field(default_factory=dict)
    request_id: Optional[str] = Field(None, description="Optional request tracking ID")
    mode: WorkflowMode = Field(
        default=WorkflowMode.ACT,
        description="plan creates a validated non-executing plan; act executes through the canonical engine",
    )
    execution_mode: Optional[str] = Field(None, description="Execution mode: plan | act")
    plan_id: Optional[str] = Field(None, description="Persisted plan to execute in Act mode")
    plan_version: Optional[int] = Field(None, ge=1, description="Exact persisted plan version")
    approvals: List[Dict[str, Any]] = Field(default_factory=list)
    approval: bool = Field(False, description="Explicit approval for the persisted plan's gated steps")
    source_authorization: Optional[str] = Field(None, description="One-use authorization for a selected local source")
    model: Optional[str] = Field(None, description="Optional Ollama model override")
    context_references: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Structured @dataset/@column/@file/@sheet references pinned by the user",
    )
    approval_id: Optional[str] = Field(None, description="Bound HITL approval ID for resuming gated tool calls")
    approved_tool_calls: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Exact approved tool calls bound to approval_id",
    )
    resume_checkpoint: Optional[Dict[str, Any]] = Field(default=None, exclude=True)
    resume_owner_id: Optional[str] = Field(default=None, exclude=True)
    copilot_mode: bool = Field(
        default=False,
        description="When true, route directly to CopilotReActAgent without legacy QueryOrchestrator heuristics",
    )

    @model_validator(mode="after")
    def reconcile_execution_mode(self):
        if self.execution_mode:
            em = str(self.execution_mode).lower().strip()
            if em == "act":
                self.mode = WorkflowMode.ACT
            elif em == "plan":
                self.mode = WorkflowMode.PLAN
        return self


def _build_investigation_lifecycle(
    req: ChatRequest,
    plan: Dict[str, Any],
    query: str,
) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Build strict lifecycle state without executing analytical work."""
    envelope = plan.get("task_envelope") or {}
    dataset_id = req.dataset_id
    fingerprint = (req.context or {}).get("dataset_hash")
    if (
        plan.get("primary_intent") in {"WORKSPACE_AGENT", "COORDINATED_AGENT"}
        or envelope.get("domain") != "DATA_SCIENCE"
        or not dataset_id
        or not fingerprint
    ):
        return None, None
    from backend.investigation.orchestrator import InvestigationLifecycleOrchestrator

    spec = InvestigationLifecycleOrchestrator.build_analysis_spec(
        plan, dataset_id=dataset_id, fingerprint=fingerprint, raw_query=query
    )
    state = InvestigationLifecycleOrchestrator.create_state(
        investigation_id=plan["plan_id"],
        query=query,
        dataset_id=dataset_id,
        fingerprint=fingerprint,
        spec=spec,
        context=req.context,
    )
    return state.model_dump(mode="json"), spec.model_dump(mode="json")


def _prepare_investigation_act(
    plan: Dict[str, Any],
    df: Optional[pd.DataFrame],
    request_id: str,
    task_id: str,
):
    lifecycle = plan.get("investigation_lifecycle")
    spec_payload = plan.get("investigation_analysis_spec")
    if not lifecycle or not spec_payload:
        return None
    if df is None:
        raise ValueError("Investigation execution requires the approved dataset.")
    from backend.ds_engine.analysis_spec_v3 import AnalysisSpecV3
    from backend.investigation.orchestrator import InvestigationLifecycleOrchestrator

    spec = AnalysisSpecV3.model_validate(spec_payload)
    fingerprint = spec.dataset.fingerprint if spec.dataset else None
    if not fingerprint:
        raise ValueError("Investigation source fingerprint is missing.")
    state = InvestigationLifecycleOrchestrator(_get_investigation_store()).prepare_act(
        investigation_id=plan["plan_id"],
        current_fingerprint=fingerprint,
        df=df,
        spec=spec,
        request_id=request_id,
        task_id=task_id,
    )
    return {"state": state, "spec": spec}


def _complete_investigation_act(
    plan: Dict[str, Any],
    lifecycle_context: Optional[Dict[str, Any]],
    response: CanonicalQueryResponse,
    task_id: str,
    request_id: str,
) -> None:
    if not lifecycle_context or str(response.status).upper() != "SUCCEEDED":
        return
    from backend.investigation.orchestrator import InvestigationLifecycleOrchestrator

    completed = InvestigationLifecycleOrchestrator(_get_investigation_store()).complete_act(
        investigation_id=plan["plan_id"],
        task_id=task_id,
        request_id=request_id,
        spec=lifecycle_context["spec"],
        response=response.model_dump(mode="json"),
    )
    lifecycle_result = {
        "investigation_id": completed.investigation_id,
        "revision": completed.revision,
        "current_stage": completed.current_stage.value,
        "evidence_ids": [item.evidence_id for item in completed.evidence],
    }
    response.plan = {**(response.plan or plan), "investigation_lifecycle": lifecycle_result}
    response.result = {**(response.result or {}), "investigation_lifecycle": lifecycle_result}


def _handle_plan_request(
    req: ChatRequest,
    query_raw: str,
    df: Optional[pd.DataFrame],
    request_id: str,
) -> CanonicalQueryResponse:
    """Build and persist an LLM-grounded plan without invoking an operator."""
    domain = _task_envelope(req, query_raw, "pending")["domain"]
    if domain in {"WORKSPACE", "COORDINATED"}:
        try:
            from backend.agent.planner import generate_task_plan

            workspace_plan = generate_task_plan(
                user_prompt=query_raw,
                workspace_path=(req.context or {}).get("workspace_path"),
                context_files=(req.context or {}).get("context_files") or [],
            )
            data_science_plan = None
            data_science_steps: List[Dict[str, Any]] = []
            data_science_commands: List[Dict[str, Any]] = []
            if domain == "COORDINATED":
                data_science_plan = planning_agent.plan_query(
                    query_raw=query_raw,
                    df=df,
                    conversation_history=req.conversation_history,
                    context=req.context,
                )
                if data_science_plan.get("error_code"):
                    planned = data_science_plan
                    raise ValueError(data_science_plan.get("error_message") or data_science_plan["error_code"])
                data_science_steps = list(data_science_plan.get("execution_plan") or [])
                data_science_commands = list(data_science_plan.get("commands") or [
                    {"tool": step.get("action_type"), "arguments": step.get("parameters") or {}}
                    for step in data_science_steps
                ])

            workspace_steps = [
                {
                    "step_number": len(data_science_steps) + index,
                    "step_name": step.tool_name,
                    "description": step.explanation,
                    "action_type": step.tool_name,
                    "parameters": step.arguments,
                    "requires_dataset": False,
                    "side_effect_level": "mutation" if step.requires_approval else "read_only",
                    "expected_artifacts": ["workspace_result"],
                    "depends_on": [data_science_steps[-1].get("step_number", len(data_science_steps))] if data_science_steps else [],
                }
                for index, step in enumerate(workspace_plan.steps, start=1)
            ]
            workspace_commands = [{"tool": step.tool_name, "arguments": step.arguments} for step in workspace_plan.steps]
            workspace_templates = []
            for command in workspace_commands:
                arguments = dict(command.get("arguments") or {})
                content_key = next((key for key in ("content", "new_content") if key in arguments), None)
                if content_key:
                    arguments[content_key] = {"$ref": "data_science.result"}
                workspace_templates.append({"tool": command["tool"], "arguments": arguments})
            if domain == "COORDINATED" and (
                not data_science_commands
                or not workspace_commands
                or not any(
                    isinstance(value, dict) and value.get("$ref") == "data_science.result"
                    for command in workspace_templates
                    for value in command["arguments"].values()
                )
            ):
                planned = {
                    "error_code": "COORDINATED_PLAN_INVALID",
                    "error_message": "Coordinated tasks require a data-science stage and a workspace output template.",
                }
                raise ValueError(planned["error_message"])
            planned = {
                "primary_intent": "WORKSPACE_AGENT" if domain == "WORKSPACE" else "COORDINATED_AGENT",
                "execution_plan": data_science_steps + workspace_steps,
                "commands": data_science_commands if domain == "COORDINATED" else workspace_commands,
                "workspace_plan": workspace_plan.model_dump(),
                "workspace_command_templates": workspace_templates if domain == "COORDINATED" else [],
                "data_science_plan": data_science_plan,
                "coordinated_stages": ({
                    "state": "data_science_approved",
                    "data_science_command_count": len(data_science_commands),
                    "workspace_command_count": len(workspace_commands),
                    "workspace_depends_on_data_science": True,
                } if domain == "COORDINATED" else None),
                "is_ambiguous": workspace_plan.is_ambiguous,
                "needs_review": workspace_plan.is_ambiguous,
                "clarification": workspace_plan.clarification_needed,
            }
        except Exception as exc:
            if not isinstance(locals().get("planned"), dict) or not planned.get("error_code"):
                planned = {
                    "error_code": getattr(exc, "code", "WORKSPACE_PLANNING_FAILED"),
                    "error_message": getattr(exc, "message", str(exc)),
                }
    else:
        planned = planning_agent.plan_query(
            query_raw=query_raw,
            df=df,
            conversation_history=req.conversation_history,
            context=req.context,
        )
    error_code = str(planned.get("error_code") or "")
    needs_review = bool(
        planned.get("needs_review")
        or planned.get("is_ambiguous")
        or planned.get("tool") == "clarification_needed"
        or error_code in {"CLARIFICATION_REQUIRED", "AMBIGUOUS_INTENT"}
    )
    if error_code and not needs_review:
        response = CanonicalQueryResponse(
            request_id=request_id,
            status="FAILED",
            decision="failed",
            phase="PLANNING",
            plan={"mode": "plan", "plan_version": 1, "status": "failed"},
            error=QueryErrorDetail(
                code=error_code,
                message=planned.get("error_message") or "Planning failed.",
                phase="PLANNING",
                request_id=request_id,
            ),
        )
        _persist_workflow(req, response, request_id)
        http_status = 503 if error_code == "INTENT_PLANNER_UNAVAILABLE" else 422
        raise HTTPException(status_code=http_status, detail=response.model_dump())

    steps = planned.get("execution_plan") or []
    if needs_review and not steps:
        clarification = (
            planned.get("clarification")
            or planned.get("ambiguity_reason")
            or planned.get("error_message")
            or "Please clarify the requested analysis before execution."
        )
        response = CanonicalQueryResponse(
            request_id=request_id,
            status="NEEDS_CLARIFICATION",
            decision="clarify",
            phase="PLAN_VALIDATION",
            clarification=clarification,
            candidate_columns=planned.get("candidate_columns") or [],
            plan={**planned, "mode": "plan", "plan_version": 1, "status": "needs_review"},
            error=QueryErrorDetail(
                code=error_code or "CLARIFICATION_REQUIRED",
                message=clarification,
                phase="PLAN_VALIDATION",
                request_id=request_id,
                candidate_columns=planned.get("candidate_columns") or [],
            ),
        )
        _persist_workflow(req, response, request_id)
        raise HTTPException(status_code=422, detail=response.model_dump())

    commands = planned.get("commands")
    if not isinstance(commands, list):
        commands = [
            {"tool": step.get("action_type"), "arguments": step.get("parameters") or {}}
            for step in steps
        ]
    if not 1 <= len(commands) <= 8 or any(not isinstance(item, dict) or not item.get("tool") for item in commands):
        response = CanonicalQueryResponse(
            request_id=request_id,
            status="FAILED",
            decision="failed",
            phase="PLAN_VALIDATION",
            plan={"mode": "plan", "plan_version": 1, "status": "failed"},
            error=QueryErrorDetail(
                code="INTENT_PLAN_INVALID",
                message="A plan must contain between 1 and 8 valid capability commands.",
                phase="PLAN_VALIDATION",
                request_id=request_id,
            ),
        )
        _persist_workflow(req, response, request_id)
        raise HTTPException(status_code=422, detail=response.model_dump())

    approvals = [
        {"step_number": step["step_number"], "status": "required"}
        for step in steps
        if step.get("side_effect_level") != "read_only"
    ]
    if domain == "COORDINATED":
        approvals = [{"stage": "data_science", "status": "required"}] + [
            {"step_number": step["step_number"], "stage": "workspace", "status": "pending_resolution"}
            for step in steps[len(planned.get("data_science_plan", {}).get("execution_plan") or []):]
        ]
    expected_artifacts = list(dict.fromkeys(
        artifact
        for step in steps
        for artifact in step.get("expected_artifacts", [])
    ))
    plan_id = f"plan-{uuid.uuid4().hex[:12]}"
    plan = {
        **planned,
        "commands": commands,
        "mode": "plan",
        "plan_id": plan_id,
        "plan_version": 1,
        "status": "needs_review",
        "approvals": approvals,
        "approval_required": True,
        "dataset_id": req.dataset_id,
        "dataset_hash": (req.context or {}).get("dataset_hash"),
        "artifacts": expected_artifacts,
        "steps": steps,
    }
    plan["task_envelope"] = _task_envelope(req, query_raw, plan_id)
    lifecycle_state, lifecycle_spec = _build_investigation_lifecycle(req, plan, query_raw)
    if lifecycle_state is not None:
        plan["investigation_lifecycle"] = lifecycle_state
        plan["investigation_analysis_spec"] = lifecycle_spec
    plan_version = _persist_durable_plan(req, plan, request_id)
    if lifecycle_state is not None:
        from backend.investigation.contracts import InvestigationState
        from backend.investigation.orchestrator import InvestigationLifecycleOrchestrator

        InvestigationLifecycleOrchestrator(_get_investigation_store()).persist_initial(
            InvestigationState.model_validate(lifecycle_state),
            idempotency_key=f"{request_id}:lifecycle:initial",
        )
    step_names = ", ".join(step.get("step_name", "analysis") for step in steps)
    summary = (
        f"Plan prepared with {len(steps)} validated step(s)"
        + (f": {step_names}." if step_names else ".")
        + " No analysis or dataset mutation was executed."
    )
    clarification = None
    if needs_review:
        clarification = (
            planned.get("clarification")
            or planned.get("ambiguity_reason")
            or planned.get("error_message")
            or "Please clarify the requested analysis before execution."
        )
        summary += f" Review required: {clarification}"
    response = CanonicalQueryResponse(
        request_id=request_id,
        status="NEEDS_REVIEW",
        decision="plan",
        phase="PLAN_VALIDATION",
        plan=plan,
        response=summary,
        clarification=clarification,
        result={
            "response": summary,
            "mode": "plan",
            "plan_id": plan_id,
            "plan_status": plan["status"],
            "plan_version": plan_version,
            "approval_required": True,
            "steps": steps,
        },
        workflow_id=plan_id,
    )
    _persist_workflow(req, response, request_id)
    return response


def _stored_plan_error(request_id: str, code: str, message: str, http_status: int = 409) -> None:
    response = CanonicalQueryResponse(
        request_id=request_id,
        status="FAILED",
        decision="failed",
        phase="PLAN_VALIDATION",
        error=QueryErrorDetail(
            code=code,
            message=message,
            phase="PLAN_VALIDATION",
            request_id=request_id,
        ),
    )
    raise HTTPException(status_code=http_status, detail=response.model_dump())


def _load_stored_plan(
    req: ChatRequest,
    resolved_id: Optional[str],
    dataset_hash: Optional[str],
    request_id: str,
) -> tuple[Dict[str, Any], str, bool]:
    """Load one immutable plan and verify all execution-bound identities."""
    if not req.plan_id or req.plan_version is None:
        _stored_plan_error(request_id, "PLAN_VERSION_REQUIRED", "Act with plan_id requires its exact plan_version.", 422)
    durable = None
    try:
        durable = _get_investigation_store().get_plan_version(req.plan_id, req.plan_version)
    except InvestigationStoreError as exc:
        _stored_plan_error(request_id, "PLAN_STORE_UNAVAILABLE", str(exc), 503)

    record = None
    is_durable = durable is not None
    if is_durable:
        plan = dict(durable["plan"])
        stored_query = str((plan.get("task_envelope") or {}).get("prompt") or req.query)
        stored_status = str(plan.get("status") or "")
        stored_dataset_ids = [plan.get("dataset_id")] if plan.get("dataset_id") else []
    else:
        legacy = workflow_store.get(req.plan_id) if workflow_store is not None and hasattr(workflow_store, "get") else None
        if legacy is not None:
            _stored_plan_error(
                request_id,
                "LEGACY_PLAN_REQUIRES_MIGRATION",
                "This legacy plan has no durable bound approvals. Create a new Plan before Act.",
                409,
            )
        _stored_plan_error(request_id, "PLAN_NOT_FOUND", "The requested persisted plan does not exist.", 404)

    if plan.get("plan_id") != req.plan_id or plan.get("mode") != "plan":
        _stored_plan_error(request_id, "PLAN_IDENTITY_MISMATCH", "Stored workflow is not the requested validated plan.")
    if int(plan.get("plan_version") or 0) != req.plan_version:
        _stored_plan_error(request_id, "PLAN_VERSION_MISMATCH", "The requested plan version is stale.")
    if stored_status.upper() not in {"READY", "NEEDS_REVIEW", "PLANNED"}:
        _stored_plan_error(request_id, "PLAN_STALE", "This plan is no longer executable.")

    stored_dataset_id = plan.get("dataset_id") or next(iter(stored_dataset_ids), None)
    if stored_dataset_id != resolved_id:
        _stored_plan_error(request_id, "PLAN_DATASET_MISMATCH", "The active dataset does not match the planned dataset.")
    stored_hash = plan.get("dataset_hash")
    if stored_dataset_id and (not stored_hash or not dataset_hash):
        _stored_plan_error(
            request_id,
            "PLAN_DATASET_HASH_REQUIRED",
            "Dataset-bound plans require both the persisted and current dataset hash.",
            422,
        )
    if stored_hash != dataset_hash:
        _stored_plan_error(request_id, "PLAN_DATASET_STALE", "The dataset changed after this plan was created.")

    commands = plan.get("commands")
    if not isinstance(commands, list):
        commands = [
            {"tool": step.get("action_type"), "arguments": step.get("parameters") or {}}
            for step in plan.get("steps", [])
            if isinstance(step, dict)
        ]
        plan["commands"] = commands
    if not isinstance(commands, list) or not 1 <= len(commands) <= 8:
        _stored_plan_error(request_id, "INTENT_PLAN_INVALID", "Stored plan commands are missing or outside the 1-8 command limit.", 422)
    if plan.get("is_ambiguous") or plan.get("needs_review"):
        _stored_plan_error(request_id, "PLAN_NEEDS_CLARIFICATION", "Resolve the plan's semantic ambiguity before Act execution.", 422)
    approval_required = bool(
        plan.get("approval_required")
        or any(item.get("status") == "required" for item in plan.get("approvals", []) if isinstance(item, dict))
    )
    if not req.approval:
        _stored_plan_error(
            request_id,
            "PLAN_APPROVAL_REQUIRED",
            "Explicit approval is required before this plan can execute.",
            422,
        )

    if approval_required:
        plan["approvals"] = [
            {**approval, "status": "approved"}
            for approval in plan.get("approvals", [])
        ]
    return plan, stored_query, is_durable


def _cancelled_response(plan: Dict[str, Any], request_id: str, task_id: str) -> CanonicalQueryResponse:
    _mark_task_cancelled(task_id, request_id)
    return CanonicalQueryResponse(
        request_id=request_id,
        status="CANCELLED",
        decision="failed",
        phase="CANCELLED",
        plan={**plan, "execution_mode": "act", "task_id": task_id},
        result={"task_id": task_id, "cancelled": True},
        workflow_id=plan.get("plan_id"),
    )


def _append_coordinated_stage_event(task_id: str, request_id: str, stage: str, status: str) -> None:
    store = _get_investigation_store()
    task = store.resume_task(task_id)
    if not task or str(task["status"]).lower() in {"succeeded", "failed", "cancelled"}:
        return
    store.append_event(
        task_id,
        "coordinated_stage_completed",
        {"stage": stage, "status": status, "evidence": f"{stage}:{status}"},
        idempotency_key=f"{request_id}:stage:{stage}",
        expected_version=task["version"],
        task_status="running",
    )


def _persist_resolved_coordinated_plan(
    plan: Dict[str, Any],
    ds_result: Any,
    request_id: str,
    completed_task_id: str,
) -> Dict[str, Any]:
    store = _get_investigation_store()
    safe_result = json.loads(json.dumps(ds_result, default=str))
    if isinstance(safe_result, dict):
        report_content = next(
            (str(safe_result[key]) for key in ("response", "answer", "summary") if safe_result.get(key) is not None),
            json.dumps(safe_result, ensure_ascii=False, indent=2),
        )
    else:
        report_content = str(safe_result)

    def resolve(value: Any) -> Any:
        if isinstance(value, dict) and value == {"$ref": "data_science.result"}:
            return report_content
        if isinstance(value, dict):
            return {key: resolve(child) for key, child in value.items()}
        if isinstance(value, list):
            return [resolve(child) for child in value]
        return value

    templates = list(plan.get("workspace_command_templates") or [])
    resolved_commands = [resolve(command) for command in templates]
    if not resolved_commands or any(
        isinstance(value, dict) and value.get("$ref") == "data_science.result"
        for command in resolved_commands
        for value in (command.get("arguments") or {}).values()
    ):
        raise InvestigationStoreError("Coordinated workspace output template could not be resolved")

    current_version = int(plan["plan_version"])
    next_version = current_version + 1
    next_task_id = f"task-{uuid.uuid4().hex[:12]}"
    workspace_scope = str((plan.get("task_envelope") or {}).get("workspace_path") or plan["plan_id"])
    bindings = _build_execution_bindings(resolved_commands, next_task_id, workspace_scope)
    workspace_plan = dict(plan.get("workspace_plan") or {})
    workspace_steps = [dict(step) for step in workspace_plan.get("steps") or []]
    for index, command in enumerate(resolved_commands):
        if index < len(workspace_steps):
            workspace_steps[index]["arguments"] = dict(command.get("arguments") or {})
    workspace_plan["steps"] = workspace_steps
    resolved_plan = {
        **plan,
        "plan_version": next_version,
        "commands": resolved_commands,
        "execution_approvals": bindings,
        "workspace_plan": workspace_plan,
        "data_science_evidence": safe_result,
        "coordinated_stages": {
            **(plan.get("coordinated_stages") or {}),
            "state": "workspace_awaiting_approval",
            "data_science_command_count": 0,
            "workspace_command_count": len(resolved_commands),
        },
        "resolved_command_diff": {"before": templates, "after": resolved_commands},
        "approvals": [
            {
                "step_number": index + 1,
                "stage": "workspace",
                "status": "required",
                "arguments_hash": binding["arguments_hash"],
            }
            for index, binding in enumerate(bindings)
        ],
        "status": "needs_review",
    }
    store.record_artifact(
        completed_task_id,
        "coordinated_data_science_result",
        f"investigation:{plan['plan_id']}:plan:{current_version}",
        metadata={"result": safe_result},
        idempotency_key=f"{request_id}:coordinated:ds-artifact",
    )
    store.append_plan_version(
        plan["plan_id"],
        resolved_plan,
        expected_version=current_version,
        idempotency_key=f"{request_id}:coordinated:resolved-plan",
    )
    store.create_task_run(
        plan["plan_id"],
        next_version,
        task_id=next_task_id,
        idempotency_key=f"{request_id}:coordinated:workspace-task",
        status="awaiting_approval",
    )
    for binding in bindings:
        store.record_grant(
            plan["plan_id"],
            binding["capability"],
            binding["scope"],
            grant_id=binding["grant_ids"][0],
            idempotency_key=f"{request_id}:coordinated:grant:{binding['step_index']}",
            metadata={"task_id": next_task_id, "tool_id": binding["tool_id"]},
        )
        store.record_approval(
            next_task_id,
            next_version,
            binding["tool_id"],
            binding["arguments_hash"],
            binding["grant_ids"],
            binding["expires_at"],
            approval_id=binding["approval_id"],
            idempotency_key=f"{request_id}:coordinated:approval:{binding['step_index']}",
        )
    return resolved_plan


def _execute_workspace_plan(
    plan: Dict[str, Any],
    request_id: str,
    task_id: str,
    *,
    command_offset: int = 0,
    commands: Optional[List[Dict[str, Any]]] = None,
) -> CanonicalQueryResponse:
    from backend.agent.orchestrator import task_orchestrator
    from backend.agent.planner import WorkspaceTaskPlan
    from backend.agent.registry import ToolCategory, agent_tool_registry
    from backend.agent import tools as agent_tools

    workspace_payload = plan.get("workspace_plan")
    if not isinstance(workspace_payload, dict):
        _stored_plan_error(request_id, "WORKSPACE_PLAN_INVALID", "Persisted workspace plan is missing.", 422)
    workspace_plan = WorkspaceTaskPlan(**workspace_payload).model_copy(update={"task_id": task_id})
    for step in workspace_plan.steps:
        step.requires_approval = False
        step.status = "PENDING"
    task_orchestrator.register_plan(workspace_plan)
    execution_steps = []
    workspace_commands = commands if commands is not None else list(plan.get("commands") or [])
    for local_index, command in enumerate(workspace_commands):
        index = command_offset + local_index
        if _task_cancel_requested(task_id):
            agent_tools.cancel_running_command(task_id)
            return _cancelled_response(plan, request_id, task_id)
        _authorize_plan_command(plan, index)
        tool_name = str(command.get("tool") or "")
        tool = agent_tool_registry.get(tool_name)
        args = dict(command.get("arguments") or {})
        approval_token = str(plan["execution_approvals"][index]["approval_id"])
        args["approval_token"] = approval_token
        from backend.agent.execution_context import ExternalToolSource, make_execution_context
        execution_context = make_execution_context(
            ExternalToolSource.LEGACY_PLAN,
            task_id,
            request_id=request_id,
            approval_token=approval_token,
        )
        result = agent_tool_registry.dispatch(tool_name, args, task_id, execution_context=execution_context)
        if _task_cancel_requested(task_id) or bool((result.output or {}).get("cancelled") if isinstance(result.output, dict) else False):
            agent_tools.cancel_running_command(task_id)
            return _cancelled_response(plan, request_id, task_id)
        execution_steps.append({
            "step_number": local_index + 1,
            "tool": tool_name,
            "arguments": command.get("arguments") or {},
            "status": "SUCCEEDED" if result.success else "FAILED",
            "result": result.output,
        })
        if not result.success:
            return CanonicalQueryResponse(
                request_id=request_id,
                status="FAILED",
                decision="failed",
                phase="EXECUTING",
                plan={**plan, "execution_mode": "act", "execution_steps": execution_steps, "task_id": task_id},
                error=QueryErrorDetail(code=result.error_code or "WORKSPACE_TOOL_FAILED", message=result.error or "Workspace tool failed.", phase="EXECUTING", request_id=request_id),
                result={"task_id": task_id, "steps": execution_steps},
                workflow_id=plan.get("plan_id"),
            )
    return CanonicalQueryResponse(
        request_id=request_id,
        status="SUCCEEDED",
        decision="execute",
        phase="SUCCEEDED",
        plan={**plan, "execution_mode": "act", "execution_steps": execution_steps, "task_id": task_id},
        response=f"Completed {len(execution_steps)} approved workspace step(s).",
        result={"task_id": task_id, "steps": execution_steps},
        workflow_id=plan.get("plan_id"),
    )


def _execute_coordinated_plan(
    req: ChatRequest,
    plan: Dict[str, Any],
    stored_query: str,
    df: Optional[pd.DataFrame],
    request_id: str,
    output_frames: List[pd.DataFrame],
    task_id: str,
) -> CanonicalQueryResponse:
    stages = plan.get("coordinated_stages") or {}
    state = str(stages.get("state") or "data_science_approved")
    if state == "workspace_awaiting_approval":
        workspace_response = _execute_workspace_plan(plan, request_id, task_id)
        workspace_status = str(workspace_response.status).upper()
        if workspace_status == "CANCELLED":
            return workspace_response
        _append_coordinated_stage_event(task_id, request_id, "workspace", workspace_status)
        workspace_response.result = {
            "task_id": task_id,
            "data_science": plan.get("data_science_evidence"),
            "workspace": workspace_response.result,
            "evidence": [
                {"stage": "data_science", "status": "SUCCEEDED", "artifact": "coordinated_data_science_result"},
                {"stage": "workspace", "status": workspace_status},
            ],
        }
        if workspace_status == "SUCCEEDED":
            workspace_response.response = "Completed the newly approved workspace output from persisted data-science evidence."
            workspace_response.plan = {
                **(workspace_response.plan or {}),
                "completed_stages": ["data_science", "workspace"],
            }
        return workspace_response

    if state != "data_science_approved":
        _stored_plan_error(request_id, "COORDINATED_PLAN_INVALID", "Unknown coordinated execution state.", 422)
    ds_count = int(stages.get("data_science_command_count") or 0)
    commands = list(plan.get("commands") or [])
    if ds_count < 1 or ds_count != len(commands) or not plan.get("workspace_command_templates"):
        _stored_plan_error(request_id, "COORDINATED_PLAN_INVALID", "Coordinated plan must preserve approved data-science commands and a workspace template.", 422)

    ds_plan = {
        **plan,
        "commands": commands[:ds_count],
        "execution_approvals": list(plan.get("execution_approvals") or [])[:ds_count],
        "steps": list((plan.get("data_science_plan") or {}).get("execution_plan") or []),
        "execution_plan": list((plan.get("data_science_plan") or {}).get("execution_plan") or []),
        "task_envelope": {**(plan.get("task_envelope") or {}), "domain": "DATA_SCIENCE"},
    }
    ds_response = _execute_stored_plan(req, ds_plan, stored_query, df, request_id, output_frames, task_id)
    ds_status = str(ds_response.status).upper()
    if ds_status == "CANCELLED":
        return ds_response
    _append_coordinated_stage_event(task_id, request_id, "data_science", ds_status)
    if ds_status != "SUCCEEDED":
        ds_response.plan = {**plan, "execution_mode": "act", "failed_stage": "data_science"}
        return ds_response

    resolved_plan = _persist_resolved_coordinated_plan(plan, ds_response.result, request_id, task_id)
    resolved_task_id = str(resolved_plan["execution_approvals"][0]["task_id"])
    return CanonicalQueryResponse(
        request_id=request_id,
        status="AWAITING_APPROVAL",
        decision="plan",
        phase="PLAN_VALIDATION",
        plan={**resolved_plan, "task_id": resolved_task_id},
        response="Data-science evidence is complete. Review and approve the newly resolved workspace command.",
        result={
            "task_id": resolved_task_id,
            "previous_task_id": task_id,
            "plan_id": resolved_plan["plan_id"],
            "plan_version": resolved_plan["plan_version"],
            "data_science": ds_response.result,
            "resolved_commands": resolved_plan["commands"],
            "resolved_command_diff": resolved_plan["resolved_command_diff"],
            "approval_required": True,
            "evidence": [{"stage": "data_science", "status": ds_status, "artifact": "coordinated_data_science_result"}],
        },
        workflow_id=plan.get("plan_id"),
    )


def _is_investigation_plan(plan: Dict[str, Any]) -> bool:
    if not isinstance(plan, dict):
        return False
    if plan.get("is_investigation") is True:
        return True
    commands = plan.get("commands") or []
    if isinstance(commands, list) and len(commands) > 1:
        investigation_tools = {
            "eda_data", "clean_data", "group_data", "statistical_test",
            "correlate_data", "train_model", "explain_features",
            "detect_anomalies", "audit_metric_distribution",
        }
        if plan.get("investigation_lifecycle") or any(
            isinstance(cmd, dict) and cmd.get("tool") in investigation_tools
            for cmd in commands
        ):
            return True
    return False


def _execute_investigation_campaign(
    req: ChatRequest,
    plan: Dict[str, Any],
    stored_query: str,
    df: Optional[pd.DataFrame],
    request_id: str,
    task_id: str,
) -> CanonicalQueryResponse:
    if _task_cancel_requested(task_id):
        return _cancelled_response(plan, request_id, task_id)
    if df is None:
        return CanonicalQueryResponse(
            request_id=request_id,
            status="FAILED",
            decision="failed",
            phase="EXECUTING",
            plan=plan,
            error=QueryErrorDetail(
                code="NO_DATASET_LOADED",
                message="An active dataset is required to execute an investigation campaign.",
                phase="EXECUTING",
                request_id=request_id,
            ),
            workflow_id=req.plan_id,
        )
    from backend.investigation.campaign_runner import InvestigationCampaignRunner
    runner = InvestigationCampaignRunner()
    store = _get_investigation_store()
    investigation_id = str(plan.get("plan_id") or f"inv-{uuid.uuid4().hex[:8]}")
    dataset_name = (
        (req.context or {}).get("dataset_name")
        or plan.get("dataset_name")
        or (req.dataset_id or "dataset")
    )
    campaign_result = runner.execute_campaign(
        plan=plan,
        df=df,
        task_id=task_id,
        investigation_id=investigation_id,
        store=store,
        dataset_name=dataset_name,
        query=stored_query or req.query,
    )
    receipt_dict = campaign_result.get("receipt") or {}
    report_md = campaign_result.get("report_markdown") or ""
    execution_steps = campaign_result.get("stage_summaries", [])

    return CanonicalQueryResponse(
        request_id=request_id,
        status="SUCCEEDED",
        decision="execute",
        phase="SUCCEEDED",
        plan={
            **plan,
            "execution_mode": "act",
            "execution_steps": execution_steps,
            "is_investigation": True,
        },
        response=report_md,
        result={
            "task_id": task_id,
            "investigation_id": investigation_id,
            "report_path": campaign_result.get("report_path"),
            "report_markdown": report_md,
            "receipt": receipt_dict,
            "stage_summaries": execution_steps,
        },
        workflow_id=req.plan_id,
    )


def _execute_stored_plan(
    req: ChatRequest,
    plan: Dict[str, Any],
    stored_query: str,
    df: Optional[pd.DataFrame],
    request_id: str,
    output_frames: List[pd.DataFrame],
    task_id: str,
) -> CanonicalQueryResponse:
    """Execute persisted commands directly through the validated deterministic path."""
    from backend.ds_engine.dataset_profiler import DatasetProfiler
    from backend.ds_engine.execution_graph import ExecutionGraphCompiler
    from modules.capability_registry import capability_registry

    domain = str((plan.get("task_envelope") or {}).get("domain") or "DATA_SCIENCE")
    if domain == "COORDINATED":
        return _execute_coordinated_plan(req, plan, stored_query, df, request_id, output_frames, task_id)
    if domain == "WORKSPACE":
        return _execute_workspace_plan(plan, request_id, task_id)

    if _is_investigation_plan(plan):
        return _execute_investigation_campaign(req, plan, stored_query, df, request_id, task_id)

    validated_executor = getattr(QueryOrchestrator, "process_validated_plan", None)
    if callable(validated_executor) and len(plan.get("commands") or []) == 1:
        if _task_cancel_requested(task_id):
            return _cancelled_response(plan, request_id, task_id)
        _authorize_plan_command(plan, 0)
        response = validated_executor(
            plan_id=req.plan_id,
            plan_version=req.plan_version,
            steps=plan.get("steps") or plan.get("execution_plan") or [],
            commands=plan["commands"],
            df=df,
            conversation_history=req.conversation_history,
            context=req.context,
            request_id=request_id,
            output_frames=output_frames,
        )
        result_plan = response.plan
        response.plan = {
            **plan,
            "execution_mode": "act",
            "execution_result_plan": result_plan,
        }
        response.workflow_id = req.plan_id
        if _task_cancel_requested(task_id):
            return _cancelled_response(plan, request_id, task_id)
        return response

    try:
        graph = ExecutionGraphCompiler.compile(plan["commands"], capability_registry)
    except (TypeError, ValueError) as exc:
        return CanonicalQueryResponse(
            request_id=request_id,
            status="FAILED",
            decision="failed",
            phase="PLAN_VALIDATION",
            plan=plan,
            error=QueryErrorDetail(
                code="INTENT_PLAN_INVALID",
                message=str(exc),
                phase="PLAN_VALIDATION",
                request_id=request_id,
            ),
        )

    current = df.copy(deep=True) if df is not None else None
    final_response: Optional[CanonicalQueryResponse] = None
    execution_steps: List[Dict[str, Any]] = []
    for index, node in enumerate(graph.nodes):
        if _task_cancel_requested(task_id):
            return _cancelled_response(plan, request_id, task_id)
        _authorize_plan_command(plan, index)
        command = {"tool": node.tool, "arguments": node.arguments}
        profile = DatasetProfiler.profile(current) if current is not None else None
        step_frames: List[pd.DataFrame] = []
        response = QueryOrchestrator._process_intent(
            stored_query,
            current,
            command,
            profile,
            req.conversation_history,
            req.context,
            request_id,
            time.time(),
            step_frames,
        )
        if _task_cancel_requested(task_id):
            return _cancelled_response(plan, request_id, task_id)
        execution_steps.append({
            "step_number": index + 1,
            "tool": node.tool,
            "arguments": node.arguments,
            "status": response.status,
        })
        if str(response.status).upper() != "SUCCEEDED":
            response.plan = {**plan, "execution_mode": "act", "execution_steps": execution_steps}
            response.workflow_id = req.plan_id
            return response
        final_response = response
        if step_frames:
            current = step_frames[-1].copy(deep=True)
            if index == len(graph.nodes) - 1:
                output_frames.append(current)
        elif index < len(graph.nodes) - 1:
            return CanonicalQueryResponse(
                request_id=request_id,
                status="FAILED",
                decision="failed",
                phase="EXECUTING",
                plan={**plan, "execution_mode": "act", "execution_steps": execution_steps},
                error=QueryErrorDetail(
                    code="MISSING_INTERMEDIATE_DATAFRAME",
                    message=f"Stored plan step {index + 1} cannot supply the next step.",
                    phase="EXECUTING",
                    request_id=request_id,
                ),
                workflow_id=req.plan_id,
            )

    if final_response is None:
        _stored_plan_error(request_id, "INTENT_PLAN_INVALID", "Stored plan contained no executable command.", 422)
    result_plan = final_response.plan
    final_response.plan = {
        **plan,
        "execution_mode": "act",
        "execution_steps": execution_steps,
        "execution_result_plan": result_plan,
    }
    final_response.workflow_id = req.plan_id
    return final_response

def _infer_artifact_type(art: Dict[str, Any], tool_name: Optional[str] = None) -> str:
    explicit = art.get("type")
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    if art.get("dataset_export") or (art.get("path") and (art.get("format") or art.get("sha256"))):
        return "dataset_export"
    code_val = art.get("code")
    if art.get("diff") or (isinstance(code_val, str) and ("--- " in code_val and "+++ " in code_val)):
        return "diff"
    if art.get("document_preview") is not None:
        return "document_preview"
    if art.get("web_search") is not None:
        return "web_search"
    if art.get("web_page") is not None:
        return "web_page"
    if art.get("python_result") is not None:
        return "python_result"
    if art.get("command_output") is not None:
        return "command_output"
    if art.get("mcp_result") is not None:
        return "mcp_result"
    if art.get("mcp_resource") is not None:
        return "mcp_resource"
    if art.get("system_info") is not None:
        return "system_info"
    if art.get("reconciliation_report") is not None:
        return "reconciliation_report"
    if art.get("html_sandbox") is not None:
        return "html_sandbox"
    if art.get("plotly_spec") or art.get("echarts_option") or art.get("plot_image"):
        return "chart"
    if art.get("report") is not None or art.get("report_url"):
        return "report"
    if art.get("receipt_id") and art.get("receipt_export") is not None:
        return "receipt"
    if art.get("sql") is not None:
        return "sql_result"
    if art.get("metrics") or art.get("extended_metrics") or art.get("confusion_matrix"):
        return "analysis"
    if art.get("table") is not None:
        return "table"
    if tool_name and str(tool_name).strip():
        return str(tool_name).strip()
    return "result"


def _enrich_artifact_dict(art: Dict[str, Any], *, tool_name: Optional[str] = None) -> Dict[str, Any]:
    from backend.core.display_bundle import build_display_bundle

    enriched = dict(art)
    inferred_type = _infer_artifact_type(enriched, tool_name)
    if not enriched.get("type") and inferred_type != "result":
        enriched["type"] = inferred_type
    if "display_bundle" not in enriched:
        bundle = build_display_bundle(
            enriched,
            artifact_type=inferred_type,
            title=str(enriched.get("title") or enriched.get("summary") or ""),
        )
        if bundle:
            enriched["display_bundle"] = bundle
    return enriched


def _enrich_artifacts_payload(artifacts_val: Any) -> Any:
    if isinstance(artifacts_val, list):
        return [
            _enrich_artifact_dict(item) if isinstance(item, dict) else item
            for item in artifacts_val
        ]
    if isinstance(artifacts_val, dict):
        return _enrich_artifact_dict(artifacts_val)
    return artifacts_val


@router.post("/chat", response_model=CanonicalQueryResponse)
@router.post("/query", response_model=CanonicalQueryResponse)
@router.post("/chat/query", response_model=CanonicalQueryResponse)
def chat_copilot(req: ChatRequest):
    """
    Primary Natural Language Query Endpoint for DataPilot OS.
    Returns canonical CanonicalQueryResponse object.
    Raises HTTPException with exact status code on failure.
    """
    request_id = req.request_id or f"req-{uuid.uuid4().hex[:8]}"
    t_req_start = time.time()
    exit_state: Dict[str, Any] = {"status": "UNKNOWN", "decision": None, "error_traced": False}

    with trace_scope(request_id):
        try:
            resp = _chat_copilot_body(req, request_id, exit_state)
            exit_state["status"] = str(getattr(resp, "status", "SUCCEEDED") or "SUCCEEDED")
            exit_state["decision"] = getattr(resp, "decision", None)
            return resp
        except HTTPException as http_exc:
            detail = http_exc.detail if isinstance(http_exc.detail, dict) else {}
            err_obj = detail.get("error") if isinstance(detail.get("error"), dict) else {}
            exit_state["status"] = str(
                detail.get("status")
                or ("NEEDS_CLARIFICATION" if http_exc.status_code == 422 else "FAILED")
            )
            exit_state["decision"] = detail.get("decision") or (
                "clarify" if exit_state["status"] == "NEEDS_CLARIFICATION" else "failed"
            )
            if not exit_state.get("error_traced"):
                err_msg = err_obj.get("message") or detail.get("message") or str(http_exc.detail)
                err_code = err_obj.get("code") or detail.get("code") or f"HTTP_{http_exc.status_code}"
                trace_event(
                    "api.error",
                    level=(logging.ERROR if http_exc.status_code >= 500 else logging.WARNING),
                    endpoint="/api/chat",
                    status=http_exc.status_code,
                    code=err_code,
                    exc=type(http_exc).__name__,
                    origin=resolve_origin(http_exc),
                    msg=err_msg,
                )
            raise
        except Exception as exc:
            exit_state["status"] = "FAILED"
            exit_state["decision"] = "failed"
            trace_event(
                "api.error",
                level=logging.ERROR,
                endpoint="/api/chat",
                status=500,
                exc=type(exc).__name__,
                origin=resolve_origin(exc),
                msg=str(exc),
            )
            raise
        finally:
            trace_event(
                "api.exit",
                endpoint="/api/chat",
                status=exit_state["status"],
                decision=exit_state["decision"],
                duration_ms=round((time.time() - t_req_start) * 1000.0, 2),
            )


def _chat_copilot_body(req: ChatRequest, request_id: str, exit_state: Dict[str, Any]) -> CanonicalQueryResponse:
    query_raw = req.query.strip() if req.query else ""
    query_raw, forced_plan_slash = _strip_plan_slash_command(query_raw)
    ctx_in = req.context if isinstance(req.context, dict) else {}
    trace_event(
        "api.enter",
        endpoint="/api/chat",
        mode="plan" if forced_plan_slash else req.mode.value,
        model=req.model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
        ds=req.dataset_id or ctx_in.get("dataset_id"),
        ds_mode=ctx_in.get("dataset_storage_mode"),
        ws=ctx_in.get("workspace_path"),
        query=sanitize_for_trace(query_raw, max_len=160),
    )

    if not query_raw:
        err_payload = CanonicalQueryResponse(
            request_id=request_id,
            status="FAILED",
            phase="PLANNING",
            plan=None,
            result=None,
            error=QueryErrorDetail(
                code="INVALID_QUERY",
                message="Query prompt cannot be empty.",
                phase="PLANNING",
                request_id=request_id
            )
        )
        raise HTTPException(status_code=400, detail=err_payload.model_dump())
    if forced_plan_slash:
        req = req.model_copy(update={"query": query_raw, "mode": WorkflowMode.PLAN})
    if req.mode == WorkflowMode.PLAN and req.plan_id:
        _stored_plan_error(request_id, "PLAN_MODE_CONFLICT", "plan_id is valid only when mode is act.", 422)

    # Bind this request to one dataset; never substitute another dataset on failure.
    df = None
    context = dict(req.context or {})
    screen_capture_path: Optional[str] = None
    screen_capture = context.get("screen_capture") if isinstance(context.get("screen_capture"), dict) else None
    if screen_capture and screen_capture.get("artifact_path"):
        capture_root = Path(os.getenv("DATAPILOT_CAPTURE_DIR", ".datapilot/screen-captures")).resolve()
        candidate = Path(str(screen_capture["artifact_path"])).resolve()
        try:
            contained = candidate.is_relative_to(capture_root)
        except AttributeError:
            contained = os.path.commonpath([str(candidate), str(capture_root)]) == str(capture_root)
        if not contained or candidate.suffix.lower() != ".png" or not candidate.is_file() or candidate.stat().st_size > 10 * 1024 * 1024:
            raise HTTPException(status_code=422, detail={"code": "SCREEN_CAPTURE_REJECTED", "message": "Screen capture reference is outside the trusted short-lived capture directory."})
        expected_hash = str(screen_capture.get("sha256") or "").lower()
        actual_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if not expected_hash or expected_hash != actual_hash:
            raise HTTPException(status_code=409, detail={"code": "SCREEN_CAPTURE_CHANGED", "message": "Screen capture integrity check failed."})
        from backend.intelligence.ollama_service import ollama_service
        if ollama_service.model_supports_vision(req.model):
            screen_capture_path = str(candidate)
        else:
            context["screen_capture"] = {**screen_capture, "model_can_inspect": False, "artifact_path": None}
    context_dataset_id = context.get("dataset_id")

    def dataset_error(code: str, message: str, http_status: int):
        payload = CanonicalQueryResponse(
            request_id=request_id, status="FAILED", phase="PLAN_VALIDATION",
            error=QueryErrorDetail(code=code, message=message,
                                   phase="PLAN_VALIDATION", request_id=request_id),
        )
        raise HTTPException(status_code=http_status, detail=payload.model_dump())

    resolved_id = None
    if df is None:
        if req.dataset_id and context_dataset_id and req.dataset_id != context_dataset_id:
            dataset_error("DATASET_CONTEXT_MISMATCH", "Selected dataset and query context disagree. Refresh the dataset selection.", 409)
        resolved_id = req.dataset_id or context_dataset_id
        try:
            if not resolved_id and dataset_registry:
                active_dataset = dataset_registry.get_active()
                if active_dataset is not None:
                    resolved_id = getattr(active_dataset, "dataset_id", None)
            if resolved_id:
                if dataset_registry is None:
                    dataset_error("DATASET_REGISTRY_UNAVAILABLE", "Dataset registry is unavailable.", 503)
                df = dataset_registry.acquire_dataframe(
                    resolved_id,
                    reason="interactive query execution",
                    mutable=True,
                )
                if df is None:
                    dataset_error("DATASET_NOT_AVAILABLE", "The selected dataset could not be loaded. Reconnect it before retrying.", 404)
                context["dataset_id"] = resolved_id
                entry = dataset_registry.get(resolved_id) if hasattr(dataset_registry, "get") else None
                if entry and getattr(entry, "name", None):
                    context["dataset_name"] = entry.name
                    df.attrs["name"] = entry.name
        except HTTPException:
            raise
        except Exception:
            logger.exception("[request_id=%s] DATASET_LOAD_FAILED", request_id)
            dataset_error("DATASET_LOAD_FAILED", "The selected dataset could not be read. Check the dataset connection.", 503)
    req = req.model_copy(update={"dataset_id": resolved_id, "context": context})

    # 2. Process via Canonical QueryOrchestrator
    routed_to_agent = False
    try:
        from backend.core.error_contract import map_status_to_http_code, sanitize_traceback
        from backend.ds_engine.dataset_profiler import DatasetProfiler

        dataset_hash = None
        if df is not None:
            try:
                dataset_hash = DatasetProfiler.compute_hash(df)
            except Exception:
                pass
        if dataset_hash:
            context["dataset_hash"] = dataset_hash
            req = req.model_copy(update={"context": context})

        model_version = req.model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")

        # Conversational-first & workspace/file-path routing: run through the
        # Autonomous ReAct CopilotReActAgent instead of falling back to legacy SQL/tabular planner.
        conv_fallback = False
        if not req.plan_id:
            is_workspace_query = False
            try:
                from backend.agent.coordinator import TaskDomain, unified_task_coordinator
                from backend.agent.copilot_agent import copilot_react_agent
                from backend.agent.copilot_tools import CopilotToolContext
                from backend.agent.permissions import workspace_registry

                raw_ws = context.get("workspace_path")
                resolved_workspace = (
                    raw_ws.strip()
                    if isinstance(raw_ws, str) and raw_ws.strip()
                    else workspace_registry.get_active_workspace()
                )
                effective_mode = "plan" if forced_plan_slash else req.mode.value
                explicit_copilot = bool(req.copilot_mode or context.get("copilot_mode"))
                if explicit_copilot:
                    should_route_agent = True
                    route_reason = "copilot_mode"
                else:
                    detected_domain = unified_task_coordinator.determine_domain(
                        query_raw,
                        dataset_id=resolved_id,
                        workspace_path=resolved_workspace,
                    )
                    is_dataset_meta_question = bool(
                        df is not None
                        and re.search(
                            r"\b(how many rows|how many records|row count|number of rows|how many columns|column names|what columns|what is this dataset about|describe this dataset)\b",
                            query_raw.lower(),
                        )
                    )
                    is_workspace_query = _is_workspace_or_file_query(
                        query_raw,
                        resolved_workspace=resolved_workspace,
                        has_workspace_domain=(detected_domain == TaskDomain.WORKSPACE),
                    )
                    is_general_calc_or_sys_query = bool(re.search(
                        r"\b(laptop|ram|cpu|disk|memory|storage|specs|system info|python|calculate|calc|compute|math|formula|equation|percent|percentage|compound|npv|irr|emi|cagr|roi|tax|gst|interest|pdf|xlsx|excel|parquet|mkdir)\b",
                        query_raw,
                        re.IGNORECASE,
                    ))
                    should_route_agent = (
                        detected_domain == TaskDomain.CONVERSATIONAL
                        or (is_dataset_meta_question and effective_mode == "act")
                        or (is_workspace_query and (effective_mode == "act" or forced_plan_slash))
                        or (is_general_calc_or_sys_query and (df is None or effective_mode == "act" or forced_plan_slash))
                    )
                    if detected_domain == TaskDomain.CONVERSATIONAL:
                        route_reason = "domain_conversational"
                    elif is_dataset_meta_question and effective_mode == "act":
                        route_reason = "dataset_meta_act"
                    elif is_workspace_query and (effective_mode == "act" or forced_plan_slash):
                        route_reason = "workspace_query"
                    else:
                        route_reason = "general_calc_or_sys"
                if should_route_agent:
                    trace_event("router.decision", path="CopilotReActAgent", reason=route_reason)
                    routed_to_agent = True
                    ctx_agent = CopilotToolContext(
                        mode=effective_mode,
                        dataset_id=resolved_id,
                        df=df,
                        dataset_name=context.get("dataset_name"),
                        workspace_root=resolved_workspace,
                        source_authorization={"token": req.source_authorization} if req.source_authorization else None,
                        session_id=request_id,
                        task_id=request_id,
                        context_references=list(req.context_references or []),
                        dataset_storage_mode=context.get("dataset_storage_mode"),
                    )
                    agent_res = copilot_react_agent.run(
                        query=query_raw,
                        ctx=ctx_agent,
                        history=req.conversation_history,
                        model=req.model,
                        task_id=request_id,
                    )
                    try:
                        from backend.agent.copilot_tools import trigger_pending_backend_restart
                        trigger_pending_backend_restart()
                    except Exception as restart_exc:
                        logger.warning("[request_id=%s] restart trigger failed: %s", request_id, restart_exc)
                    agent_status = str(agent_res.get("status") or "SUCCEEDED").upper()
                    if agent_res.get("decision") == "error" or agent_status == "FAILED":
                        raise HTTPException(
                            status_code=503,
                            detail=CanonicalQueryResponse(
                                request_id=request_id,
                                status="FAILED",
                                decision="failed",
                                phase="PLANNING",
                                error=QueryErrorDetail(
                                    code=agent_res.get("error_code") or "INTENT_PLANNER_UNAVAILABLE",
                                    message=agent_res.get("response") or agent_res.get("error") or "Copilot agent error.",
                                    phase="PLANNING",
                                    request_id=request_id,
                                ),
                            ).model_dump(),
                        )
                    decision_val = agent_res.get("decision") or "converse"
                    enriched_artifacts = _enrich_artifacts_payload(agent_res.get("artifacts") or [])
                    if agent_status == "AWAITING_APPROVAL":
                        return CanonicalQueryResponse(
                            request_id=request_id,
                            status="AWAITING_APPROVAL",
                            decision=decision_val,
                            phase="PLAN_VALIDATION",
                            response=agent_res.get("response") or "",
                            dataset_id=resolved_id,
                            dataset_name=context.get("dataset_name"),
                            row_count=int(len(df)) if df is not None else None,
                            column_count=int(len(df.columns)) if df is not None else None,
                            plan={
                                "execution_mode": effective_mode,
                                "primary_intent": "WORKSPACE_AGENT" if is_workspace_query else "COPILOT_AGENT",
                                "proposed_tool_calls": agent_res.get("proposed_tool_calls") or [],
                            },
                            result={
                                "response": agent_res.get("response") or "",
                                "answer": agent_res.get("response") or "",
                                "decision": decision_val,
                                "tool_calls": agent_res.get("tool_calls") or [],
                                "artifacts": enriched_artifacts,
                                "approval_required": agent_res.get("approval_required"),
                                "proposed_tool_calls": agent_res.get("proposed_tool_calls") or [],
                                "model_used": agent_res.get("model_used"),
                                "metrics": agent_res.get("metrics"),
                            },
                        )
                    if agent_status == "NEEDS_CLARIFICATION":
                        return CanonicalQueryResponse(
                            request_id=request_id,
                            status="NEEDS_CLARIFICATION",
                            decision="clarify",
                            phase="PLAN_VALIDATION",
                            clarification=agent_res.get("response") or "",
                            response=agent_res.get("response") or "",
                            dataset_id=resolved_id,
                            dataset_name=context.get("dataset_name"),
                            row_count=int(len(df)) if df is not None else None,
                            column_count=int(len(df.columns)) if df is not None else None,
                            result={
                                "response": agent_res.get("response") or "",
                                "answer": agent_res.get("response") or "",
                                "decision": "clarify",
                                "tool_calls": agent_res.get("tool_calls") or [],
                                "artifacts": enriched_artifacts,
                                "clarification": agent_res.get("clarification"),
                                "model_used": agent_res.get("model_used"),
                                "metrics": agent_res.get("metrics"),
                            },
                        )
                    return CanonicalQueryResponse(
                        request_id=request_id,
                        status="SUCCEEDED",
                        decision=decision_val,
                        phase="SUCCEEDED",
                        response=agent_res.get("response") or "",
                        dataset_id=resolved_id,
                        dataset_name=context.get("dataset_name"),
                        row_count=int(len(df)) if df is not None else None,
                        column_count=int(len(df.columns)) if df is not None else None,
                        result={
                            "response": agent_res.get("response") or "",
                            "answer": agent_res.get("response") or "",
                            "decision": decision_val,
                            "tool_calls": agent_res.get("tool_calls") or [],
                            "artifacts": enriched_artifacts,
                            "approval_required": agent_res.get("approval_required"),
                            "model_used": agent_res.get("model_used"),
                            "metrics": agent_res.get("metrics"),
                        },
                    )
            except HTTPException:
                raise
            except Exception as conv_err:
                if is_workspace_query or routed_to_agent:
                    agent_label = "Workspace" if is_workspace_query else "Conversational"
                    logger.error(
                        "[request_id=%s] %s Copilot agent failed: %s",
                        request_id,
                        agent_label,
                        conv_err,
                        exc_info=True,
                    )
                    raise HTTPException(
                        status_code=503,
                        detail=CanonicalQueryResponse(
                            request_id=request_id,
                            status="FAILED",
                            decision="failed",
                            phase="PLANNING",
                            error=QueryErrorDetail(
                                code="WORKSPACE_AGENT_UNAVAILABLE" if is_workspace_query else "CONVERSATIONAL_AGENT_UNAVAILABLE",
                                message=str(conv_err) or f"{agent_label} agent failed.",
                                phase="PLANNING",
                                request_id=request_id,
                            ),
                        ).model_dump(),
                    )
                conv_fallback = True
                logger.warning("[request_id=%s] Conversational Copilot bypass fell back to planner: %s", request_id, conv_err)

        if req.mode == WorkflowMode.PLAN:
            trace_event(
                "router.decision",
                path="QueryOrchestrator.plan",
                reason=("fallback_from_agent" if conv_fallback else "workflow_mode_plan"),
            )
            with request_context_scope(
                request_id=request_id,
                dataset_id=resolved_id,
                dataset_hash=dataset_hash,
                model_version=model_version,
            ):
                return _handle_plan_request(req, query_raw, df, request_id)

        output_frames: List[pd.DataFrame] = []
        with request_context_scope(
            request_id=request_id,
            dataset_id=resolved_id,
            dataset_hash=dataset_hash,
            model_version=model_version,
        ) as req_ctx:
            if req.plan_id:
                trace_event("router.decision", path="stored_plan", reason="plan_id_act")
                stored_plan, stored_query, is_durable = _load_stored_plan(req, resolved_id, dataset_hash, request_id)
                task_id = None
                lifecycle_context = None
                if is_durable:
                    try:
                        task_id = _begin_durable_task(stored_plan, request_id)
                    except ApprovalUnavailable as exc:
                        _stored_plan_error(request_id, "PLAN_APPROVAL_INVALID", str(exc), 422)
                    except InvestigationStoreError as exc:
                        _stored_plan_error(request_id, "TASK_STORE_UNAVAILABLE", str(exc), 503)
                    except Exception as exc:
                        from backend.agent.permissions import PermissionDeniedError
                        if isinstance(exc, PermissionDeniedError):
                            _stored_plan_error(request_id, "PLAN_APPROVAL_INVALID", exc.message, 422)
                        raise
                if task_id and stored_plan.get("investigation_lifecycle") and not _is_investigation_plan(stored_plan):
                    try:
                        lifecycle_context = _prepare_investigation_act(stored_plan, df, request_id, task_id)
                    except Exception as exc:
                        from backend.investigation.orchestrator import InvestigationPause

                        if isinstance(exc, InvestigationPause):
                            _finish_durable_task(
                                task_id,
                                request_id,
                                "succeeded",
                                {"response_status": "NEEDS_CLARIFICATION", "stage": exc.stage.value},
                            )
                            response = CanonicalQueryResponse(
                                request_id=request_id,
                                status="NEEDS_CLARIFICATION",
                                decision="clarify",
                                phase="PLAN_VALIDATION",
                                clarification=str(exc),
                                plan={**stored_plan, "task_id": task_id},
                                result={
                                    "investigation_id": stored_plan["plan_id"],
                                    "stage": exc.stage.value,
                                    "blockers": exc.blockers,
                                },
                                workflow_id=stored_plan["plan_id"],
                            )
                            return response
                        raise
                try:
                    response = _execute_stored_plan(
                        req, stored_plan, stored_query, df, request_id, output_frames, task_id
                    )
                except Exception as exc:
                    if task_id:
                        if _task_cancel_requested(task_id):
                            _mark_task_cancelled(task_id, request_id)
                        else:
                            _finish_durable_task(task_id, request_id, "failed", {"error": str(exc)})
                    raise
                if task_id:
                    _complete_investigation_act(
                        stored_plan, lifecycle_context, response, task_id, request_id
                    )
                    response_status = str(response.status).upper()
                    if response_status == "AWAITING_APPROVAL":
                        _finish_durable_task(
                            task_id,
                            request_id,
                            "succeeded",
                            {
                                "response_status": response.status,
                                "next_plan_version": (response.plan or {}).get("plan_version"),
                            },
                        )
                        response.plan = {**(response.plan or {}), "previous_task_id": task_id}
                        response.result = {**(response.result or {}), "previous_task_id": task_id}
                    else:
                        if response_status != "CANCELLED":
                            status = "succeeded" if response_status == "SUCCEEDED" else "failed"
                            _finish_durable_task(task_id, request_id, status, {"response_status": response.status})
                        response.plan = {**(response.plan or {}), "task_id": task_id}
                        response.result = {**(response.result or {}), "task_id": task_id}
            else:
                inline_plan = (req.context or {}).get("plan") if isinstance(req.context, dict) else None
                if (
                    inline_plan
                    and isinstance(inline_plan, dict)
                    and (getattr(req, "execution_mode", None) == "act" or req.mode == WorkflowMode.ACT)
                    and _is_investigation_plan(inline_plan)
                ):
                    trace_event("router.decision", path="investigation_campaign", reason="inline_investigation_plan")
                    response = _execute_investigation_campaign(
                        req, inline_plan, inline_plan.get("goal") or query_raw, df, request_id, f"task-{uuid.uuid4().hex[:8]}"
                    )
                else:
                    trace_event(
                        "router.decision",
                        path="QueryOrchestrator",
                        reason=("fallback_from_agent" if conv_fallback else "analytical_query"),
                    )
                    response = QueryOrchestrator.process_query(
                        query_raw=query_raw,
                        df=df,
                        conversation_history=req.conversation_history,
                        context=req.context,
                        request_id=request_id,
                        output_frames=output_frames,
                    )

            _persist_workflow(req, response, request_id)

            # 3. HTTP Status Code Mapping
            status_upper = (response.status or "").upper().strip()

            if status_upper == "SUCCEEDED" and output_frames and resolved_id and dataset_registry:
                manifest_op = (response.manifest or {}).get("operator", "")
                plan_family = (response.plan or {}).get("primary_intent", "")
                if manifest_op in ("data_cleaning", "feature_transformation") or plan_family in ("DATA_CLEANING", "FEATURE_ENGINEERING"):
                    dataset_registry.update_dataframe(resolved_id, output_frames[-1])
                    try:
                        from backend.persistence.provenance_store import provenance_store
                        plan = response.plan or {}
                        manifest = response.manifest or {}
                        cols_used = manifest.get("columns_used", []) or plan.get("required_columns", [])
                        method = (plan.get("arguments") or {}).get("method", manifest_op or plan_family)
                        dataset_name = context.get("dataset_name", "")
                        if not dataset_name and resolved_id:
                            ent = dataset_registry.get(resolved_id)
                            dataset_name = getattr(ent, "name", "") if ent else ""
                        provenance_store.record_event(
                            dataset_id=resolved_id,
                            dataset_name=dataset_name,
                            operation=str(method),
                            capability=manifest_op or plan_family,
                            affected_columns=cols_used,
                            parameters=(plan.get("arguments") or {}),
                            df_before=df,
                            df_after=output_frames[-1],
                            status="SUCCESS",
                            source={
                                "type": "NATURAL_LANGUAGE",
                                "query_id": request_id,
                                "query_raw": query_raw,
                                "plan_id": plan.get("plan_id"),
                                "intent_type": plan_family
                            },
                            finding=(response.result or {}).get("response") or (response.result or {}).get("answer") or "",
                            code=(response.result or {}).get("code") or "",
                        )
                    except Exception as prov_err:
                        logger.warning(f"Failed to record natural language provenance: {prov_err}")

            elif status_upper == "SUCCEEDED" and df is not None and resolved_id:
                manifest_op = (response.manifest or {}).get("operator", "")
                plan_family = (response.plan or {}).get("primary_intent", "")
                eda_ops = ("general_eda", "distribution_comparison", "correlation_analysis", "statistical_test")
                eda_families = ("GENERAL_EDA", "EDA", "DISTRIBUTION_COMPARISON", "CORRELATION_ANALYSIS", "STATISTICAL_TEST")
                if manifest_op in eda_ops or plan_family in eda_families:
                    try:
                        from backend.persistence.provenance_store import provenance_store
                        plan = response.plan or {}
                        manifest = response.manifest or {}
                        cols_used = manifest.get("columns_used", []) or plan.get("required_columns", [])
                        method = (plan.get("arguments") or {}).get("method", manifest_op or plan_family)
                        dataset_name = context.get("dataset_name", "")
                        if not dataset_name and resolved_id and dataset_registry:
                            ent = dataset_registry.get(resolved_id)
                            dataset_name = getattr(ent, "name", "") if ent else ""
                        provenance_store.record_event(
                            dataset_id=resolved_id,
                            dataset_name=dataset_name,
                            operation=str(method),
                            capability="EDA",
                            affected_columns=cols_used,
                            parameters=(plan.get("arguments") or {}),
                            df_before=df,
                            df_after=df,
                            status="SUCCESS",
                            source={
                                "type": "NATURAL_LANGUAGE",
                                "query_id": request_id,
                                "query_raw": query_raw,
                                "plan_id": plan.get("plan_id"),
                                "intent_type": plan_family
                            },
                            result_summary={
                                "operation": str(method),
                                "row_count": len(df),
                                "columns_analyzed": len(cols_used)
                            },
                            finding=(response.result or {}).get("response") or (response.result or {}).get("answer") or "",
                            code=(response.result or {}).get("code") or "",
                        )
                    except Exception as prov_err:
                        logger.warning(f"Failed to record natural language EDA provenance: {prov_err}")

            if status_upper in ("FAILED", "NEEDS_CLARIFICATION"):
                manifest_op = (response.manifest or {}).get("operator", "")
                plan_family = (response.plan or {}).get("primary_intent", "")
                eda_ops = ("general_eda", "distribution_comparison", "correlation_analysis", "statistical_test")
                eda_families = ("GENERAL_EDA", "EDA", "DISTRIBUTION_COMPARISON", "CORRELATION_ANALYSIS", "STATISTICAL_TEST")
                is_clean_trans = manifest_op in ("data_cleaning", "feature_transformation") or plan_family in ("DATA_CLEANING", "FEATURE_ENGINEERING")
                is_eda = manifest_op in eda_ops or plan_family in eda_families
                if df is not None and resolved_id and (is_clean_trans or is_eda):
                    try:
                        from backend.persistence.provenance_store import provenance_store
                        plan = response.plan or {}
                        err_code = getattr(response.error, "code", "") if not isinstance(response.error, dict) else (response.error or {}).get("code", "")
                        err_msg = getattr(response.error, "message", "") if not isinstance(response.error, dict) else (response.error or {}).get("message", "")
                        method = (plan.get("arguments") or {}).get("method", manifest_op or plan_family)
                        dataset_name = context.get("dataset_name", "")
                        if not dataset_name and resolved_id and dataset_registry:
                            ent = dataset_registry.get(resolved_id)
                            dataset_name = getattr(ent, "name", "") if ent else ""
                        provenance_store.record_event(
                            dataset_id=resolved_id,
                            dataset_name=dataset_name,
                            operation=str(method),
                            capability="EDA" if is_eda else (manifest_op or plan_family),
                            affected_columns=plan.get("required_columns", []),
                            parameters=(plan.get("arguments") or {}),
                            df_before=df,
                            df_after=None,
                            status="FAILED" if status_upper == "FAILED" else "NEEDS_CLARIFICATION",
                            source={
                                "type": "NATURAL_LANGUAGE",
                                "query_id": request_id,
                                "query_raw": query_raw,
                                "plan_id": plan.get("plan_id"),
                                "intent_type": plan_family
                            },
                            error={"error_code": err_code, "message": err_msg},
                        )
                    except Exception as prov_err:
                        logger.warning(f"Failed to record failed NL provenance: {prov_err}")

            if status_upper == "NEEDS_CLARIFICATION":
                logger.info(f"[request_id={request_id}] CHAT_ENDPOINT_CLARIFY | HTTP 422")
                raise HTTPException(status_code=422, detail=response.model_dump())

            if status_upper in ["UNSUPPORTED", "UNSAFE"]:
                logger.info(f"[request_id={request_id}] CHAT_ENDPOINT_{status_upper} | HTTP 400")
                raise HTTPException(status_code=400, detail=response.model_dump())

            if status_upper == "FAILED":
                err_code = ""
                if response.error:
                    err_code = getattr(response.error, "code", "") if not isinstance(response.error, dict) else response.error.get("code", "")

                status_code = map_status_to_http_code(status_upper, err_code)
                logger.warning(f"[request_id={request_id}] CHAT_ENDPOINT_FAILED | HTTP {status_code} | code={err_code}")
                raise HTTPException(status_code=status_code, detail=response.model_dump())

            if isinstance(response.result, dict) and "display_bundle" not in response.result:
                from backend.core.display_bundle import build_display_bundle

                res_bundle = build_display_bundle(
                    response.result,
                    artifact_type=_infer_artifact_type(response.result),
                    title=str((response.plan or {}).get("primary_intent") or ""),
                )
                if res_bundle:
                    response.result = {**response.result, "display_bundle": res_bundle}

            return response

    except HTTPException:
        raise
    except Exception as err:
        from backend.core.error_contract import sanitize_traceback
        logger.error(f"[request_id={request_id}] CHAT_ENDPOINT_UNHANDLED_ERROR: {err}", exc_info=True)
        exit_state["error_traced"] = True
        trace_event(
            "api.error",
            level=logging.ERROR,
            endpoint="/api/chat",
            status=500,
            code="INTERNAL_SERVER_ERROR",
            exc=type(err).__name__,
            origin=resolve_origin(err),
            msg=str(err),
        )
        safe_msg = sanitize_traceback(str(err))
        err_payload = CanonicalQueryResponse(
            request_id=request_id,
            status="FAILED",
            decision="failed",
            phase="EXECUTING",
            plan=None,
            analysis_spec=None,
            execution_graph=None,
            result=None,
            error=QueryErrorDetail(
                code="INTERNAL_SERVER_ERROR",
                error_code="INTERNAL_SERVER_ERROR",
                message=f"Analytical engine error: {safe_msg}",
                required_action="Review query parameters or check backend logs.",
                stage="EXECUTING",
                phase="EXECUTING",
                request_id=request_id
            )
        )
        raise HTTPException(status_code=500, detail=err_payload.model_dump())


@router.post("/chat/stream")
def chat_copilot_stream(req: ChatRequest):
    """Stream versioned execution lifecycle events, tokens, tool calls, and artifact references via SSE."""
    request_id = req.request_id or f"req-{uuid.uuid4().hex[:8]}"
    run_id = request_id
    t_stream_start = time.time()
    query_raw = req.query.strip() if req.query else ""
    query_raw, forced_plan_slash = _strip_plan_slash_command(query_raw)
    ctx_in = req.context if isinstance(req.context, dict) else {}

    with trace_scope(request_id):
        trace_event(
            "api.enter",
            endpoint="/api/chat/stream",
            mode="plan" if forced_plan_slash else req.mode.value,
            model=req.model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
            ds=req.dataset_id or ctx_in.get("dataset_id"),
            ds_mode=ctx_in.get("dataset_storage_mode"),
            ws=ctx_in.get("workspace_path"),
            query=sanitize_for_trace(query_raw, max_len=160),
        )
        try:
            if not query_raw:
                raise HTTPException(status_code=400, detail={"code": "INVALID_QUERY", "message": "Query prompt cannot be empty."})

            context = dict(req.context or {})
            screen_capture_path: Optional[str] = None
            screen_capture = context.get("screen_capture") if isinstance(context.get("screen_capture"), dict) else None
            if screen_capture and screen_capture.get("artifact_path"):
                capture_root = Path(os.getenv("DATAPILOT_CAPTURE_DIR", ".datapilot/screen-captures")).resolve()
                candidate = Path(str(screen_capture["artifact_path"])).resolve()
                try:
                    contained = candidate.is_relative_to(capture_root)
                except AttributeError:
                    contained = os.path.commonpath([str(candidate), str(capture_root)]) == str(capture_root)
                if not contained or candidate.suffix.lower() != ".png" or not candidate.is_file() or candidate.stat().st_size > 10 * 1024 * 1024:
                    raise HTTPException(status_code=422, detail={"code": "SCREEN_CAPTURE_REJECTED", "message": "Screen capture reference is outside the trusted short-lived capture directory."})
                expected_hash = str(screen_capture.get("sha256") or "").lower()
                actual_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
                if not expected_hash or expected_hash != actual_hash:
                    raise HTTPException(status_code=409, detail={"code": "SCREEN_CAPTURE_CHANGED", "message": "Screen capture integrity check failed."})
                from backend.intelligence.ollama_service import ollama_service
                if ollama_service.model_supports_vision(req.model):
                    screen_capture_path = str(candidate)
                else:
                    context["screen_capture"] = {**screen_capture, "model_can_inspect": False, "artifact_path": None}
            resolved_id = req.dataset_id or context.get("dataset_id")
            df = None
            dataset_version = None
            if not resolved_id and dataset_registry:
                active = dataset_registry.get_active()
                if active is not None:
                    resolved_id = getattr(active, "dataset_id", None)
            if resolved_id and dataset_registry:
                entry = dataset_registry.get(resolved_id) if hasattr(dataset_registry, "get") else None
                handle = dataset_registry.get_handle(resolved_id) if hasattr(dataset_registry, "get_handle") else None
                if handle is not None:
                    from backend.ds_engine.streaming_engine import StreamingEngine
                    source_engine = StreamingEngine()
                    try:
                        df = source_engine.stream_projection(
                            handle.source_path,
                            columns=[name for name, _ in handle.schema],
                            limit=1000,
                        )
                        context["dataset_storage_mode"] = "source_backed"
                        context["source_operations"] = list(handle.supported_operations)
                    finally:
                        source_engine.close()
                else:
                    df = dataset_registry.acquire_dataframe(
                        resolved_id,
                        reason="Copilot run context",
                        mutable=False,
                    )
                if df is not None:
                    if entry:
                        if getattr(entry, "name", None):
                            context["dataset_name"] = entry.name
                        dataset_version = getattr(entry, "file_hash", None)

            from backend.agent.copilot_agent import (
                _consume_approval_proposal,
                _remember_approval_proposal,
                copilot_react_agent,
            )
            from backend.agent.copilot_tools import CopilotToolContext
            from backend.agent.permissions import workspace_registry
            from backend.core.run_events import dataset_version_manager, run_execution_manager

            raw_ws = context.get("workspace_path")
            resolved_workspace = (
                raw_ws.strip()
                if isinstance(raw_ws, str) and raw_ws.strip()
                else workspace_registry.get_active_workspace()
            )

            if resolved_id and df is not None and not context.get("dataset_storage_mode") == "source_backed":
                dataset_version_manager.ensure_baseline(resolved_id, df, dataset_name=context.get("dataset_name") or resolved_id)
                dataset_version = dataset_version_manager.get_history(resolved_id).get("active_version") or dataset_version

            approved_calls_to_run: Optional[List[Dict[str, Any]]] = None
            if forced_plan_slash:
                effective_mode = "plan"
            elif req.approval_id:
                apr_rec = run_execution_manager.get_approval(req.approval_id)
                apr_run_id = req.plan_id or (apr_rec.get("run_id") if apr_rec else run_id)
                ok_apr, err_code_apr, err_msg_apr = run_execution_manager.verify_and_consume_approval(
                    req.approval_id,
                    run_id=str(apr_run_id),
                    tool_calls=list(req.approved_tool_calls or []),
                    dataset_version=dataset_version,
                )
                if not ok_apr:
                    raise HTTPException(
                        status_code=409,
                        detail={"code": err_code_apr or "APPROVAL_INVALID", "message": err_msg_apr or "Approval validation failed."},
                    )
                stored_calls = apr_rec.get("proposed_tool_calls") if isinstance(apr_rec, dict) else None
                if not isinstance(stored_calls, list) or not stored_calls:
                    raise HTTPException(
                        status_code=409,
                        detail={"code": "APPROVAL_RECORD_INVALID", "message": "Approval has no server-stored tool proposal."},
                    )
                approved_calls_to_run = [dict(call) for call in stored_calls if isinstance(call, dict)]
                if len(approved_calls_to_run) != len(stored_calls):
                    raise HTTPException(
                        status_code=409,
                        detail={"code": "APPROVAL_RECORD_INVALID", "message": "Approval proposal is malformed."},
                    )
                _remember_approval_proposal(run_id, approved_calls_to_run)
                # User explicitly approved this run -> execute in Act mode
                effective_mode = "act"
            elif req.approved_tool_calls:
                candidate_calls = [dict(call) for call in req.approved_tool_calls if isinstance(call, dict)]
                if len(candidate_calls) != len(req.approved_tool_calls):
                    raise HTTPException(
                        status_code=409,
                        detail={"code": "APPROVAL_RECORD_INVALID", "message": "Approved tool calls payload is malformed."},
                    )
                approved_calls_to_run = candidate_calls
                if req.plan_id and str(req.plan_id) != str(run_id):
                    trusted_calls = _consume_approval_proposal(str(req.plan_id), approved_calls_to_run)
                    if trusted_calls is not None:
                        approved_calls_to_run = trusted_calls
                        _remember_approval_proposal(run_id, approved_calls_to_run)
                # User explicitly approved this run -> execute in Act mode
                effective_mode = "act"
            else:
                effective_mode = req.mode.value

            ctx_agent = CopilotToolContext(
                mode=effective_mode,
                dataset_id=resolved_id,
                df=df,
                dataset_name=context.get("dataset_name"),
                workspace_root=resolved_workspace,
                source_authorization={"token": req.source_authorization} if req.source_authorization else None,
                session_id=request_id,
                task_id=run_id,
                dataset_storage_mode=context.get("dataset_storage_mode"),
                context_references=list(req.context_references or []),
                screen_capture_path=screen_capture_path,
            )

            if req.resume_checkpoint is None:
                run_execution_manager.start_run(run_id, query=query_raw, mode=effective_mode, dataset_id=resolved_id)

            stream_reason = (
                "resume_checkpoint"
                if req.resume_checkpoint is not None
                else ("approved_tool_calls" if approved_calls_to_run else "streaming_copilot")
            )
            trace_event(
                "router.decision",
                path="CopilotReActAgent.stream",
                reason=stream_reason,
            )
        except HTTPException as http_exc:
            detail = http_exc.detail if isinstance(http_exc.detail, dict) else {}
            trace_event(
                "api.error",
                level=(logging.ERROR if http_exc.status_code >= 500 else logging.WARNING),
                endpoint="/api/chat/stream",
                status=http_exc.status_code,
                code=detail.get("code") or f"HTTP_{http_exc.status_code}",
                exc=type(http_exc).__name__,
                origin=resolve_origin(http_exc),
                msg=detail.get("message") or str(http_exc.detail),
            )
            trace_event(
                "api.exit",
                endpoint="/api/chat/stream",
                status="FAILED",
                decision="error",
                duration_ms=round((time.time() - t_stream_start) * 1000.0, 2),
            )
            raise
        except Exception as exc:
            trace_event(
                "api.error",
                level=logging.ERROR,
                endpoint="/api/chat/stream",
                status=500,
                exc=type(exc).__name__,
                origin=resolve_origin(exc),
                msg=str(exc),
            )
            trace_event(
                "api.exit",
                endpoint="/api/chat/stream",
                status="FAILED",
                decision="error",
                duration_ms=round((time.time() - t_stream_start) * 1000.0, 2),
            )
            raise

    def _sse_line(ev_name: str, data_obj: Dict[str, Any]) -> str:
        return f"event: {ev_name}\ndata: {json.dumps(data_obj, default=str, ensure_ascii=False)}\n\n"

    def _iter_stream_events():
        artifact_refs: List[Dict[str, Any]] = []
        step_id_by_call_id: Dict[str, str] = {}
        pending_steps_by_tool: Dict[str, List[str]] = {}
        last_completed_step_id: Optional[str] = None
        stream_status = "UNKNOWN"
        stream_decision: Optional[str] = None
        try:
            lifecycle_event = "run_resumed" if req.resume_checkpoint is not None else "run_started"
            started_evt = run_execution_manager.emit_event(
                run_id,
                lifecycle_event,
                status="running",
                payload={
                    "query": query_raw,
                    "mode": effective_mode,
                    "dataset_id": resolved_id,
                    "dataset_name": context.get("dataset_name"),
                    "dataset_version": dataset_version,
                    "workspace_path": resolved_workspace,
                },
                task_status="running",
            )
            yield _sse_line(lifecycle_event, started_evt)

            step_counter = 0
            plan_emitted = False
            step_args_by_id: Dict[str, Dict[str, Any]] = {}

            before_tool_dispatch = None
            after_tool_dispatch = None
            if req.resume_owner_id:
                before_tool_dispatch = lambda **kwargs: run_execution_manager.prepare_tool_dispatch(
                    run_id,
                    req.resume_owner_id,
                    **kwargs,
                )
                after_tool_dispatch = lambda **kwargs: run_execution_manager.commit_tool_outcome(
                    run_id,
                    req.resume_owner_id,
                    **kwargs,
                )

            for ev in copilot_react_agent.run_stream(
                query=query_raw,
                ctx=ctx_agent,
                history=req.conversation_history,
                model=req.model,
                approved_tool_calls=approved_calls_to_run,
                task_id=run_id,
                cancel_check=lambda: run_execution_manager.is_cancelled(run_id),
                pause_check=lambda: run_execution_manager.is_paused(run_id),
                resume_checkpoint=(req.resume_checkpoint or {}).get("agent_state"),
                export_resume_state=True,
                before_tool_dispatch=before_tool_dispatch,
                after_tool_dispatch=after_tool_dispatch,
            ):
                ev_type = ev.get("type", "message")

                if ev_type == "token":
                    tok_evt = {
                        "schema_version": "1.0",
                        "run_id": run_id,
                        "type": "token",
                        "event_type": "token",
                        "text": ev.get("text", ""),
                        "turn": ev.get("turn"),
                    }
                    yield _sse_line("token", tok_evt)
                    continue

                if ev_type == "thought_delta":
                    yield _sse_line("thought_delta", {
                        "schema_version": "1.0",
                        "run_id": run_id,
                        "type": "thought_delta",
                        "event_type": "thought_delta",
                        "delta": ev.get("delta", ""),
                        "turn": ev.get("turn"),
                    })
                    continue

                if ev_type == "focus_updated":
                    yield _sse_line("focus_updated", run_execution_manager.emit_event(
                        run_id,
                        "focus_updated",
                        status="running",
                        payload={"focus": ev.get("focus") or ""},
                    ))
                    continue

                if ev_type in {"tool_call", "tool_call_started"}:
                    if not plan_emitted:
                        plan_emitted = True
                        plan_evt = run_execution_manager.emit_event(
                            run_id,
                            "plan_created",
                            status="running",
                            payload={"mode": effective_mode, "initial_tool": ev.get("tool")},
                        )
                        yield _sse_line("plan_created", plan_evt)
                    step_counter += 1
                    step_id = f"step_{step_counter}"
                    tool_name = ev.get("tool") or ev.get("tool_id")
                    call_id = ev.get("id")
                    if call_id:
                        step_id_by_call_id[str(call_id)] = step_id
                    pending_steps_by_tool.setdefault(str(tool_name or ""), []).append(step_id)
                    step_args = dict(ev.get("arguments") or {}) if isinstance(ev.get("arguments"), dict) else {}
                    step_args_by_id[step_id] = step_args
                    yield _sse_line("step_started", run_execution_manager.emit_event(
                        run_id,
                        "step_started",
                        status="running",
                        step_id=step_id,
                        tool_id=tool_name,
                        payload={"arguments": step_args, "turn": ev.get("turn")},
                    ))
                    yield _sse_line("tool_call_started", run_execution_manager.emit_event(
                        run_id,
                        "tool_call_started",
                        status="running",
                        step_id=step_id,
                        tool_id=tool_name,
                        payload={"arguments": step_args, "turn": ev.get("turn")},
                    ))
                    continue

                if ev_type in {"tool_result", "tool_call_completed"}:
                    call_id = ev.get("id")
                    tool_name = ev.get("tool") or ev.get("tool_id")
                    tool_queue = pending_steps_by_tool.get(str(tool_name or ""))
                    step_id = (
                        (step_id_by_call_id.get(str(call_id)) if call_id else None)
                        or (tool_queue.pop(0) if tool_queue else None)
                        or f"step_{max(step_counter, 1)}"
                    )
                    last_completed_step_id = step_id
                    obs = ev.get("observation") if isinstance(ev.get("observation"), dict) else {}
                    ok_flag = bool(ev.get("ok", obs.get("ok", True)))
                    duration_ms = ev.get("latency_ms") if ev.get("latency_ms") is not None else ev.get("duration_ms")
                    row_count = obs.get("row_count") if obs.get("row_count") is not None else ev.get("row_count")
                    summary = obs.get("summary") or ev.get("output") or ""
                    step_args = step_args_by_id.get(step_id) or (ev.get("arguments") if isinstance(ev.get("arguments"), dict) else {})
                    if ok_flag:
                        yield _sse_line("tool_call_completed", run_execution_manager.emit_event(
                            run_id,
                            "tool_call_completed",
                            status="succeeded",
                            step_id=step_id,
                            tool_id=tool_name,
                            payload={
                                "ok": True,
                                "duration_ms": duration_ms,
                                "row_count": row_count,
                                "summary": summary,
                                "observation": obs,
                                "arguments": step_args,
                                "dataset_id": resolved_id,
                                "dataset_version": dataset_version,
                            },
                        ))
                    else:
                        err_msg = str(obs.get("error") or ev.get("error") or "Tool execution failed.")
                        err_code = obs.get("error_code") or ev.get("error_code") or "TOOL_FAILED"
                        run_execution_manager.record_failed_step(
                            run_id,
                            step_id,
                            tool_id=str(tool_name or ""),
                            arguments=step_args,
                            error=err_msg,
                            error_code=str(err_code) if err_code else None,
                            dataset_id=resolved_id,
                            dataset_version=dataset_version,
                        )
                        yield _sse_line("step_failed", run_execution_manager.emit_event(
                            run_id,
                            "step_failed",
                            status="failed",
                            step_id=step_id,
                            tool_id=tool_name,
                            payload={
                                "ok": False,
                                "error": err_msg,
                                "error_code": err_code,
                                "error_message": err_msg,
                                "duration_ms": duration_ms,
                                "arguments": step_args,
                                "dataset_id": resolved_id,
                                "dataset_version": dataset_version,
                            },
                        ))
                    continue

                if ev_type == "artifact":
                    call_id = ev.get("id")
                    step_id = (
                        step_id_by_call_id.get(str(call_id))
                        if call_id
                        else None
                    ) or last_completed_step_id or f"step_{max(step_counter, 1)}"
                    tool_name = ev.get("tool")
                    raw_arts = ev.get("artifacts") if ev.get("artifacts") is not None else ev.get("artifact")
                    if isinstance(raw_arts, dict):
                        raw_arts = [raw_arts]
                    elif not isinstance(raw_arts, list):
                        raw_arts = []
                    for art in raw_arts:
                        if not isinstance(art, dict):
                            continue
                        art_type = _infer_artifact_type(art, tool_name)
                        art_title = str(art.get("title") or art.get("summary") or f"{tool_name or 'analysis'} {art_type}")[:160]
                        meta = run_execution_manager.register_artifact(
                            run_id,
                            artifact_type=art_type,
                            title=art_title,
                            content=art,
                            dataset_id=resolved_id,
                            dataset_version=dataset_version,
                            status="created",
                        )
                        artifact_refs.append(meta)
                        yield _sse_line("artifact_created", run_execution_manager.emit_event(
                            run_id,
                            "artifact_created",
                            status="created",
                            step_id=step_id,
                            tool_id=tool_name,
                            artifact_id=meta["artifact_id"],
                            payload=meta,
                        ))
                    continue

                if ev_type == "steps_updated":
                    raw_steps = ev.get("steps")
                    steps_list = [
                        s.to_dict() if hasattr(s, "to_dict") else dict(s)
                        for s in raw_steps
                        if hasattr(s, "to_dict") or isinstance(s, dict)
                    ] if isinstance(raw_steps, (list, tuple)) else []
                    yield _sse_line("steps_updated", run_execution_manager.emit_event(
                        run_id,
                        "steps_updated",
                        status="running",
                        payload={"steps": steps_list},
                    ))
                    continue

                if ev_type in {"subagent_event", "subagent_started", "subagent_completed", "subagent_failed"}:
                    norm_status = str(ev.get("status") or "").strip().lower()
                    if ev_type in {"subagent_started", "subagent_completed", "subagent_failed"}:
                        sub_kind = ev_type
                    else:
                        candidate_kind = ev.get("subagent_event") or ev.get("worker_event") or ev.get("event_kind")
                        if candidate_kind:
                            sub_kind = str(candidate_kind)
                        elif norm_status in {"failed", "cancelled", "error"}:
                            sub_kind = "subagent_failed"
                        elif norm_status in {"completed", "succeeded", "awaiting_approval"}:
                            sub_kind = "subagent_completed"
                        else:
                            sub_kind = "subagent_started"
                    default_sub_status = (
                        "failed" if sub_kind == "subagent_failed"
                        else "completed" if sub_kind == "subagent_completed"
                        else "running"
                    )
                    sub_status = str(ev.get("status") or default_sub_status)
                    sub_payload: Dict[str, Any] = {
                        "worker_id": ev.get("worker_id"),
                        "role": ev.get("role"),
                        "objective": ev.get("objective"),
                        "summary": ev.get("summary"),
                        "latency_ms": ev.get("latency_ms"),
                        "error": str(ev["error"]) if ev.get("error") is not None else None,
                    }
                    for extra_key in ("error_code", "mode", "tool_calls_count", "artifacts_count"):
                        if ev.get(extra_key) is not None:
                            sub_payload[extra_key] = ev.get(extra_key)
                    yield _sse_line(sub_kind, run_execution_manager.emit_event(
                        run_id,
                        sub_kind,
                        status=sub_status,
                        step_id=ev.get("worker_id"),
                        payload=sub_payload,
                    ))
                    continue

                if ev_type in {"clarification", "clarification_required"}:
                    raw_candidates = ev.get("candidate_columns")
                    candidate_cols = list(raw_candidates) if isinstance(raw_candidates, (list, tuple)) else []
                    yield _sse_line("clarification_required", run_execution_manager.emit_event(
                        run_id,
                        "clarification_required",
                        status="awaiting_clarification",
                        payload={
                            "prompt": ev.get("prompt") if ev.get("prompt") is not None else ev.get("message"),
                            "candidate_columns": candidate_cols,
                            "slot_name": ev.get("slot_name"),
                        },
                        task_status="awaiting_clarification",
                    ))
                    continue

                if ev_type == "approval_required":
                    proposed = ev.get("proposed_tool_calls") or []
                    apr = run_execution_manager.create_pending_approval(
                        run_id,
                        proposed_tool_calls=proposed,
                        dataset_id=resolved_id,
                        dataset_version=dataset_version,
                        df=ctx_agent.df,
                    )
                    yield _sse_line("approval_required", run_execution_manager.emit_event(
                        run_id,
                        "approval_required",
                        status="awaiting_approval",
                        payload={
                            "approval_id": apr["approval_id"],
                            "plan_hash": apr["plan_hash"],
                            "dataset_version": apr["dataset_version"],
                            "expires_at": apr["expires_at"],
                            "impact_preview": apr["impact_preview"],
                            "proposed_tool_calls": proposed,
                            "message": ev.get("message") or "Approval required before executing mutating steps.",
                        },
                        task_status="awaiting_approval",
                    ))
                    continue

                if ev_type == "cancelled":
                    final_res = ev.get("result") or {}
                    stream_status = "CANCELLED"
                    stream_decision = "cancelled"
                    cancel_evt = run_execution_manager.emit_event(
                        run_id,
                        "run_cancelled",
                        status="cancelled",
                        payload={"message": ev.get("message") or "Execution cancelled by user.", "artifact_refs": artifact_refs},
                        task_status="cancelled",
                    )
                    yield _sse_line("run_cancelled", cancel_evt)
                    yield _sse_line("final", {**final_res, "type": "final", "run_id": run_id, "status": "CANCELLED", "decision": "cancelled", "artifact_refs": artifact_refs})
                    return

                if ev_type == "paused":
                    stream_status = "PAUSED"
                    stream_decision = "paused"
                    agent_checkpoint = ev.get("checkpoint") or {}
                    try:
                        from backend.agent.permissions import workspace_registry
                        policy_snapshot = {
                            "workspace": resolved_workspace,
                            "authorized": workspace_registry.get_authorized_workspaces(),
                            "policy": str(getattr(workspace_registry, "policy", "review")),
                        }
                    except Exception:
                        policy_snapshot = {"workspace": resolved_workspace, "authorized": [], "policy": "unknown"}
                    workspace_fingerprint = hashlib.sha256(
                        json.dumps(policy_snapshot, sort_keys=True, default=str).encode("utf-8")
                    ).hexdigest()
                    durable_checkpoint = run_execution_manager.save_resume_checkpoint(run_id, {
                        "query": query_raw,
                        "mode": effective_mode,
                        "model": req.model,
                        "history": list(req.conversation_history or []),
                        "context": context,
                        "context_references": list(req.context_references or []),
                        "dataset_id": resolved_id,
                        "dataset_version": dataset_version,
                        "workspace_path": resolved_workspace,
                        "workspace_fingerprint": workspace_fingerprint,
                        "agent_state": agent_checkpoint,
                    })
                    checkpoint = {
                        "turn": agent_checkpoint.get("next_turn"),
                        "executed_steps": len(agent_checkpoint.get("executed_tool_logs") or []),
                    }
                    pause_msg = ev.get("answer") or "Execution paused at safe checkpoint."
                    paused_evt = run_execution_manager.emit_event(
                        run_id,
                        "run_paused",
                        status="paused",
                        payload={
                            "message": pause_msg,
                            "answer": pause_msg,
                            "checkpoint": checkpoint,
                            "resume_checkpoint": durable_checkpoint,
                            "artifact_refs": artifact_refs,
                        },
                        task_status="paused",
                    )
                    yield _sse_line("run_paused", paused_evt)
                    yield _sse_line("final", {
                        "type": "final",
                        "run_id": run_id,
                        "status": "PAUSED",
                        "decision": "paused",
                        "answer": pause_msg,
                        "response": pause_msg,
                        "checkpoint": checkpoint,
                        "resume_checkpoint": durable_checkpoint,
                        "artifact_refs": artifact_refs,
                    })
                    return

                if ev_type == "error":
                    stream_status = "FAILED"
                    stream_decision = "error"
                    err_res = ev.get("result") or {}
                    err_msg = ev.get("error_message") or ev.get("message")
                    fail_evt = run_execution_manager.emit_event(
                        run_id,
                        "step_failed",
                        status="failed",
                        payload={"error_code": ev.get("error_code"), "error_message": err_msg},
                        task_status="failed",
                    )
                    yield _sse_line("step_failed", fail_evt)
                    final_err_payload = {
                        **err_res,
                        "type": "final",
                        "run_id": run_id,
                        "status": "FAILED",
                        "decision": "error",
                        "artifact_refs": artifact_refs,
                    }
                    if ev.get("error_code") and "error_code" not in final_err_payload:
                        final_err_payload["error_code"] = ev.get("error_code")
                    if err_msg and "error_message" not in final_err_payload:
                        final_err_payload["error_message"] = err_msg
                    yield _sse_line("final", final_err_payload)
                    return

                if ev_type == "final" or ("decision" in ev and "response" in ev):
                    final_obj = ev.get("result") if isinstance(ev.get("result"), dict) else ev
                    stream_status = str(final_obj.get("status") or "SUCCEEDED").upper()
                    stream_decision = final_obj.get("decision")
                    mutated_id = ctx_agent.mutated_dataset_id or final_obj.get("mutated_dataset_id")
                    ver_history = dataset_version_manager.get_history(mutated_id) if mutated_id else None
                    done_payload: Dict[str, Any] = {
                        "decision": final_obj.get("decision"),
                        "response": final_obj.get("response") or "",
                        "model_used": final_obj.get("model_used"),
                        "artifact_refs": artifact_refs,
                        "mutated_dataset_id": mutated_id,
                        "version_history": ver_history,
                    }
                    effect_summary = run_execution_manager.effect_summary(run_id)
                    done_payload["undo_available"] = effect_summary["undo_available"]
                    done_payload["undo_summary"] = effect_summary
                    if final_obj.get("verification_warning"):
                        done_payload["verification_warning"] = final_obj["verification_warning"]
                    terminal_task_status = (
                        "awaiting_approval"
                        if stream_status == "AWAITING_APPROVAL"
                        else (
                            "awaiting_clarification"
                            if stream_status == "NEEDS_CLARIFICATION"
                            else ("failed" if stream_status == "FAILED" else "succeeded")
                        )
                    )
                    done_evt = run_execution_manager.emit_event(
                        run_id,
                        "run_completed",
                        status=str(final_obj.get("status") or "SUCCEEDED").lower(),
                        payload=done_payload,
                        task_status=terminal_task_status,
                    )
                    yield _sse_line("run_completed", done_evt)
                    yield _sse_line("final", {
                        **final_obj,
                        "type": "final",
                        "run_id": run_id,
                        "artifact_refs": artifact_refs,
                        "mutated_dataset_id": mutated_id,
                        "version_history": ver_history,
                        "undo_available": effect_summary["undo_available"],
                        "undo_summary": effect_summary,
                    })
                    if req.resume_owner_id:
                        run_execution_manager.finish_resume(run_id, req.resume_owner_id, consumed=True)
                    return

            stream_status = "FAILED"
            stream_decision = "error"
            err_msg = "Copilot stream ended without a terminal event."
            trace_event(
                "api.error",
                level=logging.ERROR,
                endpoint="/api/chat/stream",
                status=500,
                code="STREAM_ERROR",
                origin=resolve_origin(target=_iter_stream_events),
                msg=err_msg,
            )
            fail_evt = run_execution_manager.emit_event(
                run_id,
                "step_failed",
                status="failed",
                payload={"error_code": "STREAM_ERROR", "error_message": err_msg},
                task_status="failed",
            )
            yield _sse_line("step_failed", fail_evt)
            yield _sse_line("final", {
                "type": "final",
                "run_id": run_id,
                "status": "FAILED",
                "decision": "error",
                "response": err_msg,
                "answer": err_msg,
                "error_code": "STREAM_ERROR",
                "error": err_msg,
                "error_message": err_msg,
                "artifact_refs": artifact_refs,
            })
        except Exception as exc:
            stream_status = "FAILED"
            stream_decision = "error"
            logger.error("[request_id=%s] CHAT_STREAM_ERROR: %s", request_id, exc, exc_info=True)
            trace_event(
                "api.error",
                level=logging.ERROR,
                endpoint="/api/chat/stream",
                status=500,
                code="STREAM_ERROR",
                exc=type(exc).__name__,
                origin=resolve_origin(exc),
                msg=str(exc),
            )
            err_msg = str(exc) or "Unexpected stream error."
            try:
                fail_evt = run_execution_manager.emit_event(
                    run_id,
                    "step_failed",
                    status="failed",
                    payload={"error_code": "STREAM_ERROR", "error_message": err_msg},
                    task_status="failed",
                )
            except Exception:
                fail_evt = {
                    "schema_version": "1.0",
                    "run_id": run_id,
                    "event_type": "step_failed",
                    "type": "step_failed",
                    "status": "failed",
                    "payload": {"error_code": "STREAM_ERROR", "error_message": err_msg},
                }
            yield _sse_line("step_failed", fail_evt)
            yield _sse_line("final", {
                "type": "final",
                "run_id": run_id,
                "status": "FAILED",
                "decision": "error",
                "response": err_msg,
                "answer": err_msg,
                "error_code": "STREAM_ERROR",
                "error": err_msg,
                "error_message": err_msg,
                "artifact_refs": artifact_refs,
            })
            if req.resume_owner_id:
                try:
                    run_execution_manager.finish_resume(run_id, req.resume_owner_id, consumed=False)
                except Exception as resume_exc:
                    logger.error("[request_id=%s] failed releasing resume ownership: %s", request_id, resume_exc)
        finally:
            try:
                from backend.agent.copilot_tools import trigger_pending_backend_restart
                trigger_pending_backend_restart()
            except Exception as restart_exc:
                logger.warning("[request_id=%s] restart trigger failed: %s", request_id, restart_exc)
            trace_event(
                "api.exit",
                endpoint="/api/chat/stream",
                status=stream_status,
                decision=stream_decision,
                duration_ms=round((time.time() - t_stream_start) * 1000.0, 2),
            )

    def _event_generator():
        it = _iter_stream_events()
        try:
            while True:
                with trace_scope(request_id):
                    chunk = next(it)
                yield chunk
        except StopIteration:
            return
        finally:
            with trace_scope(request_id):
                it.close()

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-DataPilot-Run-Id": run_id,
        },
    )


@router.get("/artifacts/{artifact_id}")
def get_registered_artifact(artifact_id: str):
    """Fetch full registered artifact metadata and content by artifact_id."""
    from backend.core.run_events import run_execution_manager

    artifact = run_execution_manager.get_artifact(artifact_id)
    found = artifact is not None
    trace_event(
        "artifact.fetch",
        req_id=(artifact.get("run_id") if isinstance(artifact, dict) else None),
        level=(logging.INFO if found else logging.WARNING),
        artifact_id=artifact_id,
        found=found,
    )
    if not found:
        raise HTTPException(status_code=404, detail={"code": "ARTIFACT_NOT_FOUND", "message": f"Artifact '{artifact_id}' not found."})
    return artifact


@router.post("/runs/{run_id}/cancel")
def cancel_copilot_run(run_id: str):
    """Request safe boundary cancellation for an active Copilot run."""
    from backend.core.run_events import run_execution_manager

    return run_execution_manager.request_cancel(run_id)


@router.post("/runs/{run_id}/pause")
def pause_copilot_run(run_id: str):
    """Request safe checkpoint pause for an active Copilot run."""
    from backend.core.run_events import run_execution_manager

    return run_execution_manager.request_pause(run_id)


class ResumeRunRequest(BaseModel):
    checkpoint_id: str
    expected_dataset_version: Optional[str] = None
    idempotency_key: str


@router.post("/runs/{run_id}/resume")
def resume_copilot_run(run_id: str, body: ResumeRunRequest):
    """Resume one durable safe-boundary checkpoint with single-executor ownership."""
    from backend.agent.permissions import workspace_registry
    from backend.core.run_events import run_execution_manager

    try:
        preview = run_execution_manager.load_resume_checkpoint(run_id, body.checkpoint_id)
        payload = preview["payload"]
        policy_snapshot = {
            "workspace": payload.get("workspace_path"),
            "authorized": workspace_registry.get_authorized_workspaces(),
            "policy": str(getattr(workspace_registry, "policy", "review")),
        }
        current_workspace_fingerprint = hashlib.sha256(
            json.dumps(policy_snapshot, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        claimed = run_execution_manager.claim_resume(
            run_id,
            checkpoint_id=body.checkpoint_id,
            idempotency_key=body.idempotency_key,
            expected_dataset_version=body.expected_dataset_version,
            expected_workspace_fingerprint=current_workspace_fingerprint,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail={"code": "CHECKPOINT_NOT_FOUND", "message": str(exc)}) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail={"code": "RESUME_CONFLICT", "message": str(exc)}) from exc

    payload = claimed["checkpoint"]["payload"]
    request = ChatRequest(
        query=str(payload.get("query") or "Continue the paused run."),
        dataset_id=payload.get("dataset_id"),
        conversation_history=list(payload.get("history") or []),
        context=dict(payload.get("context") or {}),
        request_id=run_id,
        execution_mode=str(payload.get("mode") or "act"),
        model=payload.get("model"),
        context_references=list(payload.get("context_references") or []),
        resume_checkpoint=payload,
        resume_owner_id=claimed["owner_id"],
    )
    return chat_copilot_stream(request)


class RetryStepRequest(BaseModel):
    step_id: str
    arguments: Optional[Dict[str, Any]] = None
    idempotency_key: Optional[str] = None
    dataset_version: Optional[str] = None


@router.post("/runs/{run_id}/retry-step")
def retry_copilot_step(run_id: str, body: RetryStepRequest):
    """Idempotently retry a failed Copilot tool step with optional edited parameters and version checks."""
    from backend.agent import copilot_tools
    from backend.agent.permissions import workspace_registry
    from backend.core.run_events import dataset_version_manager, run_execution_manager

    with run_execution_manager.get_step_retry_lock(run_id, body.step_id):
        prep = run_execution_manager.prepare_step_retry(
            run_id,
            body.step_id,
            edited_arguments=body.arguments,
            idempotency_key=body.idempotency_key,
            expected_dataset_version=body.dataset_version,
        )
        if not prep.get("ok"):
            raise HTTPException(
                status_code=int(prep.get("status_code") or 400),
                detail={"code": prep.get("code") or "RETRY_FAILED", "message": prep.get("error") or "Step retry failed."},
            )
        if prep.get("deduplicated"):
            return prep["cached_result"]

        tool_id = prep["tool_id"]
        merged_args = dict(prep.get("arguments") or {})
        ds_id = prep.get("dataset_id")
        ds_ver = prep.get("dataset_version")
        df_orig = None
        ds_name = None
        if ds_id and dataset_registry:
            raw_df = dataset_registry.acquire_dataframe(
                ds_id,
                reason="retrying a dataset mutation",
                mutable=True,
            )
            if raw_df is not None:
                df_orig = raw_df
            entry = dataset_registry.get(ds_id) if hasattr(dataset_registry, "get") else None
            if entry:
                ds_name = getattr(entry, "name", None)
        ws_path = run_execution_manager.get_run_workspace_path(run_id) or workspace_registry.get_active_workspace()

        run_execution_manager.emit_event(
            run_id,
            "step_started",
            status="running",
            step_id=body.step_id,
            tool_id=tool_id,
            payload={"arguments": merged_args, "retry": True},
        )
        exec_ctx: Dict[str, Any] = {
            "task_id": run_id,
            "df": df_orig,
            "dataset_id": ds_id,
            "dataset_name": ds_name or "active_dataset",
            "workspace_path": ws_path,
            "act_approved": True,
        }
        obs, artifacts = copilot_tools.validate_and_execute_copilot_tool(tool_id, merged_args, exec_ctx)
        ok_flag = bool(obs.get("ok"))

        mutated_id = None
        if ok_flag and isinstance(exec_ctx.get("df"), pd.DataFrame) and exec_ctx["df"] is not df_orig:
            target_ds_id = exec_ctx.get("dataset_id") or ds_id
            if target_ds_id and dataset_registry:
                dataset_registry.update_dataframe(target_ds_id, exec_ctx["df"])
                mutated_id = target_ds_id
                if df_orig is not None:
                    dataset_version_manager.record_mutation(
                        target_ds_id,
                        dataset_name=ds_name or target_ds_id,
                        df_before=df_orig,
                        df_after=exec_ctx["df"],
                        operation=tool_id,
                        parameters=merged_args,
                        columns=list(merged_args.get("columns") or []) if isinstance(merged_args.get("columns"), list) else [],
                        run_id=run_id,
                    )

        art_meta = None
        safe_art = {k: v for k, v in (artifacts or {}).items() if k != "updated_df" and v is not None}
        if safe_art:
            art_meta = run_execution_manager.register_artifact(
                run_id,
                artifact_type=_infer_artifact_type(safe_art, tool_id),
                title=str(safe_art.get("title") or safe_art.get("summary") or f"{tool_id} Retry Result")[:160],
                content=safe_art,
                dataset_id=ds_id,
                dataset_version=ds_ver,
                status="created",
            )

        if ok_flag:
            run_execution_manager.emit_event(
                run_id,
                "tool_call_completed",
                status="succeeded",
                step_id=body.step_id,
                tool_id=tool_id,
                payload={
                    "ok": True,
                    "duration_ms": obs.get("duration_ms"),
                    "row_count": obs.get("row_count"),
                    "summary": obs.get("summary") or "",
                    "arguments": merged_args,
                    "dataset_id": ds_id,
                    "dataset_version": ds_ver,
                    "retry": True,
                },
            )
        else:
            err_msg = str(obs.get("error") or "Retried step failed.")
            run_execution_manager.record_failed_step(
                run_id,
                body.step_id,
                tool_id=tool_id,
                arguments=merged_args,
                error=err_msg,
                error_code=obs.get("error_code"),
                dataset_id=ds_id,
                dataset_version=ds_ver,
            )
            run_execution_manager.emit_event(
                run_id,
                "step_failed",
                status="failed",
                step_id=body.step_id,
                tool_id=tool_id,
                payload={
                    "ok": False,
                    "error": err_msg,
                    "error_code": obs.get("error_code"),
                    "arguments": merged_args,
                    "dataset_id": ds_id,
                    "dataset_version": ds_ver,
                },
            )

        result_obj: Dict[str, Any] = dict(obs)
        if art_meta:
            result_obj["artifact_id"] = art_meta["artifact_id"]
            result_obj["artifacts"] = safe_art
        if mutated_id:
            result_obj["mutated_dataset_id"] = mutated_id

        resp_body: Dict[str, Any] = {
            "ok": ok_flag,
            "run_id": run_id,
            "step_id": body.step_id,
            "tool_id": tool_id,
            "deduplicated": False,
            "idempotency_key": prep["idempotency_key"],
            "dataset_version": ds_ver,
            "result": result_obj,
        }
        if ok_flag:
            run_execution_manager.record_step_retry_result(
                run_id,
                body.step_id,
                prep["idempotency_key"],
                tool_id=tool_id,
                arguments=merged_args,
                dataset_id=ds_id,
                dataset_version=ds_ver,
                response=resp_body,
            )
        return resp_body


class RejectApprovalRequest(BaseModel):
    approval_id: str
    reason: str = ""


@router.post("/runs/{run_id}/reject-approval")
def reject_copilot_approval(run_id: str, body: RejectApprovalRequest):
    """Explicitly reject a pending HITL approval token."""
    from backend.core.run_events import run_execution_manager

    rec = run_execution_manager.get_approval(body.approval_id)
    if rec and rec.get("run_id") != run_id:
        raise HTTPException(status_code=409, detail={"code": "APPROVAL_RUN_MISMATCH", "message": "Approval belongs to a different run."})
    return run_execution_manager.reject_approval(body.approval_id, reason=body.reason)


class ResignApprovalRequest(BaseModel):
    old_approval_id: str
    proposed_tool_calls: List[Dict[str, Any]]
    dataset_id: Optional[str] = None


@router.post("/runs/{run_id}/resign-approval")
def resign_copilot_approval(run_id: str, body: ResignApprovalRequest):
    """Invalidate an edited approval token and issue a freshly hashed bound approval."""
    from backend.core.run_events import dataset_version_manager, run_execution_manager

    old_rec = run_execution_manager.get_approval(body.old_approval_id)
    if old_rec and old_rec.get("run_id") != run_id:
        raise HTTPException(status_code=409, detail={"code": "APPROVAL_RUN_MISMATCH", "message": "Approval belongs to a different run."})
    if old_rec:
        run_execution_manager.reject_approval(body.old_approval_id, reason="re-signed")

    ds_id = body.dataset_id or (old_rec.get("dataset_id") if old_rec else None)
    df_curr = dataset_registry.get_dataframe(ds_id) if (ds_id and dataset_registry) else None
    ds_ver = None
    if ds_id:
        ds_ver = dataset_version_manager.get_history(ds_id).get("active_version")
        if not ds_ver and dataset_registry:
            entry = dataset_registry.get(ds_id)
            ds_ver = getattr(entry, "file_hash", None) if entry else None
    if not ds_ver and old_rec:
        ds_ver = old_rec.get("dataset_version")

    return run_execution_manager.create_pending_approval(
        run_id,
        proposed_tool_calls=list(body.proposed_tool_calls or []),
        dataset_id=ds_id,
        dataset_version=ds_ver,
        df=df_curr,
    )


@router.get("/runs/{run_id}/events")
def get_run_events(run_id: str, after_seq: int = 0):
    """Fetch persisted run events after sequence number for stream reconnection."""
    from backend.core.run_events import run_execution_manager

    return {"run_id": run_id, "events": run_execution_manager.list_events_after(run_id, after_seq=after_seq)}


@router.get("/runs/{run_id}/inspect")
def inspect_copilot_run(run_id: str):
    """Return full execution lineage, SQL/Python code, timings, and provenance for a run."""
    from backend.core.run_events import run_execution_manager

    data = run_execution_manager.inspect_run(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail={"code": "RUN_NOT_FOUND", "message": f"Run '{run_id}' not found."})
    return data


class FeedbackRequest(BaseModel):
    rating: str
    correction_note: str = ""
    model_used: str = ""
    schema_version: str = ""


@router.post("/runs/{run_id}/feedback")
def submit_run_feedback(run_id: str, body: FeedbackRequest):
    """Persist PII-redacted user feedback for a run."""
    from backend.core.run_events import run_execution_manager

    try:
        return run_execution_manager.record_feedback(
            run_id,
            rating=body.rating,
            correction_note=body.correction_note,
            model_used=body.model_used,
            schema_version=body.schema_version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_FEEDBACK", "message": str(exc)})


class CopilotUndoRequest(BaseModel):
    run_id: str


@router.post("/copilot/undo")
def undo_copilot_run(body: CopilotUndoRequest):
    """Undo only effects that the durable journal proves are reversible."""
    from backend.core.run_events import run_execution_manager

    result = run_execution_manager.undo_run_effects(body.run_id)
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail={"code": result.get("error_code", "UNDO_UNAVAILABLE"), "message": result.get("reason")})
    return result


@router.get("/copilot/context-catalog")
def get_copilot_context_catalog(dataset_id: Optional[str] = None, q: str = ""):
    """
    Return PII-safe metadata catalog for @dataset, @column, @file, @sheet autocomplete
    plus deterministic capability-grounded follow-up suggestions (no sample values exposed).
    """
    from pathlib import Path
    from backend.agent.permissions import workspace_registry
    from modules.capability_registry import capability_registry

    q_lower = str(q or "").strip().lower()
    datasets_out: List[Dict[str, Any]] = []
    columns_out: List[Dict[str, Any]] = []
    sheets_out: List[Dict[str, Any]] = []
    files_out: List[Dict[str, Any]] = []

    active_id = dataset_id
    if dataset_registry:
        if not active_id:
            active_entry = dataset_registry.get_active()
            active_id = getattr(active_entry, "dataset_id", None) if active_entry else None

        for entry in dataset_registry.list_all():
            d_id = getattr(entry, "dataset_id", None)
            d_name = getattr(entry, "name", None) or str(d_id)
            if q_lower and q_lower not in d_name.lower():
                pass
            datasets_out.append({
                "type": "dataset_reference",
                "dataset_id": d_id,
                "schema_version": getattr(entry, "file_hash", None) or "v1",
                "display_name": d_name,
                "row_count": getattr(entry, "row_count", None),
                "column_count": getattr(entry, "column_count", None),
                "is_active": d_id == active_id,
            })

    has_missing = False
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    datetime_cols: List[str] = []

    if active_id and dataset_registry:
        entry = dataset_registry.get(active_id)
        schema_ver = (getattr(entry, "file_hash", None) if entry else None) or "v1"
        df_active = dataset_registry.get_dataframe(active_id)
        if df_active is not None:
            for col in df_active.columns:
                col_str = str(col)
                dtype_str = str(df_active[col].dtype)
                is_null = bool(df_active[col].isna().any())
                if is_null:
                    has_missing = True
                if pd.api.types.is_numeric_dtype(df_active[col]):
                    numeric_cols.append(col_str)
                elif pd.api.types.is_datetime64_any_dtype(df_active[col]):
                    datetime_cols.append(col_str)
                else:
                    categorical_cols.append(col_str)
                columns_out.append({
                    "type": "column_reference",
                    "dataset_id": active_id,
                    "schema_version": schema_ver,
                    "column_id": col_str,
                    "display_name": col_str,
                    "dtype": dtype_str,
                    "nullable": is_null,
                })
        if entry and getattr(entry, "available_sheets", None):
            active_sheet = getattr(entry, "sheet_name", None)
            for sheet in entry.available_sheets:
                sheets_out.append({
                    "type": "sheet_reference",
                    "dataset_id": active_id,
                    "schema_version": schema_ver,
                    "sheet_name": str(sheet),
                    "display_name": str(sheet),
                    "is_active": str(sheet) == str(active_sheet),
                })

    skip_dirs = {".git", "node_modules", ".venv", "__pycache__", "dist", ".pytest_cache"}
    for ws_root in workspace_registry.get_authorized_workspaces():
        root_p = Path(ws_root)
        if not root_p.exists() or not root_p.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root_p):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".")]
            for fn in filenames:
                if len(files_out) >= 100:
                    break
                fp = Path(dirpath) / fn
                rel = str(fp.relative_to(root_p)).replace("\\", "/")
                files_out.append({
                    "type": "file_reference",
                    "file_id": rel,
                    "display_name": fn,
                    "relative_path": rel,
                    "extension": fp.suffix.lower(),
                })
            if len(files_out) >= 100:
                break

    # Capability-registry-grounded follow-up suggestions (no LLM guesswork)
    suggestions: List[Dict[str, Any]] = []
    if active_id and columns_out:
        if capability_registry.get_tool_spec("eda_data"):
            suggestions.append({
                "label": "Profile & Audit Dataset",
                "prompt": "Profile the active dataset and audit data quality",
                "capability": "eda_data",
            })
        if has_missing and capability_registry.get_tool_spec("diagnose_missingness"):
            suggestions.append({
                "label": "Diagnose Missingness (MCAR/MAR)",
                "prompt": "Diagnose missingness mechanism (MCAR vs MAR) on columns with nulls",
                "capability": "diagnose_missingness",
            })
        if len(numeric_cols) >= 2 and capability_registry.get_tool_spec("correlate_data"):
            suggestions.append({
                "label": "Numeric Correlations",
                "prompt": f"Check correlations among {numeric_cols[0]} and {numeric_cols[1]}",
                "capability": "correlate_data",
            })
        if datetime_cols and numeric_cols and capability_registry.get_tool_spec("forecast_data"):
            suggestions.append({
                "label": "Forecast Time Series",
                "prompt": f"Forecast {numeric_cols[0]} over {datetime_cols[0]}",
                "capability": "forecast_data",
            })
        if capability_registry.get_tool_spec("query_sql"):
            suggestions.append({
                "label": "Run SQL Summary",
                "prompt": "Run a SQL query to inspect row count and top summary metrics",
                "capability": "query_sql",
            })
    else:
        suggestions.append({
            "label": "List Connected Datasets",
            "prompt": "List all datasets currently connected",
            "capability": "list_datasets",
        })
        suggestions.append({
            "label": "Inspect Workspace",
            "prompt": "Inspect project structure in the authorized workspace",
            "capability": "inspect_project_structure",
        })

    if q_lower:
        datasets_out = [d for d in datasets_out if q_lower in d["display_name"].lower()]
        columns_out = [c for c in columns_out if q_lower in c["display_name"].lower()]
        sheets_out = [s for s in sheets_out if q_lower in s["display_name"].lower()]
        files_out = [f for f in files_out if q_lower in f["relative_path"].lower() or q_lower in f["display_name"].lower()]

    return {
        "active_dataset_id": active_id,
        "datasets": datasets_out,
        "columns": columns_out,
        "sheets": sheets_out,
        "files": files_out,
        "suggestions": suggestions,
    }


@router.get("/chat/file-preview")
def preview_workspace_file(
    path: str,
    line_start: int = 1,
    line_end: int = 200,
    approval_token: Optional[str] = Query(default=None),
):
    """Read-only workspace-contained file preview endpoint for Chat UX."""
    from backend.agent.execution_context import (
        ExternalToolSource,
        consume_pending_tool_approval,
        issue_pending_tool_approval,
        make_execution_context,
    )
    from backend.agent.registry import agent_tool_registry
    from backend.agent.permissions import workspace_registry

    raw_path = str(path or "").strip()
    if not raw_path or "\x00" in raw_path:
        raise HTTPException(
            status_code=400,
            detail={"code": "INVALID_PATH", "message": "A valid file path is required."},
        )
    if line_start < 1 or line_end < line_start:
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_LINE_RANGE", "message": "line_start must be >= 1 and line_end >= line_start."},
        )

    task_id = "file_preview"
    clean_approval_token = approval_token if isinstance(approval_token, str) and approval_token.strip() else None
    preview_args = {"path": raw_path, "line_start": line_start, "line_end": line_end}
    if clean_approval_token:
        validation = consume_pending_tool_approval(
            clean_approval_token,
            "read_file",
            preview_args,
            task_id,
        )
        if not validation.ok:
            return {
                "ok": False,
                "status": "APPROVAL_INVALID",
                "code": validation.code,
                "message": validation.message,
            }
        workspace_registry.register_approval_token(clean_approval_token)
    execution_context = make_execution_context(
        ExternalToolSource.FILE_PREVIEW,
        task_id,
        approval_token=clean_approval_token,
    )
    res = agent_tool_registry.dispatch(
        "read_file",
        preview_args,
        task_id,
        execution_context=execution_context,
    )
    if not res.success:
        err_code = res.error_code or "READ_ERROR"
        if err_code == "APPROVAL_REQUIRED":
            approval = issue_pending_tool_approval(
                "read_file",
                preview_args,
                task_id,
            )
            return {
                "ok": False,
                "status": "AWAITING_APPROVAL",
                "code": "APPROVAL_REQUIRED",
                "message": res.error or "File preview requires approval.",
                "approval_id": approval.token,
                "approval_token": approval.token,
                "proposed_tool_calls": [{
                    "id": "file-preview-read",
                    "name": "read_file",
                    "arguments": preview_args,
                    "side_effect_level": "read_only",
                    "destructive": False,
                    "policy": workspace_registry.get_policy().value,
                }],
                "approval_required": {
                    **res.metadata,
                    "approval_id": approval.token,
                    "approval_token": approval.token,
                    "expires_at": approval.expires_at,
                },
            }
        if err_code == "FILE_NOT_FOUND":
            raise HTTPException(status_code=404, detail={"code": err_code, "message": res.error or "File not found."})
        if err_code == "IS_A_DIRECTORY":
            raise HTTPException(status_code=400, detail={"code": err_code, "message": res.error or "Path is a directory."})
        raise HTTPException(status_code=403, detail={"code": err_code, "message": res.error or "File access denied."})

    meta = res.metadata if isinstance(res.metadata, dict) else {}
    total_lines = int(meta.get("total_lines") or 0)
    actual_start = int(meta.get("line_start") or line_start)
    actual_end = int(meta.get("line_end") or line_end)
    is_binary = bool(meta.get("is_binary", False))
    resolved_file_path = res.path or raw_path
    byte_truncated = False
    if not is_binary and resolved_file_path and os.path.isfile(resolved_file_path):
        try:
            byte_truncated = os.path.getsize(resolved_file_path) > 1048576
        except OSError:
            byte_truncated = False
    truncated = bool(
        byte_truncated or (not is_binary and total_lines > 0 and (actual_end < total_lines or actual_start > 1))
    )

    return {
        "ok": True,
        "path": resolved_file_path,
        "content": res.output if isinstance(res.output, str) else "",
        "total_lines": total_lines,
        "truncated": truncated,
        "line_start": actual_start,
        "line_end": actual_end,
        "is_binary": is_binary,
    }


_MAX_ARTIFACT_DOWNLOAD_BYTES = 100 * 1024 * 1024  # 100 MiB safety guard


@router.get("/chat/download-artifact-file")
def download_artifact_file(path: str = Query(...)):
    """Download an exported or workspace-contained artifact file safely (fail closed)."""
    from fastapi.responses import FileResponse
    from backend.agent import tools as agent_tools
    from backend.agent.permissions import (
        AgentAction,
        PermissionDeniedError,
        enforce_operation_permission,
        workspace_registry,
    )
    from backend.agent.security import SecurityContainmentError, is_path_contained, resolve_canonical_path

    raw_path = str(path or "").strip()
    if not raw_path or "\x00" in raw_path:
        raise HTTPException(
            status_code=403,
            detail={"code": "INVALID_PATH", "message": "A valid artifact file path is required."},
        )

    authorized_roots = workspace_registry.get_authorized_workspaces()
    if not authorized_roots:
        raise HTTPException(
            status_code=403,
            detail={"code": "NO_AUTHORIZED_WORKSPACE", "message": "No workspace directory has been authorized."},
        )

    active_ws = workspace_registry.get_active_workspace()
    try:
        target_path, canon_ws = agent_tools._resolve_workspace_scoped_path(raw_path, workspace_path=active_ws)
        decision = enforce_operation_permission(AgentAction.READ, target_path=target_path)
        resolved_path = decision.resolved_path
        agent_tools._assert_scoped_containment(resolved_path, canon_ws, raw_path)
        real_target = os.path.realpath(resolved_path)
        canon_real = resolve_canonical_path(real_target)
        if not any(is_path_contained(canon_real, root) for root in authorized_roots):
            raise PermissionDeniedError(
                code="PATH_NOT_AUTHORIZED",
                message="Artifact path is outside authorized workspace roots.",
                action=AgentAction.READ.value,
                path=canon_real,
            )
    except PermissionDeniedError as perm_err:
        raise HTTPException(status_code=403, detail={"code": perm_err.code, "message": perm_err.message})
    except SecurityContainmentError as sec_err:
        raise HTTPException(status_code=403, detail={"code": sec_err.code, "message": sec_err.message})

    if not os.path.exists(canon_real):
        raise HTTPException(status_code=404, detail={"code": "FILE_NOT_FOUND", "message": "Artifact file not found."})
    if os.path.isdir(canon_real) or not os.path.isfile(canon_real):
        raise HTTPException(status_code=403, detail={"code": "IS_A_DIRECTORY", "message": "Requested artifact path is not a regular file."})

    try:
        file_size = os.path.getsize(canon_real)
    except OSError as exc:
        raise HTTPException(status_code=403, detail={"code": "FILE_STAT_FAILED", "message": f"Cannot access artifact file: {exc}"})

    if file_size > _MAX_ARTIFACT_DOWNLOAD_BYTES:
        raise HTTPException(
            status_code=403,
            detail={
                "code": "FILE_TOO_LARGE",
                "message": f"Artifact file exceeds maximum download size ({_MAX_ARTIFACT_DOWNLOAD_BYTES} bytes).",
            },
        )

    raw_name = os.path.basename(canon_real) or "artifact.bin"
    safe_filename = re.sub(r"[^A-Za-z0-9._\- ]+", "_", raw_name).strip(" .") or "artifact.bin"
    return FileResponse(
        path=canon_real,
        media_type="application/octet-stream",
        filename=safe_filename,
        headers={
            "Content-Disposition": f'attachment; filename="{safe_filename}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


# ---------------------------------------------------------------------------
# Feature 6: Persistent Chat Threads & Reproducible Pipeline Export
# ---------------------------------------------------------------------------

class ChatThreadUpsertRequest(BaseModel):
    thread_id: str = Field(..., description="Unique thread identifier")
    title: str = Field(..., description="Non-empty conversation thread title")
    messages: List[Dict[str, Any]] = Field(..., description="Ordered chat messages list")
    dataset_id: Optional[str] = None
    dataset_name: Optional[str] = None
    workspace_path: Optional[str] = None
    model: Optional[str] = None

    @field_validator("thread_id", "title")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned or "\x00" in cleaned:
            raise ValueError("Must be a non-empty string without null bytes.")
        return cleaned


@router.get("/chat/threads")
def list_chat_threads(
    dataset_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
):
    """List persisted Copilot conversation thread summaries."""
    threads = chat_thread_store.list_threads(dataset_id=dataset_id, limit=limit)
    return {"threads": threads, "count": len(threads)}


@router.get("/chat/threads/{thread_id}")
def get_chat_thread(thread_id: str):
    """Load a persisted Copilot conversation thread including its messages."""
    thread = chat_thread_store.get_thread(thread_id)
    if thread is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "THREAD_NOT_FOUND", "message": f"Thread '{thread_id}' not found."},
        )
    return thread


@router.post("/chat/threads")
def save_chat_thread(body: ChatThreadUpsertRequest):
    """Persist or update a Copilot conversation thread."""
    try:
        saved = chat_thread_store.upsert_thread(
            thread_id=body.thread_id,
            title=body.title,
            messages=body.messages,
            dataset_id=body.dataset_id,
            dataset_name=body.dataset_name,
            workspace_path=body.workspace_path,
            model=body.model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_THREAD", "message": str(exc)})
    summary = {k: v for k, v in saved.items() if k != "messages"}
    return {"ok": True, "summary": summary, "thread": saved}


@router.delete("/chat/threads/{thread_id}")
def delete_chat_thread(thread_id: str):
    """Delete a persisted Copilot conversation thread."""
    deleted = chat_thread_store.delete_thread(thread_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail={"code": "THREAD_NOT_FOUND", "message": f"Thread '{thread_id}' not found."},
        )
    return {"ok": True, "deleted": True, "thread_id": thread_id.strip()}


_EXPORTABLE_PIPELINE_TOOLS = frozenset({
    "query_sql",
    "run_python",
    "generate_chart",
    "clean_nulls",
    "transform_features",
    "train_automl",
    "pivot_table",
    "join_datasets",
})

_SQL_START_RE = re.compile(
    r"^\s*(SELECT|WITH|SHOW|DESCRIBE|EXPLAIN|PRAGMA|SUMMARIZE)\b",
    re.IGNORECASE,
)


class ExportNotebookRequest(BaseModel):
    run_id: Optional[str] = None
    messages: Optional[List[Dict[str, Any]]] = None
    dataset_name: Optional[str] = None
    title: Optional[str] = None
    format: Literal["ipynb", "py"] = "ipynb"


def _strip_code_fences(raw: str) -> str:
    text = str(raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return text


def _format_sql_as_python(sql: str) -> str:
    sql_clean = _strip_code_fences(sql)
    if '"""' not in sql_clean and "\\" not in sql_clean and not sql_clean.endswith('"'):
        sql_literal = f'"""\n{sql_clean}\n"""'
    else:
        sql_literal = repr(sql_clean)
    return (
        "import duckdb\n"
        f"sql_query = {sql_literal}\n"
        'con = duckdb.connect(":memory:")\n'
        'if "df" in globals() and df is not None:\n'
        '    con.register("active_dataset", df)\n'
        "result_df = con.execute(sql_query).df()\n"
        "result_df.head(20)"
    )


def _ensure_python_snippet(raw_code: str, *, is_sql_hint: bool = False) -> Optional[str]:
    cleaned = _strip_code_fences(raw_code)
    if not cleaned:
        return None
    if is_sql_hint and _SQL_START_RE.match(cleaned):
        return _format_sql_as_python(cleaned)
    try:
        parsed = ast.parse(cleaned)
        if not parsed.body:
            return None
        return cleaned
    except SyntaxError:
        if _SQL_START_RE.match(cleaned):
            return _format_sql_as_python(cleaned)
        return None


def _parse_tool_arguments(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def _synthesize_tool_code(
    tool_name: str,
    args: Dict[str, Any],
    *,
    summary: str = "",
) -> Optional[str]:
    if tool_name == "query_sql":
        sql_text = args.get("query") or args.get("sql") or args.get("statement")
        if isinstance(sql_text, str) and sql_text.strip():
            return _format_sql_as_python(sql_text)
        return None

    if tool_name == "run_python":
        py_text = args.get("code") or args.get("script") or args.get("python")
        if isinstance(py_text, str) and py_text.strip():
            return _ensure_python_snippet(py_text)
        return None

    if tool_name == "generate_chart":
        x_col = args.get("x_field") or args.get("x")
        y_col = args.get("y_field") or args.get("y")
        chart_type = str(args.get("chart_type") or "bar").strip().lower()
        chart_title = args.get("title") or args.get("query") or summary or "Generated Chart"
        agg = str(args.get("aggregation") or "").strip().lower()
        if not any([x_col, y_col, args.get("chart_type"), args.get("title")]):
            return None
        fn_map = {
            "bar": "bar",
            "line": "line",
            "scatter": "scatter",
            "histogram": "histogram",
            "box": "box",
            "area": "area",
            "pie": "bar",
        }
        px_fn = fn_map.get(chart_type, "bar")
        lines = ["import plotly.express as px"]
        plot_df_var = "df"
        if x_col and not y_col and agg == "count":
            lines.append(
                f"chart_df = df.groupby({x_col!r}, dropna=False).size().reset_index(name='count')"
            )
            plot_df_var = "chart_df"
            y_col = "count"
        elif x_col and y_col and agg in {"sum", "mean", "count", "min", "max"}:
            lines.append(
                f"chart_df = df.groupby({x_col!r}, dropna=False)[{y_col!r}].agg({agg!r}).reset_index()"
            )
            plot_df_var = "chart_df"
        call_args = [plot_df_var]
        if x_col:
            call_args.append(f"x={x_col!r}")
        if y_col:
            call_args.append(f"y={y_col!r}")
        call_args.append(f"title={str(chart_title)!r}")
        lines.append(f"fig = px.{px_fn}({', '.join(call_args)})")
        lines.append("fig.show()")
        return "\n".join(lines)

    if tool_name == "clean_nulls":
        strategy = str(args.get("strategy") or "").strip().lower()
        cols = args.get("columns")
        fill_val = args.get("fill_value")
        if not strategy and not cols and fill_val is None:
            return None
        col_list = list(cols) if isinstance(cols, (list, tuple)) else ([cols] if cols else [])
        if strategy == "drop" or not strategy:
            if col_list:
                return f"df = df.dropna(subset={col_list!r})"
            return "df = df.dropna()"
        target_expr = f"df[{col_list!r}]" if col_list else "df"
        if strategy in {"mean", "median"}:
            return f"{target_expr} = {target_expr}.fillna({target_expr}.{strategy}(numeric_only=True))"
        if strategy == "mode":
            return f"{target_expr} = {target_expr}.fillna({target_expr}.mode().iloc[0])"
        val_expr = repr(fill_val if fill_val is not None else 0)
        return f"{target_expr} = {target_expr}.fillna({val_expr})"

    if tool_name == "transform_features":
        method = str(args.get("method") or "").strip().lower()
        cols = args.get("columns")
        col_list = list(cols) if isinstance(cols, (list, tuple)) else ([cols] if cols else [])
        if not method and not col_list:
            return None
        lines = ["import numpy as np"]
        if method == "log_transform" and col_list:
            for c in col_list:
                lines.append(f"df[{f'{c}_log'!r}] = np.log1p(df[{c!r}].clip(lower=0))")
            return "\n".join(lines)
        if method in {"standardize", "normalize_minmax"} and col_list:
            scaler_cls = "StandardScaler" if method == "standardize" else "MinMaxScaler"
            lines.append(f"from sklearn.preprocessing import {scaler_cls}")
            lines.append(f"df[{col_list!r}] = {scaler_cls}().fit_transform(df[{col_list!r}])")
            return "\n".join(lines)
        if method in {"create_lag", "create_rolling", "create_difference"} and col_list:
            win = int(args.get("window_size") or args.get("window") or args.get("lag_order") or 1)
            for c in col_list:
                if method == "create_lag":
                    lines.append(f"df[{f'{c}_lag_{win}'!r}] = df[{c!r}].shift({win})")
                elif method == "create_difference":
                    lines.append(f"df[{f'{c}_diff_{win}'!r}] = df[{c!r}].diff({win})")
                else:
                    agg_fn = str(args.get("aggregation") or "mean")
                    lines.append(f"df[{f'{c}_roll_{win}'!r}] = df[{c!r}].rolling({win}).{agg_fn}()")
            return "\n".join(lines)
        return f"# Feature transform ({method or 'custom'}) on columns={col_list!r}"

    if tool_name == "train_automl":
        target = args.get("target_column") or args.get("target")
        if not target:
            return None
        features = args.get("feature_columns") or args.get("features")
        task = str(args.get("task") or "auto").strip().lower()
        test_size = float(args.get("test_size") or 0.2)
        feat_expr = (
            repr(list(features))
            if isinstance(features, (list, tuple)) and features
            else f"[c for c in df.columns if c != {target!r}]"
        )
        is_reg = task == "regression"
        est_mod = "RandomForestRegressor" if is_reg else "RandomForestClassifier"
        return "\n".join([
            "from sklearn.model_selection import train_test_split",
            f"from sklearn.ensemble import {est_mod}",
            f"feature_cols = {feat_expr}",
            f"X = pd.get_dummies(df[feature_cols], drop_first=True).fillna(0)",
            f"y = df[{target!r}]",
            f"X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={test_size}, random_state=42)",
            f"model = {est_mod}(random_state=42)",
            "model.fit(X_train, y_train)",
            "score = model.score(X_test, y_test)",
            "print(f'Validation score: {score:.4f}')",
        ])

    if tool_name == "pivot_table":
        index = args.get("index")
        columns = args.get("columns")
        values = args.get("values")
        aggfunc = args.get("aggfunc") or "mean"
        if not any([index, columns, values]):
            return None
        kwargs = []
        if index is not None:
            kwargs.append(f"index={index!r}")
        if columns is not None:
            kwargs.append(f"columns={columns!r}")
        if values is not None:
            kwargs.append(f"values={values!r}")
        kwargs.append(f"aggfunc={aggfunc!r}")
        return f"pivot_df = pd.pivot_table(df, {', '.join(kwargs)})\npivot_df.head(20)"

    if tool_name == "join_datasets":
        on = args.get("on")
        left_on = args.get("left_on")
        right_on = args.get("right_on")
        right_ds = args.get("right_dataset") or args.get("right")
        how = str(args.get("how") or "inner")
        if not any([on, left_on, right_on, right_ds]):
            return None
        kwargs = [f"how={how!r}"]
        if on is not None:
            kwargs.append(f"on={on!r}")
        if left_on is not None:
            kwargs.append(f"left_on={left_on!r}")
        if right_on is not None:
            kwargs.append(f"right_on={right_on!r}")
        right_comment = f"# Right dataset: {right_ds}\n" if right_ds else ""
        return f"{right_comment}joined_df = pd.merge(df, right_df, {', '.join(kwargs)})\njoined_df.head(20)"

    return None


def _extract_steps_from_tool_entry(
    entry: Dict[str, Any],
    *,
    fallback_args: Optional[Dict[str, Any]] = None,
    fallback_markdown: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    status = str(entry.get("status") or "").strip().lower()
    if status in {"failed", "error", "cancelled"}:
        return None

    fn_obj = entry.get("function") if isinstance(entry.get("function"), dict) else {}
    tool_name = str(
        entry.get("tool")
        or entry.get("tool_id")
        or entry.get("name")
        or fn_obj.get("name")
        or ""
    ).strip()

    args: Dict[str, Any] = {}
    if fallback_args:
        args.update(fallback_args)
    for key in ("arguments", "args", "input", "parameters"):
        if key in entry and entry.get(key) is not None:
            args.update(_parse_tool_arguments(entry.get(key)))
    if fn_obj.get("arguments") is not None:
        args.update(_parse_tool_arguments(fn_obj.get("arguments")))

    summary = str(entry.get("summary") or "").strip()
    raw_code = entry.get("reproducible_code") or entry.get("code") or entry.get("actionCode")
    raw_sql = entry.get("sql")
    obs = entry.get("observation") if isinstance(entry.get("observation"), dict) else {}
    if not raw_code:
        raw_code = obs.get("reproducible_code") or obs.get("code")
    if not raw_sql:
        raw_sql = obs.get("sql")

    code_text: Optional[str] = None
    if isinstance(raw_code, str) and raw_code.strip():
        code_text = _ensure_python_snippet(raw_code, is_sql_hint=(tool_name == "query_sql"))
    elif isinstance(raw_sql, str) and raw_sql.strip():
        code_text = _format_sql_as_python(raw_sql)
    elif tool_name in _EXPORTABLE_PIPELINE_TOOLS:
        code_text = _synthesize_tool_code(tool_name, args, summary=summary)

    if not code_text:
        return None

    heading = tool_name or "pipeline_step"
    md_parts = [f"### {heading}"]
    if fallback_markdown:
        md_parts.append(fallback_markdown)
    if summary and summary != fallback_markdown:
        md_parts.append(summary)
    return {
        "tool": tool_name or None,
        "title": heading,
        "markdown": "\n\n".join(md_parts),
        "code": code_text,
    }


def _extract_reproducible_steps(
    *,
    run_id: Optional[str],
    messages: Optional[List[Dict[str, Any]]],
    dataset_name_hint: Optional[str],
) -> tuple[List[Dict[str, Any]], Optional[str], Optional[str]]:
    from backend.core.run_events import run_execution_manager

    extracted: List[Dict[str, Any]] = []
    seen_code: set[str] = set()
    resolved_ds_name = dataset_name_hint
    resolved_objective: Optional[str] = None

    def _push(step: Optional[Dict[str, Any]]) -> None:
        if not step or not step.get("code"):
            return
        norm = step["code"].strip()
        if not norm or norm in seen_code:
            return
        seen_code.add(norm)
        extracted.append(step)

    if run_id and str(run_id).strip():
        clean_run_id = str(run_id).strip()
        inspect_data = run_execution_manager.inspect_run(clean_run_id)
        if isinstance(inspect_data, dict):
            resolved_objective = inspect_data.get("objective") or resolved_objective
            ds_id = inspect_data.get("dataset_id")
            if not resolved_ds_name and ds_id and dataset_registry:
                ds_entry = dataset_registry.get(ds_id)
                if ds_entry and getattr(ds_entry, "name", None):
                    resolved_ds_name = ds_entry.name

            event_args_by_step: Dict[str, Dict[str, Any]] = {}
            event_args_by_tool: Dict[str, List[Dict[str, Any]]] = {}
            try:
                raw_events = run_execution_manager.list_events_after(clean_run_id, 0) or []
            except Exception as exc:
                logger.warning("export_notebook failed listing events for %s: %s", clean_run_id, exc)
                raw_events = []

            for ev in raw_events:
                if not isinstance(ev, dict):
                    continue
                raw_payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
                envelope = (
                    raw_payload
                    if isinstance(raw_payload.get("payload"), dict)
                    else ev
                )
                payload = envelope.get("payload") if isinstance(envelope.get("payload"), dict) else {}
                ev_type = ev.get("event_type") or ev.get("kind") or ev.get("type") or envelope.get("event_type")
                if ev_type not in {"tool_call_started", "tool_call_completed"}:
                    continue
                ev_step_id = envelope.get("step_id") or ev.get("step_id")
                ev_tool = str(envelope.get("tool_id") or envelope.get("tool") or ev.get("tool_id") or ev.get("tool") or "").strip()
                ev_args = _parse_tool_arguments(payload.get("arguments"))
                if ev_args:
                    if ev_step_id:
                        event_args_by_step[str(ev_step_id)] = ev_args
                    if ev_tool:
                        event_args_by_tool.setdefault(ev_tool, []).append(ev_args)

            raw_artifacts = [a for a in (inspect_data.get("artifacts") or []) if isinstance(a, dict)]
            art_by_sql: Dict[str, tuple[int, Dict[str, Any]]] = {}
            for idx, art in enumerate(raw_artifacts):
                art_sql = art.get("sql")
                if isinstance(art_sql, str) and art_sql.strip():
                    art_by_sql.setdefault(art_sql.strip(), (idx, art))
            consumed_art_indices: set[int] = set()

            for tc in inspect_data.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                tc_tool = str(tc.get("tool") or tc.get("tool_id") or "").strip()
                tc_step_id = str(tc.get("step_id") or "").strip()
                fb_args = event_args_by_step.get(tc_step_id) if tc_step_id else None
                if fb_args is None and tc_tool and event_args_by_tool.get(tc_tool):
                    fb_args = event_args_by_tool[tc_tool].pop(0)
                tc_entry = dict(tc)
                if tc_tool == "query_sql" and not tc_entry.get("code") and not tc_entry.get("reproducible_code"):
                    merged_args = {**(fb_args or {}), **_parse_tool_arguments(tc_entry.get("arguments"))}
                    sql_key = str(merged_args.get("query") or merged_args.get("sql") or tc_entry.get("sql") or "").strip()
                    if sql_key and sql_key in art_by_sql:
                        art_idx, matched_art = art_by_sql[sql_key]
                        if art_idx not in consumed_art_indices and matched_art.get("code"):
                            tc_entry["code"] = matched_art["code"]
                            consumed_art_indices.add(art_idx)
                _push(_extract_steps_from_tool_entry(tc_entry, fallback_args=fb_args))

            for idx, art in enumerate(raw_artifacts):
                if idx in consumed_art_indices:
                    continue
                raw_art_code = art.get("code") or art.get("reproducible_code")
                raw_art_sql = art.get("sql")
                art_title = str(art.get("title") or art.get("artifact_type") or "Artifact Step").strip()
                art_summary = str(art.get("summary") or "").strip()
                art_code: Optional[str] = None
                if isinstance(raw_art_code, str) and raw_art_code.strip():
                    art_code = _ensure_python_snippet(
                        raw_art_code,
                        is_sql_hint=(art.get("artifact_type") == "sql_result"),
                    )
                elif isinstance(raw_art_sql, str) and raw_art_sql.strip():
                    art_code = _format_sql_as_python(raw_art_sql)
                if art_code:
                    md = f"### {art_title}" + (f"\n\n{art_summary}" if art_summary else "")
                    _push({"tool": art.get("artifact_type"), "title": art_title, "markdown": md, "code": art_code})

    if isinstance(messages, list):
        last_user_prompt: Optional[str] = None
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role == "user":
                prompt_text = str(msg.get("content") or msg.get("text") or "").strip()
                if prompt_text:
                    last_user_prompt = prompt_text
                continue

            turn_prompt = last_user_prompt
            last_user_prompt = None

            msg_tool_calls = msg.get("toolCalls") if isinstance(msg.get("toolCalls"), list) else msg.get("tool_calls")
            if isinstance(msg_tool_calls, list):
                for tc in msg_tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    step = _extract_steps_from_tool_entry(tc, fallback_markdown=turn_prompt)
                    if step:
                        _push(step)
                        turn_prompt = None

            msg_sql = msg.get("sql")
            if isinstance(msg_sql, str) and msg_sql.strip():
                md = "### SQL Query" + (f"\n\n{turn_prompt}" if turn_prompt else "")
                _push({"tool": "query_sql", "title": "SQL Query", "markdown": md, "code": _format_sql_as_python(msg_sql)})
                turn_prompt = None

            msg_code = msg.get("actionCode") or msg.get("reproducible_code") or msg.get("code")
            if isinstance(msg_code, str) and msg_code.strip():
                py_block = _ensure_python_snippet(msg_code)
                if py_block:
                    md = "### Executed Code" + (f"\n\n{turn_prompt}" if turn_prompt else "")
                    _push({"tool": "run_python", "title": "Executed Code", "markdown": md, "code": py_block})
                    turn_prompt = None

            if isinstance(msg.get("artifacts"), list):
                for art in msg["artifacts"]:
                    if not isinstance(art, dict):
                        continue
                    raw_art_code = art.get("reproducible_code") or art.get("code")
                    raw_art_sql = art.get("sql")
                    art_code = (
                        _ensure_python_snippet(raw_art_code)
                        if isinstance(raw_art_code, str) and raw_art_code.strip()
                        else (_format_sql_as_python(raw_art_sql) if isinstance(raw_art_sql, str) and raw_art_sql.strip() else None)
                    )
                    if art_code:
                        art_title = str(art.get("title") or art.get("type") or "Artifact Step")
                        md = f"### {art_title}" + (f"\n\n{turn_prompt}" if turn_prompt else "")
                        _push({"tool": art.get("type"), "title": art_title, "markdown": md, "code": art_code})
                        turn_prompt = None

    return extracted, resolved_ds_name, resolved_objective


def _slugify_export_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", str(raw or "").lower()).strip("-")
    return (cleaned[:64].strip("-") or "datapilot-analysis")


def _to_nb_source(text: str) -> List[str]:
    return text.splitlines(keepends=True)


def _build_setup_code(dataset_name: Optional[str]) -> str:
    lines = ["import duckdb", "import pandas as pd"]
    if dataset_name:
        ext = os.path.splitext(dataset_name)[1].lower()
        loader_map = {
            ".csv": f"pd.read_csv({dataset_name!r})",
            ".parquet": f"pd.read_parquet({dataset_name!r})",
            ".xlsx": f"pd.read_excel({dataset_name!r})",
            ".xls": f"pd.read_excel({dataset_name!r})",
            ".json": f"pd.read_json({dataset_name!r})",
        }
        loader = loader_map.get(ext, f"pd.read_csv({dataset_name!r})")
        lines.append(f"DATASET_NAME = {dataset_name!r}")
        lines.append(f"# Update the path below if executing outside the original workspace")
        lines.append(f"df = {loader}")
        lines.append("active_dataset = df")
    return "\n".join(lines)


@router.post("/chat/export-notebook")
def export_reproducible_notebook(body: ExportNotebookRequest):
    """Export real executed run steps or chat code/SQL blocks as nbformat 4.5 .ipynb or .py."""
    steps, resolved_dataset_name, resolved_objective = _extract_reproducible_steps(
        run_id=body.run_id,
        messages=body.messages,
        dataset_name_hint=body.dataset_name,
    )
    if not steps:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "NO_EXPORTABLE_STEPS",
                "message": "No reproducible code, SQL queries, or tool execution steps were found to export.",
            },
        )

    resolved_title = (
        (body.title.strip() if isinstance(body.title, str) and body.title.strip() else None)
        or (str(resolved_objective).strip() if resolved_objective else None)
        or (f"DataPilot Analysis — {resolved_dataset_name}" if resolved_dataset_name else "DataPilot Reproducible Pipeline")
    )
    slug = _slugify_export_name(body.title or resolved_dataset_name or body.run_id or resolved_objective or "datapilot-analysis")
    exported_at = datetime.now(timezone.utc).isoformat()
    setup_code = _build_setup_code(resolved_dataset_name)

    header_lines = [f"# {resolved_title}", ""]
    if resolved_dataset_name:
        header_lines.append(f"- **Dataset:** `{resolved_dataset_name}`")
    if body.run_id:
        header_lines.append(f"- **Run ID:** `{body.run_id}`")
    header_lines.append(f"- **Exported At (UTC):** `{exported_at}`")
    header_lines.append(f"- **Reproducible Steps:** {len(steps)}")
    header_md = "\n".join(header_lines)

    if body.format == "py":
        script_sections = [
            f'"""\n{resolved_title}\nExported by DataPilot OS at {exported_at}\n"""',
            "# %% Setup",
            setup_code,
        ]
        for idx, step in enumerate(steps, start=1):
            script_sections.append(f"# %% Step {idx}: {step['title']}")
            script_sections.append(step["code"])
        script_text = "\n\n".join(script_sections) + "\n"
        return {
            "ok": True,
            "format": "py",
            "filename": f"{slug}.py",
            "step_count": len(steps),
            "script": script_text,
        }

    cells: List[Dict[str, Any]] = [
        {
            "id": f"cell-{uuid.uuid4().hex[:8]}",
            "cell_type": "markdown",
            "metadata": {},
            "source": _to_nb_source(header_md),
        },
        {
            "id": f"cell-{uuid.uuid4().hex[:8]}",
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _to_nb_source(setup_code),
        },
    ]
    for step in steps:
        cells.append({
            "id": f"cell-{uuid.uuid4().hex[:8]}",
            "cell_type": "markdown",
            "metadata": {},
            "source": _to_nb_source(step["markdown"]),
        })
        cells.append({
            "id": f"cell-{uuid.uuid4().hex[:8]}",
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _to_nb_source(step["code"]),
        })

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "datapilot": {
                "title": resolved_title,
                "dataset_name": resolved_dataset_name,
                "run_id": body.run_id,
                "exported_at": exported_at,
                "step_count": len(steps),
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return {
        "ok": True,
        "format": "ipynb",
        "filename": f"{slug}.ipynb",
        "step_count": len(steps),
        "notebook": notebook,
    }
