"""
DataPilot OS — Single Authoritative Chat & Query API Router.
Handles POST /api/chat and POST /api/query requests.
Returns canonical query response contracts with appropriate HTTP status codes:
- HTTP 503: Ollama / Intent Planner Unavailable
- HTTP 422: Plan Invalid / Column Resolution Error / Ambiguous Intent / Code Validation Error
- HTTP 500: Sandbox Execution Error / Result Validation Error
- HTTP 200: Query Succeeded
"""

import logging
import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
import pandas as pd
from typing import Dict, Any, Optional, List
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field, model_validator

from backend.core.request_context import request_context_scope
from backend.core.workflow_state import WorkflowMode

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


def _extract_folder_path(prompt: str) -> Optional[str]:
    """Detects if the prompt specifies a folder path for reconciliation."""
    clean_p = (prompt or "").strip()
    if not clean_p:
        return None

    # 1. Match explicit reconcile folder commands
    rec_pattern = re.compile(
        r'reconcile(?:\s+folder|\s+directory|\s+dir)?\s+[:=]?\s*["\']?([^"\'\r\n]+?)["\']?(?:\s*$)',
        re.IGNORECASE
    )
    m = rec_pattern.search(clean_p)
    if m:
        raw_path = m.group(1).strip().strip('"\'').strip()
        for cand in [raw_path, os.path.normpath(raw_path), os.path.abspath(raw_path)]:
            if os.path.isdir(cand):
                return os.path.normpath(cand)
        return raw_path

    # 2. Check if prompt itself is a directory path
    bare = clean_p.strip('"\'').strip()
    for cand in [bare, os.path.normpath(bare), os.path.abspath(bare)]:
        if os.path.isdir(cand):
            return os.path.normpath(cand)

    # 3. Match folder / directory keywords
    dir_pattern = re.compile(
        r'(?:in\s+folder|from\s+folder|folder|directory|dir)\s+[:=]?\s*["\']?([^"\'\r\n]+?)["\']?(?:\s|$)',
        re.IGNORECASE
    )
    m_dir = dir_pattern.search(clean_p)
    if m_dir:
        dir_cand = m_dir.group(1).strip().strip('"\'').strip()
        for cand in [dir_cand, os.path.normpath(dir_cand), os.path.abspath(dir_cand)]:
            if os.path.isdir(cand):
                return os.path.normpath(cand)

    return None


def _handle_folder_reconciliation(raw_folder: str, req: "ChatRequest", request_id: str) -> CanonicalQueryResponse:
    def dataset_error(code: str, message: str, http_status: int):
        payload = CanonicalQueryResponse(
            request_id=request_id,
            status="FAILED",
            phase="PLAN_VALIDATION",
            error=QueryErrorDetail(code=code, message=message,
                                   phase="PLAN_VALIDATION", request_id=request_id),
        )
        raise HTTPException(status_code=http_status, detail=payload.model_dump())

    clean_folder = raw_folder.strip().strip('"').strip("'").strip()
    if not clean_folder:
        dataset_error("INVALID_PATH", "Target folder path cannot be empty.", 400)

    if "\x00" in clean_folder:
        dataset_error("NULL_BYTE_DETECTED", "Target folder path contains invalid null byte characters.", 400)

    import urllib.parse
    while "%" in clean_folder:
        new_f = urllib.parse.unquote(clean_folder)
        if new_f == clean_folder:
            break
        clean_folder = new_f

    if "\x00" in clean_folder:
        dataset_error("NULL_BYTE_DETECTED", "Target folder path contains decoded null byte injection characters.", 400)

    from backend.api.workflow_routes import SENSITIVE_SYSTEM_PATHS
    norm_lower = os.path.normpath(clean_folder).lower().replace("\\", "/")
    if any(s in norm_lower for s in SENSITIVE_SYSTEM_PATHS):
        dataset_error("ACCESS_DENIED", "Access to system configuration and credential directories is strictly prohibited.", 400)

    target_dir = clean_folder
    if not os.path.exists(target_dir):
        for candidate in [
            os.path.normpath(clean_folder),
            os.path.join(os.getcwd(), clean_folder),
            os.path.abspath(clean_folder),
            os.path.expanduser(clean_folder)
        ]:
            if os.path.exists(candidate):
                target_dir = candidate
                break

    if not os.path.exists(target_dir):
        dataset_error("FOLDER_NOT_FOUND", f"Target folder does not exist: {clean_folder}", 404)

    if not os.path.isdir(target_dir):
        dataset_error("INVALID_DIRECTORY", f"Target path is not a directory: {clean_folder}", 400)

    try:
        from backend.workflows.folder_reconciler import CustomerFolderReconciler
        reconciler = CustomerFolderReconciler()
        master_df, result = reconciler.reconcile_folder(target_dir)
        try:
            from backend.api.workflow_routes import _cache_workflow
            _cache_workflow(result)
        except Exception:
            pass
    except ValueError as val_err:
        dataset_error("NO_TABULAR_FILES", str(val_err), 400)
    except Exception as recon_err:
        dataset_error("RECONCILIATION_FAILED", f"Folder reconciliation failed: {str(recon_err)}", 400)

    master_id = f"reconciled_{result.workflow_id}"
    if dataset_registry and master_df is not None and not master_df.empty:
        from backend.core.dataset_registry import DatasetEntry
        from backend.dataset_engine.profiler import DatasetProfiler

        entry = DatasetEntry(
            dataset_id=master_id,
            name=f"Reconciled_{os.path.basename(target_dir.rstrip(r'\/')) or target_dir}",
            file_path=result.master_dataset_path or target_dir,
            format="parquet",
            row_count=result.master_row_count,
            column_count=result.master_column_count,
            knowledge_model={
                "columns": result.schema_report.canonical_columns if result.schema_report else [],
                "row_count": result.master_row_count,
                "column_count": result.master_column_count,
            },
            loaded_at=result.execution_timestamp,
            file_hash=result.receipt_id or "",
            initial_df_hash=DatasetProfiler.compute_hash(master_df) if master_df is not None else None,
            is_mutated=False,
            is_source_native=True,
            source_storage="source_native",
        )
        dataset_registry.register(master_id, entry)
        dataset_registry._dataframes_cache[master_id] = master_df
        dataset_registry.set_active(master_id)

    response_text = f"Reconciled {result.files_processed} files in folder '{clean_folder}'. Master dataset created with {result.total_rows} rows."
    artifacts_dict = {
        "reports": [result.executive_summary],
        "manifest": result.reconciliation_manifest
    }

    summary = {
        "total_files": len(result.discovered_files),
        "files_ingested": len([r for r in result.ingest_results if r.status == "SUCCESS"]),
        "total_rows": result.total_rows,
        "total_columns": result.master_column_count,
        "master_dataset_path": result.master_dataset_path,
        "execution_timestamp": result.execution_timestamp,
    }
    schema_alignment = {
        "canonical_columns": result.schema_report.canonical_columns if result.schema_report else [],
        "synonym_mappings": [m.model_dump() for m in result.schema_report.synonym_mappings] if result.schema_report else [],
        "type_resolutions": [t.model_dump() for t in result.schema_report.type_resolutions] if result.schema_report else [],
        "missing_fields_by_file": result.schema_report.missing_fields_by_file if result.schema_report else {},
    }
    drift_analysis = result.drift_analysis.model_dump() if result.drift_analysis else {}

    res_payload = {
        "response": response_text,
        "message": response_text,
        "answer": response_text,
        "artifacts": artifacts_dict,
        "dataset_id": master_id,
        "workflow_id": result.workflow_id,
        "status": "SUCCEEDED",
        "folder_path": target_dir,
        "files_processed": result.files_processed,
        "total_rows": result.total_rows,
        "summary": summary,
        "schema_alignment": schema_alignment,
        "drift_analysis": drift_analysis,
        "receipt_id": result.receipt_id,
        "report_url": f"/api/workflows/reconcile-folder/{result.workflow_id}/report",
        "master_dataset_id": master_id,
        "row_count": result.master_row_count,
        "column_count": result.master_column_count,
    }

    response = CanonicalQueryResponse(
        request_id=request_id,
        status="SUCCEEDED",
        phase="SUCCEEDED",
        decision="execute",
        response=response_text,
        artifacts=artifacts_dict,
        dataset_id=master_id,
        dataset_name=f"Reconciled_{os.path.basename(target_dir.rstrip(r'\/')) or target_dir}",
        row_count=result.total_rows,
        column_count=result.master_column_count,
        workflow_id=result.workflow_id,
        plan={
            "primary_intent": "RECONCILE_FOLDER",
            "folder_path": target_dir,
            "workflow_id": result.workflow_id,
            "dataset_id": master_id,
        },
        result=res_payload
    )
    _persist_workflow(req, response, request_id)
    return response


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
    if envelope.get("domain") != "DATA_SCIENCE" or not dataset_id or not fingerprint:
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
        if tool and tool.category != ToolCategory.READ_ONLY:
            args["approval_token"] = plan["execution_approvals"][index]["approval_id"]
        result = agent_tool_registry.dispatch(tool_name, args, task_id)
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
    query_raw = req.query.strip() if req.query else ""
    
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
    if req.mode == WorkflowMode.PLAN and req.plan_id:
        _stored_plan_error(request_id, "PLAN_MODE_CONFLICT", "plan_id is valid only when mode is act.", 422)

    # Bind this request to one dataset; never substitute another dataset on failure.
    df = None
    context = dict(req.context or {})
    context_dataset_id = context.get("dataset_id")

    def dataset_error(code: str, message: str, http_status: int):
        payload = CanonicalQueryResponse(
            request_id=request_id, status="FAILED", phase="PLAN_VALIDATION",
            error=QueryErrorDetail(code=code, message=message,
                                   phase="PLAN_VALIDATION", request_id=request_id),
        )
        raise HTTPException(status_code=http_status, detail=payload.model_dump())

    # Planning must never connect paths, reconcile folders, or mutate datasets.
    detected_folder = _extract_folder_path(query_raw)
    if detected_folder and req.mode == WorkflowMode.ACT and not req.plan_id:
        return _handle_folder_reconciliation(detected_folder, req, request_id)

    # Check for direct local dataset path in query (supports both Plan and Act modes)
    from backend.api.datasets import extract_dataset_path, connect_local_dataset
    path_match = extract_dataset_path(query_raw) if not req.plan_id else None
    resolved_id = None

    if path_match:
        extracted_path, remaining_query = path_match
        if os.path.isdir(extracted_path) or os.path.isdir(os.path.normpath(extracted_path)):
            return _handle_folder_reconciliation(extracted_path, req, request_id)

        try:
            if not req.source_authorization:
                dataset_error(
                    "SOURCE_AUTHORIZATION_REQUIRED",
                    "Authorize the selected local source before connecting it through chat.",
                    403,
                )
            entry, df_loaded, connect_res = connect_local_dataset(
                extracted_path,
                source_authorization=req.source_authorization,
                require_authorization=True,
            )
            resolved_id = entry.dataset_id
            df = df_loaded.copy(deep=True)
            context["dataset_id"] = resolved_id
            context["dataset_name"] = entry.name
            df.attrs["name"] = entry.name

            clean_rem = remaining_query.strip(" .,:;!?-")
            is_connect_only = not clean_rem or clean_rem.lower() in {
                "connect", "load", "open", "read", "import", "connect this", "load this",
                "open this", "import this", "connect dataset", "load dataset", "open dataset",
                "connect this dataset", "load this dataset", "open this dataset"
            }
            if is_connect_only:
                res_payload = {
                    "message": f"Dataset '{entry.name}' successfully connected source-native.",
                    "response": f"Dataset '{entry.name}' successfully connected source-native ({entry.row_count} rows, {entry.column_count} columns).",
                    "answer": f"Dataset '{entry.name}' successfully connected source-native ({entry.row_count} rows, {entry.column_count} columns).",
                    "dataset_id": entry.dataset_id,
                    "dataset_name": entry.name,
                    "file_path": entry.file_path,
                    "row_count": entry.row_count,
                    "column_count": entry.column_count,
                    "is_source_native": entry.is_source_native,
                    "source_storage": entry.source_storage,
                    "columns": [c["name"] for c in connect_res.get("profile_summary", {}).get("columns", [])],
                    "profile_summary": connect_res.get("profile_summary"),
                }
                response = CanonicalQueryResponse(
                    request_id=request_id,
                    status="SUCCEEDED",
                    phase="SUCCEEDED",
                    response=res_payload["response"],
                    dataset_id=entry.dataset_id,
                    dataset_name=entry.name,
                    row_count=entry.row_count,
                    column_count=entry.column_count,
                    plan={
                        "primary_intent": "CONNECT_DATASET",
                        "file_path": entry.file_path,
                        "dataset_id": entry.dataset_id
                    },
                    result=res_payload
                )
                _persist_workflow(req, response, request_id)
                return response
            else:
                query_raw = clean_rem
        except HTTPException as http_exc:
            detail_obj = http_exc.detail if isinstance(http_exc.detail, dict) else {}
            code = detail_obj.get("error_code") or ("DATASET_NOT_FOUND" if http_exc.status_code == 404 else "DATASET_INVALID")
            msg = detail_obj.get("message") or str(http_exc.detail)
            dataset_error(code, msg, http_exc.status_code)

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
                df = dataset_registry.get_dataframe(resolved_id)
                if df is None:
                    dataset_error("DATASET_NOT_AVAILABLE", "The selected dataset could not be loaded. Reconnect it before retrying.", 404)
                # Operators receive a request-local frame, not the shared registry cache.
                df = df.copy(deep=True)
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

        model_version = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")

        if req.mode == WorkflowMode.PLAN:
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
                    response = _execute_investigation_campaign(
                        req, inline_plan, inline_plan.get("goal") or query_raw, df, request_id, f"task-{uuid.uuid4().hex[:8]}"
                    )
                else:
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

            return response

    except HTTPException:
        raise
    except Exception as err:
        from backend.core.error_contract import sanitize_traceback
        logger.error(f"[request_id={request_id}] CHAT_ENDPOINT_UNHANDLED_ERROR: {err}", exc_info=True)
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
