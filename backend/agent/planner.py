"""
DataPilot OS — Agent Task Planner & Intent Engine.
Translates natural language user tasks into structured, validated WorkspaceTaskPlans
using local Ollama models. Model output is strictly treated as an untrusted candidate proposal.
Fails cleanly with structured error envelopes without ungrounded regex fallbacks.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.agent.audit import agent_audit
from backend.agent.config import agent_config
from backend.agent.permissions import AgentAction, AgentPolicy, workspace_registry
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.agent.security import is_path_contained, redact_secrets, resolve_canonical_path

logger = logging.getLogger(__name__)

PROMPT_VERSION = agent_config.PROMPT_VERSION
SCHEMA_VERSION = agent_config.SCHEMA_VERSION


class _ValidToolsProxy(set):
    """Dynamic proxy for registered tools ensuring backward compatibility with sets."""
    def __contains__(self, item: object) -> bool:
        return agent_tool_registry.is_valid_tool(str(item))

    def __iter__(self):
        return iter(agent_tool_registry.get_valid_tool_names())

    def __len__(self):
        return len(agent_tool_registry.get_valid_tool_names())


# Registered valid tools dynamically backed by agent_tool_registry
VALID_TOOL_NAMES = _ValidToolsProxy()

def get_task_plan_schema() -> Dict[str, Any]:
    """Generates the task plan JSON schema dynamically constrained to registered tools."""
    valid_tools = list(agent_tool_registry.get_valid_tool_names())
    tool_prop: Dict[str, Any] = {"type": "string"}
    if valid_tools:
        tool_prop["enum"] = valid_tools

    return {
        "type": "object",
        "properties": {
            "objective": {"type": "string"},
            "is_ambiguous": {"type": "boolean"},
            "clarification_needed": {"type": "string"},
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "tool_name": tool_prop,
                        "arguments": {"type": "object"},
                        "explanation": {"type": "string"},
                    },
                    "required": ["tool_name", "arguments"],
                },
            },
            "verification_criteria": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["file_exists", "file_contains", "command_exit_zero"]},
                        "description": {"type": "string"},
                        "path": {"type": "string"},
                        "expected": {"type": "string"},
                        "command": {"type": "string"},
                    },
                    "required": ["type", "description"],
                },
            },
        },
        "required": ["objective", "steps"],
    }


def get_repair_plan_schema() -> Dict[str, Any]:
    """Generates the repair plan JSON schema dynamically constrained to registered tools."""
    valid_tools = list(agent_tool_registry.get_valid_tool_names())
    tool_prop: Dict[str, Any] = {"type": "string"}
    if valid_tools:
        tool_prop["enum"] = valid_tools

    return {
        "type": "object",
        "properties": {
            "repair_explanation": {"type": "string"},
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "tool_name": tool_prop,
                        "arguments": {"type": "object"},
                        "explanation": {"type": "string"},
                    },
                    "required": ["tool_name", "arguments"],
                },
            },
        },
        "required": ["repair_explanation", "steps"],
    }


# Backwards-compatible schema references
def get_next_action_schema() -> Dict[str, Any]:
    """Generates the JSON schema for next-action decisions in the adaptive agent loop."""
    valid_tools = list(agent_tool_registry.get_valid_tool_names())
    tool_prop: Dict[str, Any] = {"type": "string"}
    if valid_tools:
        tool_prop["enum"] = valid_tools

    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "action_type": {
                "type": "string",
                "enum": ["EXECUTE_TOOL", "TASK_COMPLETE", "NEEDS_CLARIFICATION"],
            },
            "tool_name": tool_prop,
            "arguments": {"type": "object"},
            "explanation": {"type": "string"},
            "final_summary": {"type": "string"},
            "clarification_needed": {"type": "string"},
            "verification_criteria": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["file_exists", "file_contains", "command_exit_zero"]},
                        "description": {"type": "string"},
                        "path": {"type": "string"},
                        "expected": {"type": "string"},
                        "command": {"type": "string"},
                    },
                    "required": ["type", "description"],
                },
            },
        },
        "required": ["thought", "action_type"],
    }


WORKSPACE_TASK_PLAN_SCHEMA: Dict[str, Any] = get_task_plan_schema()
REPAIR_PLAN_SCHEMA: Dict[str, Any] = get_repair_plan_schema()
NEXT_ACTION_SCHEMA: Dict[str, Any] = get_next_action_schema()


class TaskStep(BaseModel):
    step_id: str = Field(default_factory=lambda: f"step_{uuid.uuid4().hex[:6]}")
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    explanation: str = ""
    requires_approval: bool = False
    status: str = "PENDING"  # PENDING, AWAITING_APPROVAL, RUNNING, SUCCEEDED, FAILED, CANCELLED
    result: Optional[Any] = None
    proposed_diff: Optional[str] = None
    error: Optional[str] = None


class WorkspaceTaskPlan(BaseModel):
    task_id: str = Field(default_factory=lambda: f"task_{uuid.uuid4().hex[:8]}")
    trace_id: str = Field(default_factory=lambda: f"trace_{uuid.uuid4().hex[:12]}")
    objective: str
    workspace_path: str
    is_ambiguous: bool = False
    clarification_needed: Optional[str] = None
    steps: List[TaskStep] = Field(default_factory=list)
    verification_criteria: List[Dict[str, Any]] = Field(default_factory=list)
    status: str = "PLANNED"  # PLANNED, NEEDS_CLARIFICATION, AWAITING_APPROVAL, EXECUTING, COMPLETED, FAILED, CANCELLED
    error: Optional[str] = None
    summary: Dict[str, Any] = Field(default_factory=dict)


class PlannerError(Exception):
    def __init__(self, code: str, message: str, required_action: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.required_action = required_action


def _prepare_step_arguments(tool: str, raw_args: Any, active_ws: str) -> Dict[str, Any]:
    """Validates and prepares step arguments, populating default workspace and optimistic concurrency hashes.

    If the caller or model passes apply_file_patch:
    - If a valid 64-character SHA-256 hex string is present, normalize and preserve it.
    - If a placeholder (e.g. 'expected...', 'null') or missing hash is provided, attempt to obtain
      the trusted current SHA-256 from file metadata if the file exists within the workspace.
    - If no trusted hash is available, cleanly omit the optional field so no malformed placeholder reaches
      the trusted tool boundary.
    """
    args = dict(raw_args) if isinstance(raw_args, dict) else {}
    args = {k: v for k, v in args.items() if not str(k).startswith("<") and not str(k).startswith("//")}

    # Resolve relative file and directory paths against the active workspace
    ws_base = os.path.basename(active_ws.rstrip("/\\")) if active_ws else ""
    for p_key in ("path", "source_path", "target_path"):
        if p_key in args and isinstance(args[p_key], str) and args[p_key].strip():
            val = args[p_key].strip()
            if not os.path.isabs(val):
                if ws_base and (val == ws_base or val.startswith(f"{ws_base}/") or val.startswith(f"{ws_base}\\")):
                    val = val[len(ws_base):].lstrip("/\\")
                args[p_key] = os.path.normpath(os.path.join(active_ws, val))

    # Normalize workspace_path for tools that require or accept it
    if tool in ("inspect_project_structure", "trace_code_relationships", "search_files", "search_file_contents") or "workspace_path" in args:
        if tool == "inspect_project_structure" and "path" in args:
            p_val = args.pop("path")
            if not args.get("workspace_path"):
                args["workspace_path"] = p_val
        ws_arg = args.get("workspace_path")
        if not ws_arg or not str(ws_arg).strip() or str(ws_arg).strip() in (".", "./", ".\\"):
            args["workspace_path"] = active_ws
        elif isinstance(ws_arg, str):
            ws_str = ws_arg.strip()
            if not os.path.isabs(ws_str):
                if ws_base and (ws_str == ws_base or ws_str.rstrip("/\\") == ws_base):
                    args["workspace_path"] = active_ws
                elif ws_base and (ws_str.startswith(f"{ws_base}/") or ws_str.startswith(f"{ws_base}\\")):
                    sub = ws_str[len(ws_base):].lstrip("/\\")
                    args["workspace_path"] = os.path.normpath(os.path.join(active_ws, sub))
                else:
                    args["workspace_path"] = os.path.normpath(os.path.join(active_ws, ws_str))
            else:
                args["workspace_path"] = os.path.normpath(ws_str)

    # Fill default search query/pattern if omitted
    if tool == "search_files" and "pattern" not in args:
        args["pattern"] = "*"
    elif tool == "execute_command":
        if "path" in args:
            if not args.get("cwd"):
                args["cwd"] = args["path"]
            args.pop("path", None)
        if "workspace_path" in args:
            if not args.get("cwd"):
                args["cwd"] = args["workspace_path"]
            args.pop("workspace_path", None)
        cwd_arg = args.get("cwd")
        if not cwd_arg or not str(cwd_arg).strip() or str(cwd_arg).strip() in (".", "./", ".\\"):
            args["cwd"] = active_ws
        elif isinstance(cwd_arg, str):
            cwd_str = cwd_arg.strip()
            if not os.path.isabs(cwd_str):
                if ws_base and (cwd_str == ws_base or cwd_str.rstrip("/\\") == ws_base):
                    args["cwd"] = active_ws
                elif ws_base and (cwd_str.startswith(f"{ws_base}/") or cwd_str.startswith(f"{ws_base}\\")):
                    sub = cwd_str[len(ws_base):].lstrip("/\\")
                    args["cwd"] = os.path.normpath(os.path.join(active_ws, sub))
                else:
                    args["cwd"] = os.path.normpath(os.path.join(active_ws, cwd_str))
            else:
                args["cwd"] = os.path.normpath(cwd_str)

    # Concurrency control and patch normalization for apply_file_patch
    if tool == "apply_file_patch":
        target_path = args.get("path")
        # Handle structured patch dict or list if provided by model
        if "patch" in args and "new_content" not in args:
            patch_data = args.pop("patch")
            if target_path and os.path.exists(target_path):
                try:
                    with open(target_path, "r", encoding="utf-8") as f:
                        cur_text = f.read()
                    if isinstance(patch_data, list):
                        for item in patch_data:
                            if isinstance(item, dict):
                                f_txt = item.get("from")
                                t_txt = item.get("to")
                                if f_txt and t_txt is not None:
                                    if f_txt in cur_text:
                                        cur_text = cur_text.replace(f_txt, t_txt, 1)
                                    else:
                                        cur_text = cur_text.replace(f_txt.replace("\r\n", "\n"), t_txt.replace("\r\n", "\n"), 1)
                        args["new_content"] = cur_text
                    elif isinstance(patch_data, dict):
                        f_txt = patch_data.get("from")
                        t_txt = patch_data.get("to")
                        if f_txt and t_txt is not None:
                            if f_txt in cur_text:
                                cur_text = cur_text.replace(f_txt, t_txt, 1)
                            else:
                                cur_text = cur_text.replace(f_txt.replace("\r\n", "\n"), t_txt.replace("\r\n", "\n"), 1)
                            args["new_content"] = cur_text
                    elif isinstance(patch_data, str):
                        args["new_content"] = patch_data
                except Exception:
                    pass
        elif "patch" in args:
            args.pop("patch")

        raw_hash = args.get("expected_hash")
        is_valid_sha256 = isinstance(raw_hash, str) and bool(re.fullmatch(r"^[0-9a-fA-F]{64}$", raw_hash.strip()))

        if is_valid_sha256:
            args["expected_hash"] = raw_hash.strip().lower()
        else:
            # Query trusted metadata for existing file
            real_hash = None
            if target_path:
                try:
                    from backend.agent import tools
                    meta = tools.get_file_metadata(target_path)
                    if meta.success:
                        out = meta.output if isinstance(meta.output, dict) else (meta.metadata or {})
                        real_hash = out.get("sha256")
                except Exception:
                    pass
            if real_hash:
                args["expected_hash"] = real_hash
            else:
                args.pop("expected_hash", None)

    return args


def generate_task_plan(
    user_prompt: str,
    workspace_path: Optional[str] = None,
    context_files: Optional[List[str]] = None,
    model: Optional[str] = None,
) -> WorkspaceTaskPlan:
    """Uses the local Ollama model to synthesize a structured task plan.
    
    If the semantic model is unavailable or produces an invalid JSON schema,
    fails closed with a structured PlannerError. Does not fall back to regex parsing.
    """
    clean_prompt = user_prompt.strip()
    if not clean_prompt:
        raise PlannerError(
            code="EMPTY_PROMPT",
            message="User task prompt cannot be empty.",
            required_action="Provide a specific instruction or question for the workspace agent.",
        )

    # Resolve active workspace
    active_ws = workspace_path or workspace_registry.get_active_workspace()
    if not active_ws:
        authorized = workspace_registry.get_authorized_workspaces()
        if authorized:
            active_ws = authorized[0]
        else:
            raise PlannerError(
                code="NO_AUTHORIZED_WORKSPACE",
                message="No workspace directory has been authorized.",
                required_action="Select and authorize a workspace folder before planning agent tasks.",
            )

    try:
        from backend.intelligence.ollama_service import ollama_service, OllamaRequest, OllamaResponse
    except ImportError as ie:
        raise PlannerError(
            code="OLLAMA_SERVICE_UNAVAILABLE",
            message=f"Local Ollama service module could not be imported: {ie}",
            required_action="Ensure the local Ollama background service is running on http://localhost:11434.",
        ) from ie

    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        raise PlannerError(
            code=readiness.error_code or "OLLAMA_SERVICE_UNAVAILABLE",
            message=f"Ollama server is unavailable: {readiness.error_message}",
            required_action="Start Ollama locally ('ollama serve') and verify model availability.",
        )

    available_tools_spec = agent_tool_registry.format_system_prompt_tools()
    system_prompt = (
        f"You are the DataPilot OS Local Workspace Agent (prompt_version={PROMPT_VERSION}, schema_version={SCHEMA_VERSION}). "
        "Your task is to plan the necessary filesystem and command operations to fulfill the user's objective.\n"
        f"Active workspace: {os.path.basename(active_ws)}\n\n"
        f"Available Tools:\n{available_tools_spec}\n\n"
        "Tool Selection Rules:\n"
        "- When asked to inspect or explain project structure, manifests, or dependencies, use 'inspect_project_structure'.\n"
        "- When asked to find function/class definitions, callers, or code relationships, use 'trace_code_relationships'.\n"
        "- When asked to read or inspect file contents, use 'read_file'.\n"
        "- When asked to list directory contents, use 'list_directory'.\n"
        "- When asked to create, modify, or propose file changes and show diffs, use 'create_file' or 'apply_file_patch' and 'get_diff'.\n"
        "- When asked to read, inspect, profile, or analyze tabular data (.csv, .tsv, .parquet, .xlsx), use 'analyze_dataset'.\n"
        "- When asked to run tests or report test results, generate exactly ONE step: 'execute_command' with command 'pytest'. All command stdout and exit codes are captured automatically by the system. Do NOT generate multiple or repeated command steps or reporting steps.\n"
        "- NEVER invent or hallucinate tool names. Select tools ONLY from the Available Tools list.\n\n"
        "Formatting Rules:\n"
        "- 'arguments' must ONLY contain the exact parameters of the tool. Explanations must go into 'explanation'.\n"
        "- Path Rules: The active authorized workspace is managed automatically. Do NOT include 'workspace_path' or 'cwd' arguments in tool calls. ALWAYS use clean relative paths for 'path', 'source_path', and 'target_path' (e.g. 'safe_change.txt', 'src/calculator.py'). Never transcribe full absolute paths; relative paths are resolved against the active workspace automatically.\n\n"
        "Verification Criteria Guidelines:\n"
        "- For read-only inspection or code-tracing tasks (inspect_project_structure, trace_code_relationships, read_file, list_directory, search_files), use 'file_exists' with the workspace path or the actual inspected file. Do not invent non-existent file names.\n"
        "- For file modification or creation tasks, use 'file_exists' for the target file or verify the exact known text requested by the user in 'file_contains'.\n\n"
        "Ambiguity Handling:\n"
        '- If the user request is ambiguous, under-specified, or missing essential file paths or actions (such as "fix the error", "fix the issue", "make it work", "update the project"), you MUST set "is_ambiguous": true, set "clarification_needed": "<concise question asking for details>", and return empty steps [].\n\n'
        "Return ONLY a valid JSON object matching the required schema with NO markdown wrapping."
    )

    prompt = f"User Request: {clean_prompt}\nTarget Workspace: {os.path.basename(active_ws)}"
    if context_files:
        prompt += f"\nKnown Context Files: {json.dumps(context_files)}"

    req = OllamaRequest(
        prompt=prompt,
        system_prompt=system_prompt,
        response_schema=get_task_plan_schema(),
        model=model or readiness.model,
        temperature=agent_config.TEMPERATURE,
        timeout_sec=agent_config.PLANNER_TIMEOUT_SEC,
    )

    try:
        resp: OllamaResponse = ollama_service.structured_request(req)
    except Exception as exc:
        raise PlannerError(
            code="PLANNER_INFERENCE_FAILED",
            message=f"Semantic planning failed during model inference: {exc}",
            required_action="Verify that local Ollama has sufficient RAM/VRAM to generate responses.",
        ) from exc

    if not resp.success:
        err_code = resp.error_code or "PLANNER_INFERENCE_FAILED"
        if "timeout" in str(resp.error_message).lower() or err_code == "TIMEOUT":
            err_code = "PLANNER_TIMEOUT"
        elif err_code in ("OLLAMA_MODEL_NOT_FOUND", "MODEL_NOT_FOUND") or "not found" in str(resp.error_message).lower():
            err_code = "CONFIGURED_MODEL_UNAVAILABLE"
        raise PlannerError(
            code=err_code,
            message=f"Semantic planning failed: {resp.error_message}",
            required_action="Verify Ollama server status or try again with a refined prompt.",
        )

    # Parse JSON from model reply
    parsed = resp.parsed_json or _extract_json(resp.content or "")
    if not parsed or not isinstance(parsed, dict) or "steps" not in parsed:
        raise PlannerError(
            code="INVALID_TASK_PLAN",
            message="The semantic planner model returned an unparseable or incomplete plan structure.",
            required_action="Refine your task description with explicit filenames or actions.",
        )

    is_ambig = bool(parsed.get("is_ambiguous")) or bool(parsed.get("clarification_needed"))
    clarification_msg = parsed.get("clarification_needed") or (
        "The request is ambiguous or under-specified. Please clarify what files or actions are needed."
        if is_ambig else None
    )

    # Validate and construct steps
    task_plan = WorkspaceTaskPlan(
        objective=parsed.get("objective", clean_prompt),
        workspace_path=active_ws,
        is_ambiguous=is_ambig,
        clarification_needed=clarification_msg,
        verification_criteria=parsed.get("verification_criteria", []),
        status="NEEDS_CLARIFICATION" if is_ambig else "PLANNED",
    )

    policy = workspace_registry.get_policy()

    for idx, s in enumerate(parsed.get("steps", []), start=1):
        if not isinstance(s, dict):
            continue
        tool = s.get("tool_name", "").strip()
        if tool.lower() in ("clarification_needed", "clarification", "ask_clarification", "ask_user"):
            is_ambig = True
            clarification_msg = s.get("arguments", {}).get("message") or s.get("explanation") or "The model requested clarification before proceeding."
            continue
        if not agent_tool_registry.is_valid_tool(tool):
            raise PlannerError(
                code="INVALID_TOOL_IN_PLAN",
                message=f"Proposed step {idx} references unregistered tool '{tool}'.",
                required_action="The agent cannot execute unknown tools.",
            )

        args = _prepare_step_arguments(tool, s.get("arguments", {}), active_ws)

        # Evaluate approval requirement strictly at tool boundary via capability registry
        requires_approval = agent_tool_registry.evaluate_step_approval(tool, policy)

        step = TaskStep(
            step_id=f"step_{idx}_{uuid.uuid4().hex[:4]}",
            tool_name=tool,
            arguments=args,
            explanation=s.get("explanation", ""),
            requires_approval=requires_approval,
            status="PENDING",
        )
        task_plan.steps.append(step)

    # Sanitize verification criteria path fallbacks
    all_read_only = all(
        agent_tool_registry.get(s.tool_name) and agent_tool_registry.get(s.tool_name).category == ToolCategory.READ_ONLY
        for s in task_plan.steps
    ) if task_plan.steps else False

    valid_checks = []
    for c in parsed.get("verification_criteria", []):
        if not isinstance(c, dict):
            continue
        c_path = c.get("path")
        if not c_path or not str(c_path).strip():
            target = active_ws
            for st in task_plan.steps:
                if st.arguments.get("path"):
                    target = st.arguments["path"]
                    break
                elif st.arguments.get("workspace_path"):
                    target = st.arguments["workspace_path"]
                    break
            c["path"] = target
        elif c.get("type") == "file_exists":
            resolved_p = c_path if os.path.isabs(c_path) else os.path.join(active_ws, c_path)
            c["path"] = os.path.normpath(resolved_p)
        elif c.get("type") == "file_contains":
            resolved_p = c_path if os.path.isabs(c_path) else os.path.join(active_ws, c_path)
            norm_resolved = os.path.normpath(os.path.abspath(resolved_p)).lower()
            plan_targets = set()
            for st in task_plan.steps:
                p = st.arguments.get("path")
                if p:
                    p_abs = p if os.path.isabs(p) else os.path.join(active_ws, p)
                    plan_targets.add(os.path.normpath(os.path.abspath(p_abs)).lower())
            if not os.path.exists(resolved_p) and norm_resolved not in plan_targets:
                # Omit impossible file_contains assertions on non-existent files not slated for creation/modification
                continue
            c["path"] = resolved_p
        valid_checks.append(c)
    task_plan.verification_criteria = valid_checks

    task_plan.is_ambiguous = is_ambig
    if is_ambig:
        task_plan.status = "NEEDS_CLARIFICATION"
        task_plan.clarification_needed = clarification_msg

    if not task_plan.steps:
        if is_ambig:
            agent_audit.log(
                task_id=task_plan.task_id,
                trace_id=task_plan.trace_id,
                operation="plan_task",
                status="NEEDS_CLARIFICATION",
                model_used=resp.model_used or readiness.model,
                prompt_version=PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
                duration_ms=resp.latency_ms,
                details={
                    "prompt_version": PROMPT_VERSION,
                    "schema_version": SCHEMA_VERSION,
                    "model_used": resp.model_used or readiness.model,
                    "latency_ms": resp.latency_ms,
                    "load_duration_ms": resp.load_duration_ms,
                    "prompt_eval_duration_ms": resp.prompt_eval_duration_ms,
                    "eval_duration_ms": resp.eval_duration_ms,
                    "is_ambiguous": True,
                    "clarification_needed": clarification_msg,
                },
            )
            return task_plan
        raise PlannerError(
            code="EMPTY_TASK_PLAN",
            message="Planner produced zero valid steps for the requested task.",
            required_action="Provide a more concrete task prompt.",
        )

    # Record planning telemetry in agent audit
    agent_audit.log(
        task_id=task_plan.task_id,
        trace_id=task_plan.trace_id,
        operation="plan_task",
        status="SUCCESS",
        model_used=resp.model_used or readiness.model,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        duration_ms=resp.latency_ms,
        details={
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "model_used": resp.model_used or readiness.model,
            "latency_ms": resp.latency_ms,
            "load_duration_ms": resp.load_duration_ms,
            "prompt_eval_duration_ms": resp.prompt_eval_duration_ms,
            "eval_duration_ms": resp.eval_duration_ms,
            "prompt_eval_count": resp.prompt_eval_count,
            "eval_count": resp.eval_count,
            "step_count": len(task_plan.steps),
            "verification_criteria_count": len(task_plan.verification_criteria),
        },
    )

    return task_plan


def generate_repair_steps(
    plan: WorkspaceTaskPlan,
    verification_failures: List[Dict[str, Any]],
    model: Optional[str] = None,
) -> List[TaskStep]:
    """Generates remedial candidate steps when verification fails.
    Candidate steps are strictly untrusted and undergo full validation,
    containment enforcement, and approval checks under active policy.
    """
    try:
        from backend.intelligence.ollama_service import ollama_service, OllamaRequest
    except ImportError:
        return []

    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        return []

    active_ws = plan.workspace_path
    available_tools_spec = agent_tool_registry.format_system_prompt_tools()
    system_prompt = (
        f"You are the DataPilot OS Local Workspace Agent (prompt_version={PROMPT_VERSION}, schema_version={SCHEMA_VERSION}). "
        "A previous execution plan failed verification checks. Propose remedial steps to fix the failures.\n"
        f"Active authorized workspace path: {active_ws}\n\n"
        f"Available Tools:\n{available_tools_spec}\n\n"
        "Return ONLY a valid JSON object matching the required schema with NO markdown wrapping."
    )

    prompt = (
        f"Original Objective: {plan.objective}\n"
        f"Target Workspace: {active_ws}\n"
        f"Verification Failures: {json.dumps(verification_failures)}\n"
        "Propose minimal corrective steps to resolve the verification failure."
    )

    req = OllamaRequest(
        prompt=prompt,
        system_prompt=system_prompt,
        response_schema=get_repair_plan_schema(),
        model=model or readiness.model,
        temperature=agent_config.TEMPERATURE,
        timeout_sec=agent_config.PLANNER_TIMEOUT_SEC,
    )

    try:
        resp = ollama_service.structured_request(req)
        if not resp.success:
            return []
    except Exception:
        return []

    parsed = resp.parsed_json or _extract_json(resp.content or "")
    if not parsed or not isinstance(parsed, dict) or "steps" not in parsed:
        return []

    policy = workspace_registry.get_policy()
    remedial_steps: List[TaskStep] = []

    for idx, s in enumerate(parsed.get("steps", []), start=1):
        if not isinstance(s, dict):
            continue
        tool = s.get("tool_name", "").strip()
        if not agent_tool_registry.is_valid_tool(tool):
            continue

        args = _prepare_step_arguments(tool, s.get("arguments", {}), active_ws)

        requires_approval = agent_tool_registry.evaluate_step_approval(tool, policy)

        step = TaskStep(
            step_id=f"step_repair_{idx}_{uuid.uuid4().hex[:4]}",
            tool_name=tool,
            arguments=args,
            explanation=s.get("explanation", parsed.get("repair_explanation", "Remedial repair step")),
            requires_approval=requires_approval,
            status="PENDING",
        )
        remedial_steps.append(step)

    if remedial_steps:
        agent_audit.log(
            task_id=plan.task_id,
            operation="repair_plan",
            status="SUCCESS",
            details={
                "prompt_version": PROMPT_VERSION,
                "schema_version": SCHEMA_VERSION,
                "model_used": resp.model_used or readiness.model,
                "latency_ms": resp.latency_ms,
                "repair_explanation": parsed.get("repair_explanation", ""),
                "remedial_steps_count": len(remedial_steps),
            },
        )

    return remedial_steps


def decide_next_action(
    plan: WorkspaceTaskPlan,
    executed_steps: List[TaskStep],
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Asks the configured local LLM to evaluate intermediate observations and choose the next action.
    Returns a validated next action dictionary:
    - action_type: 'EXECUTE_TOOL' | 'TASK_COMPLETE' | 'NEEDS_CLARIFICATION'
    - tool_name: str (if EXECUTE_TOOL)
    - arguments: dict
    - explanation: str
    - final_summary: str (if TASK_COMPLETE)
    - clarification_needed: str (if NEEDS_CLARIFICATION)
    - verification_criteria: list (if provided)
    """
    try:
        from backend.intelligence.ollama_service import ollama_service, OllamaRequest
    except ImportError as exc:
        raise PlannerError(
            code="CONFIGURED_MODEL_UNAVAILABLE",
            message=f"Ollama service unavailable: {exc}",
            required_action="Verify backend intelligence dependencies.",
        )

    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        raise PlannerError(
            code=readiness.error_code or "CONFIGURED_MODEL_UNAVAILABLE",
            message=f"Configured model is unavailable: {readiness.error_message}",
            required_action="Start Ollama or pull the configured model.",
        )

    active_ws = plan.workspace_path
    available_tools_spec = agent_tool_registry.format_system_prompt_tools()

    system_prompt = (
        f"You are the DataPilot OS Autonomous Workspace & Data Agent (prompt_version={PROMPT_VERSION}, schema_version={SCHEMA_VERSION}). "
        "You are operating in an iterative decision loop. Evaluate the user's objective and the actual evidence observed from previously executed steps.\n"
        f"Active authorized workspace path: {active_ws}\n\n"
        f"Available Tools:\n{available_tools_spec}\n\n"
        "Decision Rules:\n"
        "- If more information, file reading, code editing, command execution, or dataset analysis is needed: return action_type='EXECUTE_TOOL' with tool_name, arguments, and explanation.\n"
        "- Grounding before editing: Always read or search for the real files (using 'read_file', 'search_files', or 'inspect_project_structure') to verify the exact file path and content before patching. Never invent or guess file paths.\n"
        "- When a test or command fails: read the traceback in the observation to identify the failing symbol and file, read that file with 'read_file', and apply a fix to the implementation using 'apply_file_patch' or 'create_file' (with overwrite=true).\n"
        "- When modifying or fixing code or updating an existing file: use 'apply_file_patch' or 'create_file' (with overwrite=true) with the corrected code. Do NOT invoke scripts via execute_command to modify code.\n"
        "- After applying a file patch or code fix: immediately re-run the test suite using 'execute_command' (e.g. 'pytest tests/...') to verify that the test now passes.\n"
        "- Once tests pass with exit code 0 and the objective is satisfied: return action_type='TASK_COMPLETE' with final_summary explaining what was fixed.\n"
        "- If the task cannot proceed because it is fundamentally ambiguous or requires user guidance: return action_type='NEEDS_CLARIFICATION' with clarification_needed question.\n"
        "- NEVER invent or hallucinate tool names. Select tools ONLY from the Available Tools list.\n"
        "- Path Rules: Use clean relative paths for 'path', 'source_path', 'target_path' (e.g. 'calc.py', 'src/calculator.py'). Do NOT pass 'workspace_path' or 'cwd'; the active workspace is managed automatically.\n"
        "- Execute tool calls cleanly as JSON actions (e.g. tool_name='read_file', arguments={'path': '...'}). Do NOT run Python code expressions like 'read_file(...)' inside execute_command.\n"
        "- When writing or modifying files, provide the complete, accurate code or replacement text in 'content' or 'new_content'.\n\n"
        "Return ONLY a valid JSON object matching the required schema with NO markdown wrapping."
    )

    history_lines = []
    max_chars = agent_config.MAX_OBSERVATION_CHARS
    completed_steps = [st for st in executed_steps if st.status in ("SUCCEEDED", "FAILED")]
    for idx, st in enumerate(completed_steps, 1):
        res_str = json.dumps(st.result) if st.result is not None else (st.error or "None")
        if len(res_str) > max_chars:
            res_str = res_str[:max_chars] + "... [truncated]"
        res_str = redact_secrets(res_str)
        history_lines.append(
            f"Step {idx}: {st.tool_name}({json.dumps(st.arguments)})\n"
            f"  Status: {st.status}\n"
            f"  Observation: {res_str}"
        )
    history_block = "\n".join(history_lines) if history_lines else "No steps executed yet."

    prompt = (
        f"User Objective: {plan.objective}\n"
        f"Target Workspace: {active_ws}\n\n"
        f"Execution History & Observed Tool Outputs:\n{history_block}\n\n"
        "Decide the next action to achieve the user's objective."
    )

    req = OllamaRequest(
        prompt=prompt,
        system_prompt=system_prompt,
        response_schema=get_next_action_schema(),
        model=model or readiness.model,
        temperature=agent_config.TEMPERATURE,
        timeout_sec=agent_config.PLANNER_TIMEOUT_SEC,
    )

    try:
        resp = ollama_service.structured_request(req)
    except Exception as exc:
        raise PlannerError(
            code="PLANNER_INFERENCE_FAILED",
            message=f"Semantic next action decision failed during inference: {exc}",
            required_action="Verify that local Ollama has sufficient RAM/VRAM to generate responses.",
        ) from exc

    if not resp.success:
        err_code = resp.error_code or "PLANNER_INFERENCE_FAILED"
        if "timeout" in str(resp.error_message).lower() or err_code == "TIMEOUT":
            err_code = "PLANNER_TIMEOUT"
        elif err_code in ("OLLAMA_MODEL_NOT_FOUND", "MODEL_NOT_FOUND") or "not found" in str(resp.error_message).lower():
            err_code = "CONFIGURED_MODEL_UNAVAILABLE"
        raise PlannerError(
            code=err_code,
            message=f"Semantic next action decision failed: {resp.error_message}",
            required_action="Verify Ollama server status or try again with a refined prompt.",
        )

    parsed = resp.parsed_json or _extract_json(resp.content or "")
    if not parsed or not isinstance(parsed, dict):
        raise PlannerError(
            code="INVALID_TASK_PLAN",
            message="The semantic planner model returned an unparseable next action decision.",
            required_action="Refine your task description.",
        )

    action_type = parsed.get("action_type", "TASK_COMPLETE")
    if action_type not in ("EXECUTE_TOOL", "TASK_COMPLETE", "NEEDS_CLARIFICATION"):
        action_type = "TASK_COMPLETE"

    tool_name = (parsed.get("tool_name") or "").strip()
    raw_args = parsed.get("arguments") or {}

    if action_type == "EXECUTE_TOOL":
        if not tool_name or not agent_tool_registry.is_valid_tool(tool_name):
            action_type = "TASK_COMPLETE"
        else:
            raw_args = _prepare_step_arguments(tool_name, raw_args, active_ws)

    agent_audit.log(
        task_id=plan.task_id,
        trace_id=getattr(plan, "trace_id", None),
        operation="decide_next_action",
        status="SUCCESS",
        model_used=resp.model_used or readiness.model,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        duration_ms=resp.latency_ms,
        details={
            "input_prompt": redact_secrets(prompt),
            "system_prompt": redact_secrets(system_prompt),
            "thought": parsed.get("thought", ""),
            "action_type": action_type,
            "tool_name": tool_name if action_type == "EXECUTE_TOOL" else None,
            "arguments": raw_args if action_type == "EXECUTE_TOOL" else None,
            "explanation": parsed.get("explanation", ""),
            "final_summary": parsed.get("final_summary", "") if action_type == "TASK_COMPLETE" else None,
            "verification_criteria": parsed.get("verification_criteria", []) if action_type == "TASK_COMPLETE" else [],
            "raw_response": redact_secrets(resp.content or ""),
        },
    )

    return {
        "thought": parsed.get("thought", ""),
        "action_type": action_type,
        "tool_name": tool_name,
        "arguments": raw_args,
        "explanation": parsed.get("explanation", ""),
        "final_summary": parsed.get("final_summary", ""),
        "clarification_needed": parsed.get("clarification_needed", ""),
        "verification_criteria": parsed.get("verification_criteria", []),
    }


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Robustly extracts a JSON object from raw LLM output."""
    if not text:
        return None
    # Strip markdown fences if present
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Search for first { and last }
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except Exception:
                return None
        return None
