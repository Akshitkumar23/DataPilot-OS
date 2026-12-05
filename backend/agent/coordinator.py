"""
DataPilot OS — Unified Task Coordinator & Capability Bridge.
Coordinates requests across the Coding/Workspace Agent and Data Science OS
under a shared orchestration lifecycle while strictly preserving domain-specific
plans, execution kernels, security boundaries, and trusted validators.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.agent.audit import agent_audit
from backend.agent.config import agent_config
from backend.agent.evidence import EvidenceConfidence, EvidenceLedger
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.agent.security import is_path_contained, redact_secrets, resolve_canonical_path

logger = logging.getLogger(__name__)

EVALUATION_LOG_PATH = os.path.join(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
    ".system_generated",
    "agent_evaluation.jsonl",
)


def is_telemetry_enabled() -> bool:
    """Returns True only when DATAPILOT_TELEMETRY_ENABLED is explicitly set to a documented truthy value."""
    val = os.getenv("DATAPILOT_TELEMETRY_ENABLED", "").strip().lower()
    return val in ("1", "true", "yes", "on")


class TaskDomain(str, Enum):
    WORKSPACE = "WORKSPACE"            # Code, files, folders, git, commands, diffs, tests
    DATA_SCIENCE = "DATA_SCIENCE"      # Datasets, EDA, statistics, SQL, ML, timeseries, charts
    COORDINATED = "COORDINATED"        # Cross-domain (e.g. workspace dataset -> analysis -> workspace report)
    CONVERSATIONAL = "CONVERSATIONAL"  # Greetings & conceptual Q&A without workspace/dataset execution
    AMBIGUOUS = "AMBIGUOUS"            # Underspecified request requiring clarification


class UnifiedTaskEnvelope(BaseModel):
    task_id: str = Field(default_factory=lambda: f"task_{uuid.uuid4().hex[:8]}")
    prompt: str
    domain: Optional[TaskDomain] = None
    workspace_path: Optional[str] = None
    dataset_id: Optional[str] = None
    source_authorization: Optional[str] = None
    context: Dict[str, Any] = Field(default_factory=dict)
    model: Optional[str] = None
    policy: Optional[str] = None


class UnifiedTaskReport(BaseModel):
    task_id: str
    prompt: str
    domain: TaskDomain
    status: str                         # COMPLETED | AWAITING_APPROVAL | NEEDS_CLARIFICATION | FAILED | CANCELLED
    model_used: str
    clarification_needed: Optional[str] = None
    workspace_summary: Optional[Dict[str, Any]] = None
    data_science_summary: Optional[Dict[str, Any]] = None
    steps_completed: List[Dict[str, Any]] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    unresolved_errors: List[str] = Field(default_factory=list)
    provenance: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0


class UnifiedTaskCoordinator:
    """Shared task coordinator maintaining explicit domain boundaries."""

    def __init__(self):
        self._ledgers: Dict[str, EvidenceLedger] = {}

    def get_ledger(self, task_id: str, trace_id: Optional[str] = None) -> EvidenceLedger:
        if task_id not in self._ledgers:
            self._ledgers[task_id] = EvidenceLedger(task_id, trace_id=trace_id)
        elif trace_id and not getattr(self._ledgers[task_id], "trace_id", None):
            self._ledgers[task_id].trace_id = trace_id
        return self._ledgers[task_id]

    def determine_domain(
        self,
        prompt: str,
        dataset_id: Optional[str] = None,
        workspace_path: Optional[str] = None,
    ) -> TaskDomain:
        """Determines whether a user request belongs to Workspace, Data Science, Coordinated, Conversational, or Ambiguous domain."""
        clean = prompt.strip().lower()

        # 1. Explicit greetings / pleasantries -> CONVERSATIONAL (before single-word ambiguity)
        greeting_pattern = r"^(hi+|hello+|hey+|thanks|thank you|thx|good (morning|afternoon|evening)|namaste|hola|greetings)(?:\s+(?:there|all|everyone|copilot|datapilot|ai|friend|bro|sir|mate|yaar))?[!.,\s]*$"
        if re.match(greeting_pattern, clean):
            return TaskDomain.CONVERSATIONAL

        # 2. Check for genuine underspecified ambiguity
        ambiguous_patterns = [
            r"^fix (it|this|that|(the )?(error|issue|bug|problem|project))$",
            r"^make it work$",
            r"^update (it|this|the project)$",
            r"^clean( up)?$",
            r"^analyze$",
            r"^run( this)?$",
            r"^do it$",
        ]
        if any(re.match(p, clean) for p in ambiguous_patterns) or len(clean.split()) <= 1:
            return TaskDomain.AMBIGUOUS

        # 3. Domain keyword & context signals
        ds_keywords = [
            "dataset", "column", "columns", "mean", "median", "standard deviation",
            "histogram", "scatter", "bar chart", "correlation", "correlate", "outliers",
            "missing values", "clean data", "impute", "cluster", "kmeans", "regression",
            "classification", "random forest", "timeseries", "forecast", "sql", "duckdb",
            "null values", "distribution", "variance", "summary statistics", "plot", "eda",
        ]
        ws_keywords = [
            "read file", "list directory", "list files", "create file", "write file",
            "patch file", "edit file", "delete file", "move file", "run command",
            "execute command", "git", "diff", "npm", "pytest", "python script",
            "linter", "build project", "check tests", "folder", "directory structure",
            ".py", ".js", ".jsx", ".json", ".md", ".bat", ".sh", ".toml",
        ]

        has_ds_kw = any(kw in clean for kw in ds_keywords)
        has_ws_kw = any(kw in clean for kw in ws_keywords) or bool(
            re.search(
                r"\b(file|files|directory|folder|src|repo|codebase|tests?|config|script|scripts)\b",
                clean,
            )
        )
        has_ds = has_ds_kw or bool(dataset_id)
        has_ws = has_ws_kw or bool(workspace_path)
        has_tabular_file = any(ext in clean for ext in [".csv", ".tsv", ".parquet", ".xlsx"])
        has_ws_write = any(kw in clean for kw in ["write", "create file", "save to", "export to", "report", "findings", "summary.md", "report.md", "findings.txt"])

        # Pure conceptual Q&A without workspace files/commands or explicit dataset/action execution
        conceptual_prefixes = (
            "what is ", "what are ", "explain ", "define ", "tell me about ",
            "why is ", "why does ", "how does ", "how do ", "difference between ",
            "who are you", "what can you", "when should i use ",
        )
        ds_action_verbs = (
            "calculate", "compute", "show", "plot", "draw", "run", "train",
            "predict", "forecast", "filter", "group", "clean", "impute", "select",
            "find", "detect", "cluster", "analyze", "summarize", "profile",
        )
        has_ds_action = any(re.search(rf"\b{v}\b", clean) for v in ds_action_verbs)
        if not has_ws_kw and not has_tabular_file and not has_ws_write:
            if clean.startswith(conceptual_prefixes) and not (dataset_id and has_ds_action):
                return TaskDomain.CONVERSATIONAL

        # Cross-domain coordination indicators
        if (has_tabular_file or has_ds) and has_ws_write and ("workspace" in clean or "report" in clean or "findings" in clean or has_ws):
            return TaskDomain.COORDINATED
        elif has_ds and not has_ws and not has_tabular_file:
            return TaskDomain.DATA_SCIENCE
        elif has_tabular_file and not has_ws_write:
            return TaskDomain.DATA_SCIENCE
        elif has_ws_kw and not has_ds:
            return TaskDomain.WORKSPACE
        elif has_ds:
            return TaskDomain.DATA_SCIENCE
        elif has_ws:
            return TaskDomain.WORKSPACE
        else:
            return TaskDomain.CONVERSATIONAL

    def coordinate_task(self, envelope: UnifiedTaskEnvelope) -> UnifiedTaskReport:
        """Executes the task through the appropriate domain-specific pipeline."""
        start_time = time.time()
        ledger = self.get_ledger(envelope.task_id)

        # 1. Determine domain if not specified
        domain = envelope.domain or self.determine_domain(
            envelope.prompt,
            dataset_id=envelope.dataset_id,
            workspace_path=envelope.workspace_path,
        )

        ledger.record(
            fact_type="domain_determination",
            domain="COORDINATOR",
            source="prompt_analysis",
            observed_data={"determined_domain": domain.value},
            confidence=EvidenceConfidence.OBSERVED,
        )

        # 2. Handle Ambiguous Requests
        if domain == TaskDomain.AMBIGUOUS:
            latency = (time.time() - start_time) * 1000
            report = UnifiedTaskReport(
                task_id=envelope.task_id,
                prompt=envelope.prompt,
                domain=domain,
                status="NEEDS_CLARIFICATION",
                model_used=envelope.model or agent_config.PLANNER_MODEL,
                clarification_needed="Your request is underspecified. Please specify exact files, columns, or analysis actions.",
                latency_ms=latency,
            )
            self._record_evaluation(envelope, report)
            return report

        # 2b. Handle Conversational Requests (greetings & conceptual Q&A)
        if domain == TaskDomain.CONVERSATIONAL:
            return self._execute_conversational_domain(envelope, ledger, start_time)

        # 3. Route to Workspace Domain
        if domain == TaskDomain.WORKSPACE:
            return self._execute_workspace_domain(envelope, ledger, start_time)

        # 4. Route to Data Science Domain
        elif domain == TaskDomain.DATA_SCIENCE:
            return self._execute_data_science_domain(envelope, ledger, start_time)

        # 5. Route to Coordinated Cross-Domain
        elif domain == TaskDomain.COORDINATED:
            return self._execute_coordinated_domain(envelope, ledger, start_time)

        # Fallback unknown domain
        latency = (time.time() - start_time) * 1000
        return UnifiedTaskReport(
            task_id=envelope.task_id,
            prompt=envelope.prompt,
            domain=domain,
            status="FAILED",
            model_used=envelope.model or agent_config.PLANNER_MODEL,
            unresolved_errors=[f"Unsupported task domain: {domain}"],
            latency_ms=latency,
        )

    def _execute_conversational_domain(
        self,
        envelope: UnifiedTaskEnvelope,
        ledger: EvidenceLedger,
        start_time: float,
    ) -> UnifiedTaskReport:
        from backend.intelligence.ollama_service import ollama_service, OllamaRequest

        req = OllamaRequest(
            prompt=envelope.prompt,
            system_prompt=(
                "You are DataPilot Copilot, an expert data science and coding assistant. "
                "Answer concisely, accurately, and politely without inventing dataset numbers or files."
            ),
            model=envelope.model,
            temperature=0.3,
        )
        res = ollama_service.chat_with_tools(req)
        latency = (time.time() - start_time) * 1000
        if not res.success:
            report = UnifiedTaskReport(
                task_id=envelope.task_id,
                prompt=envelope.prompt,
                domain=TaskDomain.CONVERSATIONAL,
                status="FAILED",
                model_used=res.model_used or envelope.model or agent_config.PLANNER_MODEL,
                unresolved_errors=[f"[{res.error_code}] {res.error_message}"],
                latency_ms=latency,
            )
            self._record_evaluation(envelope, report)
            return report

        ledger.record(
            fact_type="conversational_response",
            domain="CONVERSATIONAL",
            source=res.model_used or "ollama",
            observed_data={"response_chars": len(res.content or "")},
            confidence=EvidenceConfidence.OBSERVED,
        )
        report = UnifiedTaskReport(
            task_id=envelope.task_id,
            prompt=envelope.prompt,
            domain=TaskDomain.CONVERSATIONAL,
            status="COMPLETED",
            model_used=res.model_used or envelope.model or agent_config.PLANNER_MODEL,
            data_science_summary={"response": res.content, "answer": res.content},
            steps_completed=[{"step": "general_chat", "status": "COMPLETED"}],
            evidence=ledger.to_summary_dict().get("items", []),
            latency_ms=latency,
        )
        self._record_evaluation(envelope, report)
        return report

    def _execute_workspace_domain(
        self,
        envelope: UnifiedTaskEnvelope,
        ledger: EvidenceLedger,
        start_time: float,
    ) -> UnifiedTaskReport:
        from backend.agent.planner import PlannerError, generate_task_plan
        from backend.agent.orchestrator import task_orchestrator

        try:
            plan = generate_task_plan(
                user_prompt=envelope.prompt,
                workspace_path=envelope.workspace_path,
                context_files=envelope.context.get("context_files"),
                model=envelope.model,
            )
        except PlannerError as pe:
            latency = (time.time() - start_time) * 1000
            report = UnifiedTaskReport(
                task_id=envelope.task_id,
                prompt=envelope.prompt,
                domain=TaskDomain.WORKSPACE,
                status="NEEDS_CLARIFICATION" if pe.code == "EMPTY_PROMPT" else "FAILED",
                model_used=envelope.model or agent_config.PLANNER_MODEL,
                clarification_needed=pe.required_action,
                unresolved_errors=[f"[{pe.code}] {pe.message}"],
                latency_ms=latency,
            )
            self._record_evaluation(envelope, report)
            return report

        if envelope.task_id:
            plan.task_id = envelope.task_id

        if plan.status == "NEEDS_CLARIFICATION":
            latency = (time.time() - start_time) * 1000
            report = UnifiedTaskReport(
                task_id=envelope.task_id,
                prompt=envelope.prompt,
                domain=TaskDomain.WORKSPACE,
                status="NEEDS_CLARIFICATION",
                model_used=envelope.model or agent_config.PLANNER_MODEL,
                clarification_needed=plan.clarification_needed,
                latency_ms=latency,
            )
            self._record_evaluation(envelope, report)
            return report

        task_orchestrator.register_plan(plan)
        executed_plan = task_orchestrator.execute_task(plan.task_id)

        # Collect evidence from executed steps
        for step in executed_plan.steps:
            if step.status == "SUCCEEDED":
                ledger.record(
                    fact_type=f"tool_{step.tool_name}",
                    domain="WORKSPACE",
                    source=str(step.arguments.get("path") or step.arguments.get("command") or step.tool_name),
                    observed_data={"step_id": step.step_id, "result": step.result},
                    confidence=EvidenceConfidence.OBSERVED,
                    step_id=step.step_id,
                    trace_id=getattr(executed_plan, "trace_id", None),
                )

        latency = (time.time() - start_time) * 1000
        report = UnifiedTaskReport(
            task_id=envelope.task_id,
            prompt=envelope.prompt,
            domain=TaskDomain.WORKSPACE,
            status=executed_plan.status,
            model_used=envelope.model or agent_config.PLANNER_MODEL,
            workspace_summary=executed_plan.summary,
            steps_completed=[s.model_dump() for s in executed_plan.steps if s.status == "SUCCEEDED"],
            evidence=ledger.export_summary(),
            unresolved_errors=executed_plan.summary.get("unresolved_errors", []),
            provenance={
                "workspace_path": executed_plan.workspace_path,
                "prompt_version": agent_config.PROMPT_VERSION,
                "schema_version": agent_config.SCHEMA_VERSION,
            },
            latency_ms=latency,
        )
        self._record_evaluation(envelope, report)
        return report

    def _execute_data_science_domain(
        self,
        envelope: UnifiedTaskEnvelope,
        ledger: EvidenceLedger,
        start_time: float,
    ) -> UnifiedTaskReport:
        from modules.query_orchestrator import QueryOrchestrator
        from modules.models.execution_result import CanonicalQueryResponse
        from backend.core.dataset_registry import dataset_registry

        df = None
        if envelope.dataset_id:
            df = dataset_registry.acquire_dataframe(
                envelope.dataset_id,
                reason="coordinated data-science execution",
                mutable=True,
            )
            if df is None:
                latency = (time.time() - start_time) * 1000
                report = UnifiedTaskReport(
                    task_id=envelope.task_id,
                    prompt=envelope.prompt,
                    domain=TaskDomain.DATA_SCIENCE,
                    status="FAILED",
                    model_used=envelope.model or agent_config.PLANNER_MODEL,
                    unresolved_errors=[f"Dataset '{envelope.dataset_id}' not found or cannot be loaded."],
                    latency_ms=latency,
                )
                self._record_evaluation(envelope, report)
                return report
        else:
            # Check if prompt contains a direct local dataset path
            from backend.api.datasets import extract_dataset_path, connect_local_dataset
            path_match = extract_dataset_path(envelope.prompt)
            if path_match:
                extracted_path, _ = path_match
                try:
                    entry, df_loaded, _ = connect_local_dataset(
                        extracted_path,
                        source_authorization=envelope.source_authorization,
                        require_authorization=True,
                    )
                    envelope.dataset_id = entry.dataset_id
                    df = dataset_registry.acquire_dataframe(
                        entry.dataset_id,
                        reason="coordinated data-science execution",
                        mutable=True,
                    )
                    ledger.record(
                        fact_type="source_native_registration",
                        domain="DATA_SCIENCE",
                        source=entry.file_path,
                        observed_data={
                            "dataset_id": entry.dataset_id,
                            "row_count": entry.row_count,
                            "column_count": entry.column_count,
                            "is_source_native": True,
                        },
                        confidence=EvidenceConfidence.OBSERVED,
                    )
                except Exception as exc:
                    latency = (time.time() - start_time) * 1000
                    report = UnifiedTaskReport(
                        task_id=envelope.task_id,
                        prompt=envelope.prompt,
                        domain=TaskDomain.DATA_SCIENCE,
                        status="FAILED",
                        model_used=envelope.model or agent_config.PLANNER_MODEL,
                        unresolved_errors=[f"Failed to connect dataset from prompt '{extracted_path}': {str(exc)}"],
                        latency_ms=latency,
                    )
                    self._record_evaluation(envelope, report)
                    return report

        try:
            ds_response: CanonicalQueryResponse = QueryOrchestrator.process_query(
                query_raw=envelope.prompt,
                df=df,
                conversation_history=envelope.context.get("conversation_history", []),
                context=envelope.context,
                request_id=envelope.task_id,
            )
        except Exception as exc:
            latency = (time.time() - start_time) * 1000
            report = UnifiedTaskReport(
                task_id=envelope.task_id,
                prompt=envelope.prompt,
                domain=TaskDomain.DATA_SCIENCE,
                status="FAILED",
                model_used=envelope.model or agent_config.PLANNER_MODEL,
                unresolved_errors=[str(exc)],
                latency_ms=latency,
            )
            self._record_evaluation(envelope, report)
            return report

        # Extract evidence
        if ds_response.plan:
            ledger.record(
                fact_type="analysis_plan",
                domain="DATA_SCIENCE",
                source=f"dataset:{envelope.dataset_id}",
                observed_data=ds_response.plan,
                confidence=EvidenceConfidence.DERIVED,
            )
        if ds_response.result:
            ledger.record(
                fact_type="analysis_result",
                domain="DATA_SCIENCE",
                source=f"dataset:{envelope.dataset_id}",
                observed_data={
                    "status": ds_response.status,
                    "code_executed": bool((ds_response.result or {}).get("code")),
                },
                confidence=EvidenceConfidence.OBSERVED,
            )

        latency = (time.time() - start_time) * 1000
        status = "COMPLETED" if str(ds_response.status).upper() == "SUCCEEDED" else "FAILED"
        if ds_response.error:
            if hasattr(ds_response.error, "message"):
                unresolved = [ds_response.error.message]
            elif isinstance(ds_response.error, dict):
                unresolved = [ds_response.error.get("message", str(ds_response.error))]
            else:
                unresolved = [str(ds_response.error)]
        else:
            unresolved = []

        report = UnifiedTaskReport(
            task_id=envelope.task_id,
            prompt=envelope.prompt,
            domain=TaskDomain.DATA_SCIENCE,
            status=status,
            model_used=envelope.model or agent_config.PLANNER_MODEL,
            data_science_summary={
                "result": ds_response.result,
                "plan": ds_response.plan,
                "execution_graph": ds_response.execution_graph,
                "visualizations": getattr(ds_response, "visualizations", None),
                "code": (ds_response.result or {}).get("code") if isinstance(ds_response.result, dict) else None,
            },
            evidence=ledger.export_summary(),
            unresolved_errors=unresolved,
            provenance={
                "dataset_id": envelope.dataset_id,
                "workflow_id": getattr(ds_response, "workflow_id", None),
            },
            latency_ms=latency,
        )
        self._record_evaluation(envelope, report)
        return report

    def _execute_coordinated_domain(
        self,
        envelope: UnifiedTaskEnvelope,
        ledger: EvidenceLedger,
        start_time: float,
    ) -> UnifiedTaskReport:
        """Executes a coordinated sequence: workspace file -> DS analysis -> workspace output."""
        active_ws = envelope.workspace_path or workspace_registry.get_active_workspace()
        dataset_id = envelope.dataset_id

        # If dataset_id is missing, search for referenced file in prompt within workspace
        if not dataset_id:
            from backend.api.datasets import extract_dataset_path, connect_local_dataset
            path_match = extract_dataset_path(envelope.prompt)
            if not path_match:
                latency = (time.time() - start_time) * 1000
                report = UnifiedTaskReport(
                    task_id=envelope.task_id,
                    prompt=envelope.prompt,
                    domain=TaskDomain.COORDINATED,
                    status="FAILED",
                    model_used=envelope.model or agent_config.PLANNER_MODEL,
                    unresolved_errors=["Could not identify a tabular dataset file (.csv, .tsv, .parquet, .xlsx, .json) in request."],
                    latency_ms=latency,
                )
                self._record_evaluation(envelope, report)
                return report

            candidate_path, _ = path_match
            full_path = candidate_path
            if active_ws and not os.path.isabs(candidate_path):
                full_path = os.path.normpath(os.path.join(active_ws, candidate_path))

            if active_ws and not is_path_contained(full_path, active_ws):
                latency = (time.time() - start_time) * 1000
                report = UnifiedTaskReport(
                    task_id=envelope.task_id,
                    prompt=envelope.prompt,
                    domain=TaskDomain.COORDINATED,
                    status="FAILED",
                    model_used=envelope.model or agent_config.PLANNER_MODEL,
                    unresolved_errors=[f"Access denied: path '{candidate_path}' traverses outside workspace root."],
                    latency_ms=latency,
                )
                self._record_evaluation(envelope, report)
                return report

            if not os.path.exists(full_path) or not os.path.isfile(full_path):
                latency = (time.time() - start_time) * 1000
                report = UnifiedTaskReport(
                    task_id=envelope.task_id,
                    prompt=envelope.prompt,
                    domain=TaskDomain.COORDINATED,
                    status="FAILED",
                    model_used=envelope.model or agent_config.PLANNER_MODEL,
                    unresolved_errors=[f"Dataset file does not exist: '{candidate_path}'."],
                    latency_ms=latency,
                )
                self._record_evaluation(envelope, report)
                return report

            try:
                entry, df_loaded, _ = connect_local_dataset(
                    full_path,
                    source_authorization=envelope.source_authorization,
                    require_authorization=True,
                )
                dataset_id = entry.dataset_id
                ledger.record(
                    fact_type="source_native_registration",
                    domain="COORDINATED",
                    source=full_path,
                    observed_data={
                        "dataset_id": dataset_id,
                        "size_bytes": os.path.getsize(full_path) if os.path.isfile(full_path) else None,
                        "row_count": entry.row_count,
                        "column_count": entry.column_count,
                        "is_source_native": True,
                    },
                    confidence=EvidenceConfidence.OBSERVED,
                )
            except Exception as e:
                logger.error(f"Failed to register source-native dataset from '{full_path}': {e}", exc_info=True)
                latency = (time.time() - start_time) * 1000
                report = UnifiedTaskReport(
                    task_id=envelope.task_id,
                    prompt=envelope.prompt,
                    domain=TaskDomain.COORDINATED,
                    status="FAILED",
                    model_used=envelope.model or agent_config.PLANNER_MODEL,
                    unresolved_errors=[f"Failed to register source-native dataset '{candidate_path}': {str(e)}"],
                    latency_ms=latency,
                )
                self._record_evaluation(envelope, report)
                return report

        # Retrieve dataframe for registered or provided dataset
        from backend.core.dataset_registry import dataset_registry
        df = dataset_registry.acquire_dataframe(
            dataset_id,
            reason="coordinated multi-domain data-science execution",
            mutable=True,
        )
        if df is None:
            latency = (time.time() - start_time) * 1000
            report = UnifiedTaskReport(
                task_id=envelope.task_id,
                prompt=envelope.prompt,
                domain=TaskDomain.COORDINATED,
                status="FAILED",
                model_used=envelope.model or agent_config.PLANNER_MODEL,
                unresolved_errors=[f"Dataset '{dataset_id}' could not be loaded from registry cache."],
                latency_ms=latency,
            )
            self._record_evaluation(envelope, report)
            return report

        # Execute data science query on registered or provided dataset
        from modules.query_orchestrator import QueryOrchestrator
        try:
            ds_res = QueryOrchestrator.process_query(
                query_raw=envelope.prompt,
                df=df,
                conversation_history=[],
                context={**envelope.context, "dataset_id": dataset_id},
                request_id=envelope.task_id,
            )
        except Exception as exc:
            latency = (time.time() - start_time) * 1000
            report = UnifiedTaskReport(
                task_id=envelope.task_id,
                prompt=envelope.prompt,
                domain=TaskDomain.COORDINATED,
                status="FAILED",
                model_used=envelope.model or agent_config.PLANNER_MODEL,
                unresolved_errors=[f"Data science query execution failed: {str(exc)}"],
                latency_ms=latency,
            )
            self._record_evaluation(envelope, report)
            return report

        ledger.record(
            fact_type="coordinated_ds_execution",
            domain="COORDINATED",
            source=f"dataset:{dataset_id}",
            observed_data={"status": ds_res.status},
            confidence=EvidenceConfidence.OBSERVED,
        )

        latency = (time.time() - start_time) * 1000
        status = "COMPLETED" if str(ds_res.status).upper() == "SUCCEEDED" else "FAILED"
        unresolved = []
        if ds_res.error:
            if hasattr(ds_res.error, "message"):
                unresolved.append(ds_res.error.message)
            elif isinstance(ds_res.error, dict):
                unresolved.append(ds_res.error.get("message", str(ds_res.error)))
            else:
                unresolved.append(str(ds_res.error))

        report = UnifiedTaskReport(
            task_id=envelope.task_id,
            prompt=envelope.prompt,
            domain=TaskDomain.COORDINATED,
            status=status,
            model_used=envelope.model or agent_config.PLANNER_MODEL,
            data_science_summary={
                "result": ds_res.result,
                "plan": ds_res.plan,
            },
            workspace_summary={
                "workspace_path": active_ws,
                "source_dataset_registered": dataset_id,
            },
            evidence=ledger.export_summary(),
            unresolved_errors=unresolved,
            provenance={
                "workspace_path": active_ws,
                "dataset_id": dataset_id,
            },
            latency_ms=latency,
        )
        self._record_evaluation(envelope, report)
        return report

    def _record_evaluation(self, envelope: UnifiedTaskEnvelope, report: UnifiedTaskReport) -> None:
        """Captures opt-in, privacy-preserving evaluation telemetry for model fine-tuning."""
        if not is_telemetry_enabled():
            return

        try:
            os.makedirs(os.path.dirname(EVALUATION_LOG_PATH), exist_ok=True)
            verification_summary = None
            if report.workspace_summary and "verification_checks" in report.workspace_summary:
                verification_summary = report.workspace_summary.get("verification_checks")

            failure_category = None
            if report.unresolved_errors:
                first_err = str(report.unresolved_errors[0]).lower()
                if "containment" in first_err or "outside" in first_err:
                    failure_category = "SECURITY_CONTAINMENT"
                elif "approval" in first_err or "permission" in first_err:
                    failure_category = "APPROVAL_REQUIRED"
                elif "verification" in first_err:
                    failure_category = "VERIFICATION_FAILURE"
                elif "timeout" in first_err:
                    failure_category = "TIMEOUT"
                else:
                    failure_category = "EXECUTION_ERROR"

            record = {
                "timestamp": time.time(),
                "task_id": report.task_id,
                "prompt": redact_secrets(envelope.prompt),
                "domain": report.domain.value,
                "status": report.status,
                "model_used": report.model_used,
                "prompt_version": agent_config.PROMPT_VERSION,
                "schema_version": agent_config.SCHEMA_VERSION,
                "label_status": "unreviewed",
                "reviewer_status": "unreviewed",
                "dataset_split": "unassigned",
                "steps_completed_count": len(report.steps_completed),
                "evidence_count": len(report.evidence),
                "has_errors": bool(report.unresolved_errors),
                "failure_category": failure_category,
                "verification_summary": verification_summary,
                "latency_ms": report.latency_ms,
                "provenance": report.provenance,
            }
            with open(EVALUATION_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            logger.debug(f"Failed to record evaluation record: {e}")

    def get_unified_capabilities(self) -> Dict[str, Any]:
        """Provides a unified discoverable capability catalog across both domains."""
        from modules.capability_registry import capability_registry

        workspace_tools = []
        for t in agent_tool_registry.list_tools():
            workspace_tools.append({
                "name": t.name,
                "domain": "WORKSPACE",
                "category": t.category.value,
                "description": t.description,
                "signature": t.signature,
                "requires_approval_under_review": t.requires_approval(AgentPolicy.REVIEW),
                "available": True,
            })

        ds_capabilities = []
        for s in capability_registry.list_tool_specs():
            cat = s.category if hasattr(s, "category") else (s.task_family.value if getattr(s, "task_family", None) else "ANALYTICS")
            ds_capabilities.append({
                "name": s.name,
                "domain": "DATA_SCIENCE",
                "category": cat,
                "description": s.description,
                "requires_approval_under_review": False,
                "available": True,
            })

        return {
            "version": "1.0",
            "workspace_capabilities": workspace_tools,
            "data_science_capabilities": ds_capabilities,
            "total_capabilities": len(workspace_tools) + len(ds_capabilities),
        }


unified_task_coordinator = UnifiedTaskCoordinator()
