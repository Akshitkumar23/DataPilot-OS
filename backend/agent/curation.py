"""DataPilot OS — Trace Curation, Integrity Validation, Review Workflow & Dataset Export Pipeline.
Transforms raw execution evidence and audit logs into validated, reviewed, and leakage-safe
training, validation, and held-out evaluation datasets for future LLM fine-tuning.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

from backend.agent.config import agent_config
from backend.agent.security import _SECRET_PATTERNS, redact_secrets

logger = logging.getLogger(__name__)


class ValidationStatus(str, Enum):
    VALID = "VALID"
    INVALID = "INVALID"
    INCOMPLETE = "INCOMPLETE"


class ReviewState(str, Enum):
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class Split(str, Enum):
    TRAIN = "train"
    VAL = "validation"
    TEST = "test"


class TraceTurn(BaseModel):
    turn_index: int
    step_id: Optional[str] = None
    operation: str
    model_used: str
    prompt_version: str
    schema_version: str
    input_prompt: Optional[str] = None
    system_prompt: Optional[str] = None
    thought: Optional[str] = None
    action_type: Optional[str] = None
    tool_name: Optional[str] = None
    arguments: Optional[Dict[str, Any]] = None
    explanation: Optional[str] = None
    approval_status: str = "NOT_REQUIRED"
    exit_code: Optional[int] = None
    observation: Optional[Any] = None
    error: Optional[str] = None
    duration_ms: Optional[float] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ValidatedTraceRecord(BaseModel):
    task_id: str
    trace_id: str
    workspace_path: Optional[str] = None
    objective: Optional[str] = None
    status: str
    model_used: str
    prompt_version: str
    schema_version: str
    validation_status: ValidationStatus
    validation_errors: List[str] = Field(default_factory=list)
    turns: List[TraceTurn] = Field(default_factory=list)
    evidence_items: List[Dict[str, Any]] = Field(default_factory=list)
    verification_results: List[Dict[str, Any]] = Field(default_factory=list)
    has_unverified_claims: bool = False
    secret_detected: bool = False
    is_fine_tuning_eligible: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CandidateExample(BaseModel):
    example_id: str = Field(default_factory=lambda: f"ex_{uuid.uuid4().hex[:10]}")
    task_id: str
    trace_id: str
    step_id: Optional[str] = None
    turn_index: int
    source_workspace: str
    training_purpose: str = "workspace_step_decision"
    input_context: Dict[str, Any]
    target_decision: Dict[str, Any]
    target_format: str = "json_chat"
    review_state: ReviewState = ReviewState.PENDING_REVIEW
    reviewer_id: Optional[str] = None
    reviewer_decision: Optional[str] = None
    reviewer_notes: Optional[str] = None
    reviewed_at: Optional[str] = None
    provenance: Dict[str, Any] = Field(default_factory=dict)
    schema_version: str = Field(default_factory=lambda: agent_config.SCHEMA_VERSION)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DatasetPartitionManifest(BaseModel):
    manifest_id: str = Field(default_factory=lambda: f"manifest_{uuid.uuid4().hex[:8]}")
    schema_version: str = Field(default_factory=lambda: agent_config.SCHEMA_VERSION)
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_candidates_inspected: int
    total_approved: int
    total_pending_excluded: int
    total_rejected_excluded: int
    train_count: int
    validation_count: int
    test_count: int
    quarantined_evaluation_tasks: List[str] = Field(default_factory=list)
    train_task_ids: List[str] = Field(default_factory=list)
    validation_task_ids: List[str] = Field(default_factory=list)
    test_task_ids: List[str] = Field(default_factory=list)
    partition_leakage_detected: bool = False
    files: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


def _contains_unredacted_secret(text: str) -> bool:
    """Detects whether text contains raw secret patterns not replaced by [REDACTED_...]."""
    if not text:
        return False
    # Check for raw API keys or tokens
    for pattern in _SECRET_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            for m in matches:
                m_str = m[1] if isinstance(m, tuple) and len(m) > 1 else (m if isinstance(m, str) else str(m))
                if m_str and not m_str.startswith("[REDACTED"):
                    return True
    return False


class TraceValidator:
    """Validates execution traces for schema compliance, correlation, truthfulness, and privacy."""

    @staticmethod
    def validate_task_trace(
        task_id: str,
        trace_id: str,
        audit_records: List[Dict[str, Any]],
        evidence_items: Optional[List[Dict[str, Any]]] = None,
        plan_summary: Optional[Dict[str, Any]] = None,
        plan_objective: Optional[str] = None,
        plan_workspace: Optional[str] = None,
        plan_status: Optional[str] = None,
    ) -> ValidatedTraceRecord:
        validation_errors: List[str] = []
        secret_detected = False
        has_unverified_claims = False

        if not task_id or not str(task_id).strip():
            validation_errors.append("Missing required task_id")
        if not trace_id or not str(trace_id).strip():
            validation_errors.append("Missing required trace_id")

        if not audit_records:
            return ValidatedTraceRecord(
                task_id=task_id or "unknown",
                trace_id=trace_id or "unknown",
                status=plan_status or "UNKNOWN",
                model_used=agent_config.PLANNER_MODEL,
                prompt_version=agent_config.PROMPT_VERSION,
                schema_version=agent_config.SCHEMA_VERSION,
                validation_status=ValidationStatus.INCOMPLETE,
                validation_errors=["Trace contains zero audit records"],
            )

        # Correlation check: verify records belong to task_id and trace_id
        for idx, rec in enumerate(audit_records):
            rec_task = rec.get("task_id")
            rec_trace = rec.get("trace_id")
            if rec_task and rec_task != task_id:
                validation_errors.append(f"Mismatched task_id at record {idx}: '{rec_task}' != '{task_id}'")
            if rec_trace and rec_trace != trace_id:
                validation_errors.append(f"Mismatched trace_id at record {idx}: '{rec_trace}' != '{trace_id}'")

            # Check unredacted secret exposure in record
            rec_str = json.dumps(rec)
            if _contains_unredacted_secret(rec_str):
                secret_detected = True
                validation_errors.append(f"Unredacted secret pattern detected in audit record {idx}")

        # Check evidence items
        evidence_list = evidence_items or []
        for e_idx, evi in enumerate(evidence_list):
            evi_str = json.dumps(evi)
            if _contains_unredacted_secret(evi_str):
                secret_detected = True
                validation_errors.append(f"Unredacted secret pattern detected in evidence item {e_idx}")

        # Determine effective model, prompt_version, schema_version
        latest_rec = audit_records[-1]
        model_used = latest_rec.get("model_used") or agent_config.PLANNER_MODEL
        prompt_version = latest_rec.get("prompt_version") or agent_config.PROMPT_VERSION
        schema_version = latest_rec.get("schema_version") or agent_config.SCHEMA_VERSION

        # Determine task outcome
        effective_status = plan_status or latest_rec.get("status") or "UNKNOWN"

        # Verification extraction
        verification_results: List[Dict[str, Any]] = []
        for rec in audit_records:
            if rec.get("operation") == "run_verification":
                checks = rec.get("details", {}).get("checks", [])
                verification_results.extend(checks)

        for evi in evidence_list:
            if evi.get("fact_type") == "verification_assertion":
                obs = evi.get("observed_data")
                if isinstance(obs, dict) and obs not in verification_results:
                    verification_results.append(obs)

        # Truthful completion verification gate:
        # A task claiming COMPLETED must have passed verification checks.
        if effective_status == "COMPLETED":
            if not verification_results:
                has_unverified_claims = True
                validation_errors.append("Task claims COMPLETED but has zero verification checks recorded.")
            else:
                failed_checks = [c for c in verification_results if not c.get("passed", False)]
                if failed_checks:
                    has_unverified_claims = True
                    validation_errors.append(
                        f"Task claims COMPLETED but has {len(failed_checks)} failed verification assertion(s)."
                    )

        # Build turns from decide_next_action and execute_tool records
        turns: List[TraceTurn] = []
        turn_counter = 0
        for rec in audit_records:
            op = rec.get("operation", "")
            if op == "decide_next_action" or op.startswith("execute_tool"):
                turn_counter += 1
                details = rec.get("details", {})
                turns.append(
                    TraceTurn(
                        turn_index=turn_counter,
                        step_id=rec.get("step_id"),
                        operation=op,
                        model_used=rec.get("model_used") or model_used,
                        prompt_version=rec.get("prompt_version") or prompt_version,
                        schema_version=rec.get("schema_version") or schema_version,
                        input_prompt=details.get("input_prompt"),
                        system_prompt=details.get("system_prompt"),
                        thought=details.get("thought"),
                        action_type=details.get("action_type"),
                        tool_name=details.get("tool_name"),
                        arguments=details.get("arguments"),
                        explanation=details.get("explanation"),
                        approval_status=rec.get("approval_status", "NOT_REQUIRED"),
                        exit_code=rec.get("exit_code"),
                        observation=details.get("result") or details.get("observation"),
                        error=details.get("error") or rec.get("error_code"),
                        duration_ms=rec.get("duration_ms"),
                        timestamp=rec.get("timestamp", datetime.now(timezone.utc).isoformat()),
                    )
                )

        # Evaluate validation status
        if validation_errors:
            val_status = ValidationStatus.INVALID
        else:
            val_status = ValidationStatus.VALID

        is_eligible = (
            val_status == ValidationStatus.VALID
            and effective_status == "COMPLETED"
            and not has_unverified_claims
            and not secret_detected
            and len(turns) > 0
        )

        return ValidatedTraceRecord(
            task_id=task_id,
            trace_id=trace_id,
            workspace_path=plan_workspace,
            objective=plan_objective,
            status=effective_status,
            model_used=model_used,
            prompt_version=prompt_version,
            schema_version=schema_version,
            validation_status=val_status,
            validation_errors=validation_errors,
            turns=turns,
            evidence_items=evidence_list,
            verification_results=verification_results,
            has_unverified_claims=has_unverified_claims,
            secret_detected=secret_detected,
            is_fine_tuning_eligible=is_eligible,
        )


class CandidateExtractor:
    """Extracts candidate supervised instruction examples from eligible validated traces."""

    @staticmethod
    def extract_candidates(trace: ValidatedTraceRecord) -> List[CandidateExample]:
        """Extracts candidate examples. Fails closed if trace is not eligible."""
        if not trace.is_fine_tuning_eligible:
            return []

        candidates: List[CandidateExample] = []
        workspace_base = os.path.basename(trace.workspace_path) if trace.workspace_path else "workspace"

        for turn in trace.turns:
            if turn.operation == "decide_next_action":
                target_decision = {
                    "thought": turn.thought or "",
                    "action_type": turn.action_type or "TASK_COMPLETE",
                    "tool_name": turn.tool_name,
                    "arguments": turn.arguments or {},
                    "explanation": turn.explanation or "",
                }
            elif turn.operation.startswith("execute_tool"):
                tool = turn.tool_name or turn.operation.replace("execute_tool_", "")
                target_decision = {
                    "thought": turn.thought or f"Execute {tool}",
                    "action_type": "EXECUTE_TOOL",
                    "tool_name": tool,
                    "arguments": turn.arguments or {},
                    "explanation": turn.explanation or "",
                }
            else:
                continue

            # Build input context
            input_context = {
                "system_prompt": turn.system_prompt or "You are the DataPilot OS Autonomous Workspace Agent.",
                "user_objective": trace.objective or "",
                "workspace": workspace_base,
                "input_prompt": turn.input_prompt or f"Objective: {trace.objective}",
                "turn_index": turn.turn_index,
            }

            candidate = CandidateExample(
                task_id=trace.task_id,
                trace_id=trace.trace_id,
                step_id=turn.step_id,
                turn_index=turn.turn_index,
                source_workspace=trace.workspace_path or "default_workspace",
                training_purpose="workspace_step_decision",
                input_context=input_context,
                target_decision=target_decision,
                review_state=ReviewState.PENDING_REVIEW,  # Mandatory pending state
                provenance={
                    "model_used": turn.model_used,
                    "prompt_version": turn.prompt_version,
                    "schema_version": turn.schema_version,
                    "duration_ms": turn.duration_ms,
                    "verified": True,
                },
            )
            candidates.append(candidate)

        return candidates


class ReviewWorkflowManager:
    """Manages the human review workflow for candidate fine-tuning examples."""

    @staticmethod
    def record_review(
        candidate: CandidateExample,
        decision: ReviewState,
        reviewer_id: str,
        notes: str = "",
        allow_override: bool = False,
    ) -> CandidateExample:
        """Transitions a candidate example from PENDING_REVIEW to APPROVED or REJECTED."""
        if not reviewer_id or not str(reviewer_id).strip():
            raise ValueError("Reviewer ID is required to record a review decision.")

        if decision == ReviewState.PENDING_REVIEW:
            raise ValueError("Cannot explicitly set review state to PENDING_REVIEW.")

        if candidate.review_state != ReviewState.PENDING_REVIEW and not allow_override:
            raise ValueError(
                f"Candidate '{candidate.example_id}' has already been reviewed ({candidate.review_state.value}). "
                "Set allow_override=True to modify an existing decision."
            )

        candidate.review_state = decision
        candidate.reviewer_id = reviewer_id.strip()
        candidate.reviewer_decision = decision.value
        candidate.reviewer_notes = notes.strip()
        candidate.reviewed_at = datetime.now(timezone.utc).isoformat()
        return candidate


class DatasetPartitionExporter:
    """Exports approved examples into leakage-safe train/validation/test partitions with manifests."""

    @staticmethod
    def export_dataset(
        candidates: List[CandidateExample],
        output_dir: str,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        quarantined_task_ids: Optional[Set[str]] = None,
        quarantined_workspaces: Optional[Set[str]] = None,
    ) -> DatasetPartitionManifest:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        quarantined_tasks = set(quarantined_task_ids or set())
        quarantined_ws = set(quarantined_workspaces or set())

        total_inspected = len(candidates)
        approved_candidates: List[CandidateExample] = []
        pending_count = 0
        rejected_count = 0

        for cand in candidates:
            if cand.review_state == ReviewState.APPROVED:
                # Pre-export safety scan
                cand_str = cand.model_dump_json()
                if _contains_unredacted_secret(cand_str):
                    logger.warning(f"Excluding candidate {cand.example_id}: contains unredacted secret")
                    rejected_count += 1
                else:
                    approved_candidates.append(cand)
            elif cand.review_state == ReviewState.PENDING_REVIEW:
                pending_count += 1
            elif cand.review_state == ReviewState.REJECTED:
                rejected_count += 1

        # Group approved candidates by task_id to prevent intra-task leakage
        task_groups: Dict[str, List[CandidateExample]] = {}
        task_workspaces: Dict[str, str] = {}
        for cand in approved_candidates:
            task_groups.setdefault(cand.task_id, []).append(cand)
            task_workspaces[cand.task_id] = cand.source_workspace

        train_tasks: List[str] = []
        val_tasks: List[str] = []
        test_tasks: List[str] = []

        # Sort task IDs deterministically
        sorted_tasks = sorted(task_groups.keys())

        # First allocate quarantined evaluation tasks directly to test split
        remaining_tasks: List[str] = []
        for t in sorted_tasks:
            ws = task_workspaces.get(t, "")
            is_quarantined = (t in quarantined_tasks) or any(qw in ws for qw in quarantined_ws if qw)
            if is_quarantined:
                test_tasks.append(t)
            else:
                remaining_tasks.append(t)

        # Distribute remaining tasks according to ratios
        num_rem = len(remaining_tasks)
        if num_rem == 0:
            pass
        elif num_rem == 1:
            train_tasks.append(remaining_tasks[0])
        elif num_rem == 2:
            train_tasks.append(remaining_tasks[0])
            val_tasks.append(remaining_tasks[1])
        else:
            n_train = max(1, int(round(num_rem * train_ratio)))
            n_val = max(1, int(round(num_rem * val_ratio))) if num_rem > 2 else 1
            train_tasks.extend(remaining_tasks[:n_train])
            val_tasks.extend(remaining_tasks[n_train : n_train + n_val])
            test_tasks.extend(remaining_tasks[n_train + n_val :])

        # Verify zero leakage across task groups
        set_train = set(train_tasks)
        set_val = set(val_tasks)
        set_test = set(test_tasks)

        leakage_detected = bool(
            (set_train & set_val) or (set_train & set_test) or (set_val & set_test)
        )
        if leakage_detected:
            raise ValueError(
                f"Task partition leakage detected! Overlap: train&val={set_train & set_val}, train&test={set_train & set_test}"
            )

        # Workspace leakage check for quarantined workspaces
        train_ws = {task_workspaces[t] for t in train_tasks}
        for q_ws in quarantined_ws:
            if any(q_ws in tw for tw in train_ws if tw):
                leakage_detected = True
                raise ValueError(f"Quarantined workspace '{q_ws}' leaked into training partition!")

        # Serialize partition files
        train_examples = [ex for t in train_tasks for ex in task_groups[t]]
        val_examples = [ex for t in val_tasks for ex in task_groups[t]]
        test_examples = [ex for t in test_tasks for ex in task_groups[t]]

        def _format_for_sft(cand: CandidateExample, split_name: str) -> Dict[str, Any]:
            return {
                "example_id": cand.example_id,
                "task_id": cand.task_id,
                "trace_id": cand.trace_id,
                "step_id": cand.step_id,
                "split": split_name,
                "messages": [
                    {"role": "system", "content": cand.input_context.get("system_prompt", "")},
                    {"role": "user", "content": cand.input_context.get("input_prompt", "")},
                    {"role": "assistant", "content": json.dumps(cand.target_decision)},
                ],
                "metadata": {
                    "source_workspace": cand.source_workspace,
                    "training_purpose": cand.training_purpose,
                    "reviewer_id": cand.reviewer_id,
                    "reviewed_at": cand.reviewed_at,
                    "provenance": cand.provenance,
                },
            }

        files_meta: Dict[str, Dict[str, Any]] = {}
        for split_name, ex_list in [("train", train_examples), ("validation", val_examples), ("test", test_examples)]:
            file_path = out_path / f"{split_name}.jsonl"
            lines = [_format_for_sft(ex, split_name) for ex in ex_list]
            content = "\n".join(json.dumps(l) for l in lines)
            if content:
                content += "\n"
            file_path.write_text(content, encoding="utf-8")
            sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
            files_meta[f"{split_name}.jsonl"] = {
                "path": str(file_path),
                "record_count": len(lines),
                "sha256": sha,
            }

        manifest = DatasetPartitionManifest(
            total_candidates_inspected=total_inspected,
            total_approved=len(approved_candidates),
            total_pending_excluded=pending_count,
            total_rejected_excluded=rejected_count,
            train_count=len(train_examples),
            validation_count=len(val_examples),
            test_count=len(test_examples),
            quarantined_evaluation_tasks=list(quarantined_tasks),
            train_task_ids=train_tasks,
            validation_task_ids=val_tasks,
            test_task_ids=test_tasks,
            partition_leakage_detected=leakage_detected,
            files=files_meta,
        )

        manifest_file = out_path / "manifest.json"
        manifest_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

        return manifest
