"""
DataPilot OS — Workspace Agent Task Orchestrator.
Coordinates multi-step task execution, step approvals, file backups for rollback,
cancellation, verification, and honest task summary reporting.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from backend.agent.audit import agent_audit
from backend.agent.config import agent_config
from backend.agent.permissions import (
    AgentAction,
    AgentPolicy,
    BoundApproval,
    CapabilityGrant,
    CapabilityType,
    PermissionDeniedError,
    hash_tool_arguments,
    workspace_registry,
)
from backend.agent.planner import TaskStep, WorkspaceTaskPlan
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.agent import tools
from backend.agent.execution_context import ExternalToolSource, make_execution_context
from backend.core.execution_trace import resolve_origin, sanitize_for_trace, trace_event

logger = logging.getLogger(__name__)


class TaskOrchestrator:
    def __init__(self):
        self._tasks: Dict[str, WorkspaceTaskPlan] = {}

    def register_plan(self, plan: WorkspaceTaskPlan) -> WorkspaceTaskPlan:
        self._tasks[plan.task_id] = plan
        if plan.is_ambiguous or plan.status == "NEEDS_CLARIFICATION":
            plan.status = "NEEDS_CLARIFICATION"
            return plan
        # Evaluate initial state
        has_approval_needed = any(s.requires_approval and s.status == "PENDING" for s in plan.steps)
        if has_approval_needed:
            plan.status = "AWAITING_APPROVAL"
            for s in plan.steps:
                if s.requires_approval and s.status == "PENDING":
                    s.status = "AWAITING_APPROVAL"
        return plan

    def get_task(self, task_id: str) -> Optional[WorkspaceTaskPlan]:
        return self._tasks.get(task_id)

    def execute_task(self, task_id: str) -> WorkspaceTaskPlan:
        """Executes or resumes a registered task plan."""
        plan = self._tasks.get(task_id)
        if not plan:
            raise ValueError(f"Task '{task_id}' not found.")

        if plan.is_ambiguous or plan.status == "NEEDS_CLARIFICATION":
            plan.status = "NEEDS_CLARIFICATION"
            plan.error = plan.clarification_needed or "Task requires clarification before execution."
            return plan

        if plan.summary.get("is_adaptive") and not plan.steps:
            return plan

        plan.status = "EXECUTING"
        files_inspected = set(plan.summary.get("files_inspected", []))
        files_changed = set(plan.summary.get("files_changed", []))
        commands_executed = list(plan.summary.get("commands_executed", []))
        unresolved_errors = list(plan.summary.get("unresolved_errors", []))

        for step in plan.steps:
            if step.status in ("SUCCEEDED", "FAILED", "SKIPPED", "CANCELLED"):
                continue

            # If step requires approval and hasn't been approved yet, pause
            if step.requires_approval:
                step.status = "AWAITING_APPROVAL"
                plan.status = "AWAITING_APPROVAL"
                self._update_summary(plan, files_inspected, files_changed, commands_executed, unresolved_errors)
                return plan

            step.status = "RUNNING"
            tool_name = step.tool_name
            args = step.arguments.copy()

            tool_obj = agent_tool_registry.get(tool_name)
            category = tool_obj.category if tool_obj else None

            # Execute tool
            res = self._dispatch_tool(tool_name, args, task_id)

            if res.success:
                step.status = "SUCCEEDED"
                step.result = res.output
                try:
                    from backend.agent.coordinator import unified_task_coordinator
                    from backend.agent.evidence import EvidenceConfidence
                    ledger = unified_task_coordinator.get_ledger(plan.task_id, trace_id=getattr(plan, "trace_id", None))
                    proposed_p = step.arguments.get("path") or step.arguments.get("workspace_path") or step.arguments.get("cwd")
                    obs_payload = {
                        "step_id": step.step_id,
                        "result": step.result,
                        "authorized_root": workspace_registry.get_active_workspace(),
                        "proposed_path": proposed_p,
                        "resolved_path": res.path,
                    }
                    ledger.record(
                        fact_type=f"tool_{step.tool_name}",
                        domain="WORKSPACE",
                        source=str(res.path or proposed_p or step.arguments.get("command") or step.tool_name),
                        observed_data=obs_payload,
                        confidence=EvidenceConfidence.OBSERVED,
                        step_id=step.step_id,
                        trace_id=getattr(plan, "trace_id", None),
                    )
                except Exception as e:
                    logger.warning("LEDGER EXCEPTION: %s", sanitize_for_trace(repr(e)))
                    trace_event(
                        "orchestrator.ledger_error",
                        level=logging.WARNING,
                        origin=resolve_origin(e),
                        msg=repr(e),
                    )
                agent_audit.log(
                    task_id=plan.task_id,
                    trace_id=getattr(plan, "trace_id", None),
                    step_id=step.step_id,
                    operation=f"execute_tool_{step.tool_name}",
                    status="SUCCESS",
                    details={
                        "tool_name": step.tool_name,
                        "arguments": step.arguments,
                        "resolved_path": res.path,
                        "result": step.result,
                    },
                )
                if category == ToolCategory.READ_ONLY:
                    if res.path:
                        files_inspected.add(res.path)
                elif category == ToolCategory.WORKSPACE_WRITE:
                    if res.path:
                        files_changed.add(res.path)
                elif category == ToolCategory.DESTRUCTIVE:
                    if res.path:
                        files_changed.add(f"[DELETED] {res.path}")
                elif category == ToolCategory.EXECUTE_COMMAND:
                    commands_executed.append({
                        "command": args.get("command"),
                        "exit_code": (res.output or {}).get("exit_code"),
                        "duration_ms": (res.output or {}).get("duration_ms"),
                    })
            else:
                step.status = "FAILED"
                step.result = res.output
                step.error = res.error or res.error_code
                try:
                    from backend.agent.coordinator import unified_task_coordinator
                    from backend.agent.evidence import EvidenceConfidence
                    ledger = unified_task_coordinator.get_ledger(plan.task_id, trace_id=getattr(plan, "trace_id", None))
                    proposed_p = step.arguments.get("path") or step.arguments.get("workspace_path") or step.arguments.get("cwd")
                    obs_payload = {
                        "step_id": step.step_id,
                        "error": step.error,
                        "result": step.result,
                        "authorized_root": workspace_registry.get_active_workspace(),
                        "proposed_path": proposed_p,
                        "resolved_path": res.path,
                    }
                    ledger.record(
                        fact_type=f"tool_failure_{step.tool_name}",
                        domain="WORKSPACE",
                        source=str(res.path or proposed_p or step.arguments.get("command") or step.tool_name),
                        observed_data=obs_payload,
                        confidence=EvidenceConfidence.OBSERVED,
                        step_id=step.step_id,
                        trace_id=getattr(plan, "trace_id", None),
                    )
                except Exception as e:
                    logger.warning("LEDGER EXCEPTION: %s", sanitize_for_trace(repr(e)))
                    trace_event(
                        "orchestrator.ledger_error",
                        level=logging.WARNING,
                        origin=resolve_origin(e),
                        msg=repr(e),
                    )
                agent_audit.log(
                    task_id=plan.task_id,
                    trace_id=getattr(plan, "trace_id", None),
                    step_id=step.step_id,
                    operation=f"execute_tool_{step.tool_name}",
                    status="FAILED",
                    details={
                        "tool_name": step.tool_name,
                        "arguments": step.arguments,
                        "resolved_path": res.path,
                        "error": step.error,
                        "result": step.result,
                    },
                )
                if category == ToolCategory.EXECUTE_COMMAND and res.output:
                    commands_executed.append({
                        "command": args.get("command"),
                        "exit_code": (res.output or {}).get("exit_code"),
                        "duration_ms": (res.output or {}).get("duration_ms"),
                    })
                unresolved_errors.append(f"Step {step.step_id} ({tool_name}) failed: {step.error}")
                if plan.summary.get("is_adaptive"):
                    # In adaptive mode, an intermediate step failure is an observation for the model.
                    # Stop executing remaining speculative steps and yield back to the adaptive loop.
                    self._update_summary(plan, files_inspected, files_changed, commands_executed, unresolved_errors)
                    return plan

                plan.status = "FAILED"
                plan.error = step.error
                self._update_summary(plan, files_inspected, files_changed, commands_executed, unresolved_errors)
                return plan

        # In adaptive loop, verification is handled at the TASK_COMPLETE loop termination gate
        if plan.summary.get("is_adaptive"):
            self._update_summary(plan, files_inspected, files_changed, commands_executed, unresolved_errors)
            return plan

        # Run verification checks if steps succeeded
        checks_passed = []
        if plan.verification_criteria:
            plan.status = "VERIFYING"
            v_res = tools.run_verification(
                task_id,
                self._authorize_read_verification(plan),
                trace_id=getattr(plan, "trace_id", None),
            )
            checks_passed = (v_res.output or {}).get("checks", [])
            try:
                from backend.agent.coordinator import unified_task_coordinator
                from backend.agent.evidence import EvidenceConfidence
                ledger = unified_task_coordinator.get_ledger(plan.task_id, trace_id=getattr(plan, "trace_id", None))
                for chk in checks_passed:
                    ledger.record(
                        fact_type="verification_assertion",
                        domain="WORKSPACE",
                        source=chk.get("description", "verification"),
                        observed_data=chk,
                        confidence=EvidenceConfidence.OBSERVED,
                        trace_id=getattr(plan, "trace_id", None),
                    )
            except Exception:
                pass
            if not v_res.success:
                failures = [c for c in (v_res.output or {}).get("checks", []) if not c.get("passed")]
                repair_attempts = plan.summary.get("repair_attempts", 0)
                if repair_attempts < agent_config.MAX_REPAIR_ATTEMPTS:
                    logger.info(f"Task {task_id}: Verification failed. Attempting bounded repair (attempt {repair_attempts + 1}/{agent_config.MAX_REPAIR_ATTEMPTS})...")
                    plan.summary["repair_attempts"] = repair_attempts + 1
                    try:
                        from backend.agent.planner import generate_repair_steps
                        repair_steps = generate_repair_steps(plan, failures)
                        if repair_steps:
                            plan.steps.extend(repair_steps)
                            plan.status = "EXECUTING"
                            self._update_summary(plan, files_inspected, files_changed, commands_executed, unresolved_errors, checks_passed)
                            has_approval_needed = any(s.requires_approval and s.status == "PENDING" for s in repair_steps)
                            if has_approval_needed:
                                plan.status = "AWAITING_APPROVAL"
                                return plan
                            return self.execute_task(task_id)
                    except Exception as e:
                        logger.warning(f"Repair attempt failed: {e}")
                        unresolved_errors.append(f"Repair proposal failed: {str(e)}")

                plan.status = "FAILED"
                plan.error = "One or more verification checks failed."
                unresolved_errors.append("Verification failed.")
            else:
                plan.status = "COMPLETED"
        else:
            plan.status = "COMPLETED"

        self._update_summary(plan, files_inspected, files_changed, commands_executed, unresolved_errors, checks_passed)
        return plan

    def execute_agent_loop(self, task_id: str, max_turns: Optional[int] = None) -> WorkspaceTaskPlan:
        """Executes an adaptive model-driven agent loop.
        The agent iteratively:
        1. Executes pending steps or asks the configured LLM to choose the next action based on observed evidence.
        2. Validates the action against tool registry and security boundaries.
        3. Pauses at approval gates for write/command operations under REVIEW policy.
        4. Executes approved / read-only tools and records immutable evidence into EvidenceLedger.
        5. Repeats until model decides TASK_COMPLETE, NEEDS_CLARIFICATION, approval pause, or turn limit reached.
        6. Independently verifies the final state against verification criteria.
        """
        plan = self._tasks.get(task_id)
        if not plan:
            raise ValueError(f"Task '{task_id}' not found.")

        if plan.is_ambiguous or plan.status == "NEEDS_CLARIFICATION":
            plan.status = "NEEDS_CLARIFICATION"
            plan.error = plan.clarification_needed or "Task requires clarification before execution."
            return plan

        plan.summary["is_adaptive"] = True
        turn_budget = max_turns or plan.summary.get("turn_budget") or agent_config.MAX_AGENT_TURNS
        plan.summary["turn_budget"] = turn_budget
        turns_executed = plan.summary.get("turns_executed", 0)

        # 1. Execute any currently pending steps first
        plan = self.execute_task(task_id)
        if plan.status in ("AWAITING_APPROVAL", "NEEDS_CLARIFICATION", "CANCELLED"):
            return plan
        if plan.status == "FAILED" and not plan.summary.get("is_adaptive"):
            return plan

        # 2. Enter model-driven adaptive loop
        import backend.agent.planner as planner_module

        while turns_executed < turn_budget:
            turns_executed += 1
            plan.summary["turns_executed"] = turns_executed

            # Mark any unexecuted speculative steps from an initial plan as SKIPPED
            for st in plan.steps:
                if st.status == "PENDING":
                    st.status = "SKIPPED"

            try:
                decision = planner_module.decide_next_action(plan, plan.steps)
            except Exception as exc:
                err_msg = getattr(exc, "message", str(exc))
                plan.status = "FAILED"
                plan.error = err_msg
                plan.summary.setdefault("unresolved_errors", []).append(f"Model decision failed: {err_msg}")
                agent_audit.log(
                    task_id=plan.task_id,
                    trace_id=getattr(plan, "trace_id", None),
                    operation="decide_next_action",
                    status="FAILED",
                    details={"error": err_msg},
                )
                return plan

            action_type = decision.get("action_type", "TASK_COMPLETE")

            if action_type == "TASK_COMPLETE":
                if decision.get("final_summary"):
                    plan.summary["final_summary"] = decision["final_summary"]
                if decision.get("verification_criteria"):
                    existing_crit = plan.verification_criteria or []
                    for c in decision["verification_criteria"]:
                        if c not in existing_crit:
                            existing_crit.append(c)
                    plan.verification_criteria = existing_crit

                # Run independent verification against all criteria
                if plan.verification_criteria:
                    v_res = tools.run_verification(
                        task_id,
                        self._authorize_read_verification(plan),
                        trace_id=getattr(plan, "trace_id", None),
                    )
                    try:
                        from backend.agent.coordinator import unified_task_coordinator
                        from backend.agent.evidence import EvidenceConfidence
                        ledger = unified_task_coordinator.get_ledger(plan.task_id, trace_id=getattr(plan, "trace_id", None))
                        for chk in (v_res.output or {}).get("checks", []):
                            ledger.record(
                                fact_type="verification_assertion",
                                domain="WORKSPACE",
                                source=chk.get("description", "verification"),
                                observed_data=chk,
                                confidence=EvidenceConfidence.OBSERVED,
                                trace_id=getattr(plan, "trace_id", None),
                            )
                    except Exception:
                        pass
                    if not v_res.success:
                        failed_details = [
                            c.get("error") or c.get("description")
                            for c in (v_res.output or {}).get("checks", [])
                            if not c.get("passed", True)
                        ]
                        repair_attempts = plan.summary.get("repair_attempts", 0)
                        if repair_attempts < agent_config.MAX_REPAIR_ATTEMPTS and turns_executed < turn_budget:
                            plan.summary["repair_attempts"] = repair_attempts + 1
                            v_step = TaskStep(
                                step_id=f"step_verif_{len(plan.steps) + 1}_{uuid.uuid4().hex[:4]}",
                                tool_name="verification_failure",
                                arguments={"failed_checks": failed_details},
                                explanation="Independent verification checks failed",
                                status="FAILED",
                                error="; ".join(failed_details),
                            )
                            plan.steps.append(v_step)
                            continue
                        else:
                            plan.status = "FAILED"
                            plan.error = "Final verification checks failed."
                            plan.summary.setdefault("unresolved_errors", []).extend(
                                [f"Verification failure: {d}" for d in failed_details if d]
                            )
                    else:
                        plan.status = "COMPLETED"
                else:
                    plan.status = "COMPLETED"
                break

            if action_type == "NEEDS_CLARIFICATION":
                plan.status = "NEEDS_CLARIFICATION"
                plan.clarification_needed = decision.get("clarification_needed") or "The model requested clarification."
                return plan

            if action_type == "EXECUTE_TOOL":
                tool_name = decision.get("tool_name")
                raw_args = decision.get("arguments", {})
                explanation = decision.get("explanation", "")

                if not agent_tool_registry.is_valid_tool(tool_name):
                    plan.summary["final_summary"] = decision.get("final_summary") or "Model concluded tasks."
                    break

                from backend.agent.planner import _prepare_step_arguments
                args = _prepare_step_arguments(tool_name, raw_args, plan.workspace_path)

                policy = workspace_registry.get_policy()
                requires_approval = agent_tool_registry.evaluate_step_approval(tool_name, policy)

                new_step = TaskStep(
                    step_id=f"step_{len(plan.steps) + 1}_{uuid.uuid4().hex[:4]}",
                    tool_name=tool_name,
                    arguments=args,
                    explanation=explanation,
                    requires_approval=requires_approval,
                    status="AWAITING_APPROVAL" if requires_approval else "PENDING",
                )
                plan.steps.append(new_step)

                # Resume execution through execute_task to handle approval and rollback backups
                plan = self.execute_task(task_id)
                if plan.status in ("AWAITING_APPROVAL", "CANCELLED"):
                    return plan

        if turns_executed >= turn_budget and plan.status not in ("COMPLETED", "AWAITING_APPROVAL"):
            logger.warning(f"Task {task_id}: Agent reached max turn budget ({turn_budget}).")
            plan.summary["turn_limit_reached"] = True
            plan.status = "FAILED"
            if not plan.error:
                plan.error = f"Agent reached max turn budget ({turn_budget}) without completing task."

        return plan

    def approve_step(self, task_id: str, step_id: str) -> WorkspaceTaskPlan:
        """Approves a pending step by generating and consuming a valid approval token, then resuming execution."""
        plan = self._tasks.get(task_id)
        if not plan:
            raise ValueError(f"Task '{task_id}' not found.")

        target_step = None
        for step in plan.steps:
            if step.step_id == step_id:
                target_step = step
                break

        if not target_step:
            raise ValueError(f"Step '{step_id}' not found in task '{task_id}'.")

        token = f"approval_{uuid.uuid4().hex}"
        workspace_registry.register_approval_token(token)
        target_step.arguments["approval_token"] = token
        target_step.requires_approval = False
        target_step.status = "PENDING"

        agent_audit.log(
            task_id=task_id,
            trace_id=getattr(plan, "trace_id", None),
            step_id=step_id,
            operation="approve_step",
            approval_status="APPROVED",
            status="SUCCESS",
        )

        # Resume task execution
        if plan.summary.get("is_adaptive"):
            return self.execute_agent_loop(task_id)
        return self.execute_task(task_id)

    def reject_step(self, task_id: str, step_id: str, reason: str = "") -> WorkspaceTaskPlan:
        """Rejects a step, stopping task execution."""
        plan = self._tasks.get(task_id)
        if not plan:
            raise ValueError(f"Task '{task_id}' not found.")

        for step in plan.steps:
            if step.step_id == step_id:
                step.status = "FAILED"
                step.error = f"Rejected by user: {reason or 'Operation not approved.'}"
                break

        plan.status = "FAILED"
        plan.error = f"Task halted: Step '{step_id}' was rejected by user."
        curr_unresolved = list(plan.summary.get("unresolved_errors", []))
        curr_unresolved.append(plan.error)
        plan.summary["unresolved_errors"] = curr_unresolved

        agent_audit.log(
            task_id=task_id,
            trace_id=getattr(plan, "trace_id", None),
            step_id=step_id,
            operation="reject_step",
            approval_status="REJECTED",
            status="HALTED",
            details={"step_id": step_id, "reason": reason},
        )
        return plan

    def cancel_task(self, task_id: str) -> WorkspaceTaskPlan:
        """Cancels an active task and any subprocess currently running."""
        plan = self._tasks.get(task_id)
        if not plan:
            raise ValueError(f"Task '{task_id}' not found.")

        tools.cancel_running_command(task_id)

        for step in plan.steps:
            if step.status in ("PENDING", "AWAITING_APPROVAL", "RUNNING"):
                step.status = "CANCELLED"

        plan.status = "CANCELLED"
        plan.error = "Task cancelled by user."
        agent_audit.log(
            task_id=task_id,
            trace_id=getattr(plan, "trace_id", None),
            operation="cancel_task",
            status="CANCELLED",
        )
        return plan

    def rollback_task(self, task_id: str) -> bool:
        """Roll back only committed, verified durable effects for this task."""
        plan = self._tasks.get(task_id)
        if not plan:
            return False
        from pathlib import Path
        from backend.agent.effect_journal import EffectJournal
        from backend.agent.file_effects import FileEffectCoordinator
        from backend.agent.quarantine import QuarantineManager
        from backend.agent.security import revalidate_path_containment

        try:
            authorized = workspace_registry.get_authorized_workspaces()
            workspace = revalidate_path_containment(plan.workspace_path, authorized)
            state_root = Path(workspace) / ".datapilot"
            db_path = state_root / "effects.db"
            if not db_path.exists():
                return False
            journal = EffectJournal(db_path)
            effects = journal.list_for_run(task_id)
            if not effects:
                return False
            file_effects = FileEffectCoordinator(state_root)
            quarantine = QuarantineManager(state_root / "trash", journal)
            for effect in reversed(effects):
                if effect["effect_class"] != "reversible":
                    return False
                if effect["state"] == "ROLLED_BACK":
                    continue
                if effect["state"] not in {"COMMITTED", "ROLLBACK_FAILED"}:
                    return False
                if effect["tool_name"] == "quarantine_path":
                    quarantine.restore(effect["effect_id"], authorized_roots=authorized)
                elif str(effect["tool_name"]).startswith("file_"):
                    file_effects.rollback(effect["effect_id"], authorized_roots=authorized)
                else:
                    return False
            rolled_back = True
        except Exception as exc:
            logger.error("Durable rollback failed for task '%s': %s", task_id, exc)
            rolled_back = False

        agent_audit.log(
            task_id=task_id,
            trace_id=getattr(plan, "trace_id", None) if plan else None,
            operation="rollback_task",
            status="SUCCESS" if rolled_back else "FAILED",
        )
        return rolled_back

    def _dispatch_tool(self, tool_name: str, args: Dict[str, Any], task_id: str) -> tools.ToolResult:
        """Dispatches tool execution dynamically via the agent tool capability registry."""
        execution_context = make_execution_context(
            ExternalToolSource.LEGACY_PLAN,
            task_id,
            approval_token=str(args.get("approval_token")) if args.get("approval_token") else None,
        )
        return agent_tool_registry.dispatch(
            tool_name,
            args,
            task_id,
            execution_context=execution_context,
        )

    def _authorize_read_verification(self, plan: WorkspaceTaskPlan) -> List[Dict[str, Any]]:
        """Bind verification checks to the already-authorized workspace.

        Read checks get a READ grant. A process check is bound only when it
        exactly re-runs a command step that already succeeded, so verification
        can never smuggle in a command the run never executed.
        """
        checks = [dict(check) for check in plan.verification_criteria]
        read_checks = [check for check in checks if check.get("type", "file_exists") in {"file_exists", "file_contains"}]
        process_checks = [check for check in checks if check.get("type") == "command_exit_zero"]

        workspace_path = plan.workspace_path or workspace_registry.get_active_workspace()
        if not workspace_path:
            return checks

        plan_version = str(plan.summary.setdefault("verification_plan_version", f"workspace-{plan.task_id}"))

        if read_checks:
            grant = workspace_registry.register_capability_grant(CapabilityGrant(
                grant_id=f"verification-read-{uuid.uuid4().hex}",
                task_id=plan.task_id,
                capability=CapabilityType.READ,
                scope_path=workspace_path,
            ))
            for check in read_checks:
                check_type = check.get("type", "file_exists")
                normalized_args = {"path": str(check.get("path", ""))}
                if check_type == "file_contains":
                    normalized_args["expected"] = str(check.get("expected", ""))
                approval = workspace_registry.register_bound_approval(BoundApproval(
                    token=f"verification-read-{uuid.uuid4().hex}",
                    task_id=plan.task_id,
                    plan_version=plan_version,
                    tool_id=f"verification_{check_type}",
                    arguments_hash=hash_tool_arguments(normalized_args),
                    grant_ids=(grant.grant_id,),
                    expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
                ))
                check.update({
                    "plan_version": plan_version,
                    "grant_ids": [grant.grant_id],
                    "approval_token": approval.token,
                })

        if process_checks:
            executed_commands = {
                (str(step.arguments.get("command", "")), str(step.arguments.get("cwd") or workspace_path))
                for step in plan.steps
                if step.tool_name == "execute_command" and step.status == "SUCCEEDED"
            }
            process_grant: Optional[CapabilityGrant] = None
            for check in process_checks:
                cmd = str(check.get("command", ""))
                cwd = str(check.get("cwd") or workspace_registry.get_active_workspace() or "")
                if (cmd, cwd) not in executed_commands:
                    continue
                if process_grant is None:
                    process_grant = workspace_registry.register_capability_grant(CapabilityGrant(
                        grant_id=f"verification-process-{uuid.uuid4().hex}",
                        task_id=plan.task_id,
                        capability=CapabilityType.PROCESS,
                        scope_path=workspace_path,
                    ))
                normalized_args = {"type": "command_exit_zero", "command": cmd, "cwd": cwd}
                approval = workspace_registry.register_bound_approval(BoundApproval(
                    token=f"verification-process-{uuid.uuid4().hex}",
                    task_id=plan.task_id,
                    plan_version=plan_version,
                    tool_id="run_verification",
                    arguments_hash=hash_tool_arguments(normalized_args),
                    grant_ids=(process_grant.grant_id,),
                    expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
                ))
                check.update({
                    "plan_version": plan_version,
                    "grant_ids": [process_grant.grant_id],
                    "approval_token": approval.token,
                })
        return checks

    def _update_summary(
        self,
        plan: WorkspaceTaskPlan,
        files_inspected: set,
        files_changed: set,
        commands_executed: list,
        unresolved_errors: list,
        checks_passed: list = None,
    ) -> None:
        plan.summary.update({
            "files_inspected": sorted(list(files_inspected)),
            "files_changed": sorted(list(files_changed)),
            "commands_executed": commands_executed,
            "checks_passed": checks_passed or plan.summary.get("checks_passed", []),
            "unresolved_errors": unresolved_errors,
            "repair_attempts": plan.summary.get("repair_attempts", 0),
        })


# Singleton orchestrator
task_orchestrator = TaskOrchestrator()
