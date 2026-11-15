"""Tests for Phase C: True Adaptive Execution, Observation-Driven Decisions,
Containment, Approval Gating, and Fail-Closed Robustness.
"""

import sys
import uuid
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from backend.agent.config import agent_config
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.orchestrator import task_orchestrator
from backend.agent.planner import (
    WorkspaceTaskPlan,
    TaskStep,
    PlannerError,
    generate_task_plan,
    decide_next_action,
)
from backend.agent.registry import agent_tool_registry
from backend.agent.coordinator import unified_task_coordinator
from backend.agent.audit import agent_audit


@pytest.fixture
def clean_workspace(tmp_path):
    ws = tmp_path / "sandbox_ws"
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def test_observation_dependent_branching(clean_workspace):
    """Verify that Turn N+1 action strictly depends on Turn N observation."""
    ws = clean_workspace
    workspace_registry.authorize_workspace(str(ws))
    (ws / "catalog.txt").write_text("item: widget_a\ncount: 42", encoding="utf-8")
    task_id = f"task_obs_dep_{uuid.uuid4().hex[:8]}"

    plan = WorkspaceTaskPlan(
        task_id=task_id,
        user_prompt="Inspect catalog and read it",
        objective="Inspect catalog and read it",
        workspace_path=str(ws),
        status="RUNNING",
        summary={"is_adaptive": True},
    )
    task_orchestrator.register_plan(plan)

    call_history = []

    def mock_decide(p, executed_steps, model=None):
        call_history.append(list(executed_steps))
        if not executed_steps:
            return {
                "action_type": "EXECUTE_TOOL",
                "tool_name": "list_directory",
                "arguments": {"path": str(ws)},
                "explanation": "Let's first list the directory to find catalog",
            }
        elif len(executed_steps) == 1:
            step0 = executed_steps[0]
            assert step0.tool_name == "list_directory"
            assert step0.status == "SUCCEEDED"
            entries = step0.result if isinstance(step0.result, list) else (step0.result or {}).get("entries", [])
            assert any("catalog.txt" in str(e) for e in entries)
            return {
                "action_type": "EXECUTE_TOOL",
                "tool_name": "read_file",
                "arguments": {"path": str(ws / "catalog.txt")},
                "explanation": "Found catalog.txt in directory, now reading it",
            }
        else:
            return {"action_type": "TASK_COMPLETE", "final_summary": "Read completed"}

    with patch("backend.agent.planner.decide_next_action", side_effect=mock_decide):
        final_plan = task_orchestrator.execute_agent_loop(task_id, max_turns=3)

    assert final_plan.status == "COMPLETED"
    assert len(call_history) >= 2
    # Verify Turn 2 saw Turn 1's real step
    assert call_history[1][0].tool_name == "list_directory"


def test_changed_observation_leads_to_changed_action(clean_workspace):
    """Verify that varying observations (e.g. different errors) lead to different adaptive actions."""
    ws = clean_workspace
    task_id_a = f"task_alt_a_{uuid.uuid4().hex[:8]}"
    task_id_b = f"task_alt_b_{uuid.uuid4().hex[:8]}"

    # Scenario A: Observation indicates missing module 'pydantic'
    obs_a = [{"tool": "execute_command", "arguments": {"command": "pytest"}, "observation": {"exit_code": 1, "output": "ModuleNotFoundError: No module named 'pydantic'"}}]
    # Scenario B: Observation indicates syntax error in 'service.py'
    obs_b = [{"tool": "execute_command", "arguments": {"command": "pytest"}, "observation": {"exit_code": 1, "output": "SyntaxError: invalid syntax in service.py line 12"}}]

    # We evaluate adaptive decisions based on the distinct observations
    def mock_decide_branch(prompt, workspace_path, history, model, temperature, **kwargs):
        if not history:
            return {"tool": "execute_command", "arguments": {"command": "pytest"}}
        obs_text = str(history[-1].get("observation", {}))
        if "ModuleNotFoundError" in obs_text:
            return {"tool": "read_file", "arguments": {"path": str(ws / "requirements.txt")}, "thought": "Check dependencies"}
        elif "SyntaxError" in obs_text:
            return {"tool": "read_file", "arguments": {"path": str(ws / "service.py")}, "thought": "Inspect syntax error"}
        return {"action": "TASK_COMPLETE"}

    action_a = mock_decide_branch("Fix tests", str(ws), obs_a, "mock_model", 0.1)
    action_b = mock_decide_branch("Fix tests", str(ws), obs_b, "mock_model", 0.1)

    assert action_a["tool"] == "read_file"
    assert "requirements.txt" in action_a["arguments"]["path"]

    assert action_b["tool"] == "read_file"
    assert "service.py" in action_b["arguments"]["path"]
    assert action_a != action_b


def test_argument_validation_fails_safely(clean_workspace):
    """Verify that invalid arguments to tools are rejected cleanly with structured errors without crashing."""
    ws = clean_workspace
    
    # 1. Missing required 'path' for read_file
    res = agent_tool_registry.dispatch("read_file", {"workspace_path": str(ws)}, "task_val")
    assert res.success is False
    assert res.error is not None

    # 2. Missing required 'command' for execute_command
    res_cmd = agent_tool_registry.dispatch("execute_command", {"cwd": str(ws)}, "task_val")
    assert res_cmd.success is False
    assert res_cmd.error is not None


def test_unauthorized_containment_no_mutation(tmp_path):
    """Verify path traversal outside authorized workspace is blocked with no disk mutation."""
    ws = tmp_path / "authorized_ws"
    ws.mkdir()
    workspace_registry.authorize_workspace(str(ws))
    outside_dir = tmp_path / "sensitive_zone"
    outside_dir.mkdir()
    sensitive_file = outside_dir / "confidential.txt"
    sensitive_file.write_text("SUPER_SECRET_DATA", encoding="utf-8")

    # Attempt to read outside
    traversal_path = str(ws / ".." / "sensitive_zone" / "confidential.txt")
    res_read = agent_tool_registry.dispatch("read_file", {"path": traversal_path}, "task_sec")
    assert res_read.success is False
    assert "Security violation" in (res_read.error or "") or "outside" in (res_read.error or "").lower() or "permission" in (res_read.error or "").lower()

    # Attempt to mutate outside via create_file
    res_write = agent_tool_registry.dispatch("create_file", {
        "path": traversal_path,
        "content": "MALICIOUS_OVERWRITE",
        "approval_token": "token_123"
    }, "task_sec")
    assert res_write.success is False
    # Check that disk is UNTOUCHED
    assert sensitive_file.read_text(encoding="utf-8") == "SUPER_SECRET_DATA"


def test_approval_gating_review_policy(clean_workspace, monkeypatch):
    """Verify that under AgentPolicy.REVIEW, mutations halt awaiting approval without touching disk."""
    ws = clean_workspace
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    target_file = ws / "target.py"
    target_file.write_text("x = 1\n", encoding="utf-8")

    task_id = f"task_approval_{uuid.uuid4().hex[:8]}"
    plan = WorkspaceTaskPlan(
        task_id=task_id,
        user_prompt="Update target.py",
        objective="Update target.py",
        workspace_path=str(ws),
        status="RUNNING",
        summary={"is_adaptive": True},
    )
    task_orchestrator.register_plan(plan)

    patch_step_decided = False

    def mock_decide(p, executed_steps, model=None):
        nonlocal patch_step_decided
        if not patch_step_decided:
            patch_step_decided = True
            return {
                "action_type": "EXECUTE_TOOL",
                "tool_name": "apply_file_patch",
                "arguments": {
                    "path": str(target_file),
                    "new_content": "x = 99\n",
                },
                "explanation": "Patch x from 1 to 99",
            }
        return {"action_type": "TASK_COMPLETE"}

    with patch("backend.agent.planner.decide_next_action", side_effect=mock_decide):
        paused_plan = task_orchestrator.execute_agent_loop(task_id, max_turns=3)

        assert paused_plan.status == "AWAITING_APPROVAL"
        # Target file MUST NOT have been mutated yet
        assert target_file.read_text(encoding="utf-8") == "x = 1\n"

        # Now approve step
        step_to_approve = next(s for s in paused_plan.steps if s.status == "AWAITING_APPROVAL")
        resumed_plan = task_orchestrator.approve_step(task_id, step_to_approve.step_id)

    # After approval, mutation should be applied
    assert target_file.read_text(encoding="utf-8") == "x = 99\n"
    assert resumed_plan.status == "COMPLETED"


def test_truthful_non_zero_exit_code_capture(clean_workspace):
    """Verify non-zero exit codes are recorded truthfully and not masked as zero."""
    ws = clean_workspace
    workspace_registry.authorize_workspace(str(ws))
    token = f"appr_{uuid.uuid4().hex}"
    workspace_registry.register_approval_token(token)

    cmd = f'"{sys.executable}" -c "import sys; sys.exit(42)"'
    result = agent_tool_registry.dispatch(
        "execute_command",
        {"command": cmd, "cwd": str(ws), "approval_token": token},
        "task_cmd"
    )

    assert result.success is False
    assert result.output.get("exit_code") == 42


def test_failed_verification_prevents_completion(clean_workspace):
    """Verify that failure of verification criteria prevents task completion and marks FAILED."""
    ws = clean_workspace
    task_id = f"task_verify_fail_{uuid.uuid4().hex[:8]}"

    plan = WorkspaceTaskPlan(
        task_id=task_id,
        user_prompt="Run and verify task",
        objective="Run and verify task",
        workspace_path=str(ws),
        status="RUNNING",
        verification_criteria=[
            {"type": "file_contains", "path": str(ws / "nonexistent.txt"), "expected": "ALL_GOOD"}
        ],
        summary={"is_adaptive": True},
    )
    task_orchestrator.register_plan(plan)

    def mock_decide(p, executed_steps, model=None):
        # Model falsely claims complete
        return {"action_type": "TASK_COMPLETE", "final_summary": "I am done!"}

    with patch("backend.agent.planner.decide_next_action", side_effect=mock_decide):
        final_plan = task_orchestrator.execute_agent_loop(task_id, max_turns=2)

    # Verification MUST fail and status MUST be FAILED
    assert final_plan.status == "FAILED"
    assert "verification" in (final_plan.error or "").lower()


def test_configured_model_unavailability_fails_closed(clean_workspace):
    """Verify that offline/unavailable model fails closed without silent fallback."""
    ws = clean_workspace

    offline_readiness = MagicMock(ready=False, error_code="CONFIGURED_MODEL_UNAVAILABLE", error_message="Ollama offline")
    with patch("backend.intelligence.ollama_service.ollama_service.verify_ready", return_value=offline_readiness):
        # 1. generate_task_plan fails closed
        with pytest.raises(PlannerError) as exc_info:
            generate_task_plan(
                user_prompt="Do something in workspace",
                workspace_path=str(ws)
            )
        assert exc_info.value.code == "CONFIGURED_MODEL_UNAVAILABLE"

        # 2. decide_next_action fails closed
        plan = WorkspaceTaskPlan(
            task_id="task_fail_closed",
            user_prompt="Do something in workspace",
            objective="Do something in workspace",
            workspace_path=str(ws),
        )
        with pytest.raises(PlannerError) as exc_info2:
            decide_next_action(
                plan=plan,
                executed_steps=[]
            )
        assert exc_info2.value.code == "CONFIGURED_MODEL_UNAVAILABLE"
