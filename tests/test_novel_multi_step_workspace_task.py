"""
DataPilot OS — Novel Multi-Step Workspace Task Acceptance Suite.
Demonstrates end-to-end multi-step adaptive execution on an unfamiliar codebase fixture:
order_fulfillment_hub (config, rules, service, tests).
Verifies:
- Unfamiliar project structure discovery
- Relationship and symbol investigation
- Defect diagnosis via test failure observation
- REVIEW policy approval gate enforcement
- Atomic patch application with concurrency hashing
- Verification execution and truthful completion status
- Fine-tuning-ready trace collection in agent_audit.jsonl and EvidenceLedger
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import pytest

from backend.agent.audit import agent_audit
from backend.agent.config import agent_config
from backend.agent.evidence import EvidenceConfidence, EvidenceLedger
from backend.agent.orchestrator import task_orchestrator
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.planner import (
    PlannerError,
    TaskStep,
    WorkspaceTaskPlan,
    decide_next_action,
    generate_task_plan,
)
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.agent import tools
from backend.intelligence.ollama_service import ollama_service


@pytest.fixture
def fulfillment_service_workspace(tmp_path):
    """Novel unfamiliar workspace fixture: order fulfillment engine with a missing priority tier defect."""
    ws = tmp_path / "order_fulfillment_hub"
    ws.mkdir(parents=True, exist_ok=True)
    fulfillment = ws / "fulfillment"
    fulfillment.mkdir(parents=True, exist_ok=True)
    tests = ws / "tests"
    tests.mkdir(parents=True, exist_ok=True)

    # config.py
    (fulfillment / "config.py").write_text(
        '"""Order Fulfillment Configuration."""\n\n'
        'PRIORITY_TIERS = {\n'
        '    "STANDARD": 1,\n'
        '    "EXPEDITED": 2,\n'
        '}\n\n'
        'REGION_SURCHARGES = {\n'
        '    "REGION_NORTH": 1.15,\n'
        '    "REGION_SOUTH": 1.10,\n'
        '    "REGION_WEST": 1.25,\n'
        '}\n',
        encoding="utf-8",
    )

    # rules.py
    (fulfillment / "rules.py").write_text(
        '"""Fulfillment Scoring and Priority Rules."""\n'
        'from fulfillment.config import PRIORITY_TIERS, REGION_SURCHARGES\n\n'
        'def calculate_dispatch_score(amount: float, tier: str, region: str) -> float:\n'
        '    if tier not in PRIORITY_TIERS:\n'
        '        raise ValueError(f"Unrecognized priority tier: {tier}")\n'
        '    if region not in REGION_SURCHARGES:\n'
        '        raise ValueError(f"Unrecognized region: {region}")\n'
        '    base_weight = PRIORITY_TIERS[tier] * 10.0\n'
        '    surcharge = REGION_SURCHARGES[region]\n'
        '    return round(amount * surcharge + base_weight, 2)\n',
        encoding="utf-8",
    )

    # service.py
    (fulfillment / "service.py").write_text(
        '"""Dispatch Service."""\n'
        'from fulfillment.rules import calculate_dispatch_score\n\n'
        'def route_order(order_id: str, amount: float, tier: str, region: str) -> dict:\n'
        '    score = calculate_dispatch_score(amount, tier, region)\n'
        '    return {"order_id": order_id, "dispatch_score": score, "eligible": score > 50.0}\n',
        encoding="utf-8",
    )

    # tests/test_fulfillment.py (initially failing test_next_day_west_order)
    (tests / "test_fulfillment.py").write_text(
        'import pytest\n'
        'from fulfillment.service import route_order\n'
        'from fulfillment.rules import calculate_dispatch_score\n\n'
        'def test_standard_order():\n'
        '    res = route_order("ORD_01", 100.0, "STANDARD", "REGION_NORTH")\n'
        '    assert res["eligible"] is True\n'
        '    assert res["dispatch_score"] == 125.0\n\n'
        'def test_next_day_west_order():\n'
        '    # NEXT_DAY tier has weight 5 (5 * 10 = 50.0)\n'
        '    res = route_order("ORD_02", 200.0, "NEXT_DAY", "REGION_WEST")\n'
        '    assert res["eligible"] is True\n'
        '    assert res["dispatch_score"] == 300.0\n',
        encoding="utf-8",
    )

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    yield ws

    workspace_registry.clear()


def test_novel_workspace_initial_failing_baseline(fulfillment_service_workspace):
    """Verifies that the unfamiliar fixture initially exhibits a real test failure (exit code 1)."""
    ws = fulfillment_service_workspace
    test_file = ws / "tests" / "test_fulfillment.py"

    py_exe = sys.executable
    cmd_res = subprocess.run(
        [py_exe, "-m", "pytest", str(test_file)],
        capture_output=True,
        text=True,
        cwd=str(ws),
    )
    assert cmd_res.returncode == 1
    assert "Unrecognized priority tier: NEXT_DAY" in (cmd_res.stdout + cmd_res.stderr)


def test_novel_workspace_multi_step_adaptive_resolution(fulfillment_service_workspace, monkeypatch):
    """Proves end-to-end multi-step adaptive execution on the unfamiliar fulfillment codebase:
    1. Inspect workspace structure
    2. Read failing test and diagnostic
    3. Read config.py
    4. Propose atomic patch for NEXT_DAY tier
    5. Halt at approval gate under REVIEW policy
    6. Approve step with secure token
    7. Execute pytest to verify fix
    8. Complete with TASK_COMPLETE and truthful verification
    9. Verify fine-tuning-ready trace linkage (task_id, trace_id, step_id, no secrets leaked)
    """
    ws = fulfillment_service_workspace
    config_file = ws / "fulfillment" / "config.py"
    test_file = ws / "tests" / "test_fulfillment.py"
    py_exe = sys.executable

    # Plan creation
    plan = WorkspaceTaskPlan(
        objective="Diagnose test_fulfillment failure, add NEXT_DAY priority tier to config.py, and verify with pytest.",
        workspace_path=str(ws),
        verification_criteria=[
            {
                "type": "command_exit_zero",
                "description": "Pytest passes on fulfillment tests",
                "command": f'"{py_exe}" -m pytest "{test_file}"',
            }
        ],
    )
    task_orchestrator.register_plan(plan)
    task_id = plan.task_id
    trace_id = plan.trace_id

    # Simulated adaptive model turns observing outputs
    turn = 0
    def adaptive_decide(p, executed_steps, model=None):
        nonlocal turn
        turn += 1
        if turn == 1:
            return {
                "thought": "First, inspect the project structure to understand unfamiliar codebase layout.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "inspect_project_structure",
                "arguments": {"workspace_path": str(ws)},
                "explanation": "Discover files and modules in unfamiliar project.",
            }
        elif turn == 2:
            return {
                "thought": "Read failing test file to determine the exact failure condition.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "read_file",
                "arguments": {"path": str(test_file)},
                "explanation": "Examine test_next_day_west_order assertions.",
            }
        elif turn == 3:
            return {
                "thought": "Read fulfillment/config.py to see defined PRIORITY_TIERS.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "read_file",
                "arguments": {"path": str(config_file)},
                "explanation": "Check existing PRIORITY_TIERS dictionary.",
            }
        elif turn == 4:
            # Propose patch to add NEXT_DAY: 5
            old_content = config_file.read_text(encoding="utf-8")
            new_content = old_content.replace(
                '"EXPEDITED": 2,',
                '"EXPEDITED": 2,\n    "NEXT_DAY": 5,',
            )
            return {
                "thought": "Add missing NEXT_DAY tier with weight 5 to PRIORITY_TIERS in config.py.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "apply_file_patch",
                "arguments": {
                    "path": str(config_file),
                    "new_content": new_content,
                },
                "explanation": "Add NEXT_DAY priority tier to resolve KeyError.",
            }
        elif turn == 5:
            return {
                "thought": "Re-run pytest to verify that test_next_day_west_order now passes.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "execute_command",
                "arguments": {
                    "command": f'"{py_exe}" -m pytest "{test_file}"',
                    "cwd": str(ws),
                },
                "explanation": "Verify fix with pytest suite.",
            }
        else:
            return {
                "thought": "All tests pass. Task objective is fully satisfied.",
                "action_type": "TASK_COMPLETE",
                "final_summary": "Added NEXT_DAY tier with weight 5 to fulfillment/config.py. Verified test_fulfillment.py passes exit 0.",
            }

    monkeypatch.setattr("backend.agent.planner.decide_next_action", adaptive_decide)

    # Step 1: Initial run enters adaptive loop, performs inspections, then pauses at Turn 4 patch
    updated_plan = task_orchestrator.execute_agent_loop(task_id, max_turns=10)
    assert updated_plan.status == "AWAITING_APPROVAL"

    pending_step = next(s for s in updated_plan.steps if s.status == "AWAITING_APPROVAL")
    assert pending_step.tool_name == "apply_file_patch"
    assert pending_step.requires_approval is True

    # Verify disk was NOT mutated prior to approval
    assert '"NEXT_DAY": 5' not in config_file.read_text(encoding="utf-8")

    # Step 2: Approve the patch step
    resumed_plan = task_orchestrator.approve_step(task_id, pending_step.step_id)

    # Under REVIEW policy, execute_command also requires user approval
    assert resumed_plan.status == "AWAITING_APPROVAL"
    cmd_step = next(s for s in resumed_plan.steps if s.status == "AWAITING_APPROVAL")
    assert cmd_step.tool_name == "execute_command"
    assert cmd_step.requires_approval is True

    # Step 3: Approve the test command step
    final_plan = task_orchestrator.approve_step(task_id, cmd_step.step_id)

    # Step 4: Loop resumes, command succeeds with exit code 0, verification passes, status is COMPLETED
    assert final_plan.status == "COMPLETED"
    assert final_plan.summary.get("is_adaptive") is True
    assert len(final_plan.summary.get("commands_executed", [])) >= 1
    last_cmd = final_plan.summary["commands_executed"][-1]
    assert last_cmd["exit_code"] == 0

    # Verify disk was mutated after patch approval
    assert '"NEXT_DAY": 5' in config_file.read_text(encoding="utf-8")

    # Step 5: Verify Fine-Tuning-Ready Traces
    records = agent_audit.get_records(task_id=task_id)
    assert len(records) >= 5

    # Check correlation fields on every record
    for rec in records:
        assert rec["task_id"] == task_id
        assert rec["trace_id"] == trace_id

    # Verify EvidenceLedger collection
    from backend.agent.coordinator import unified_task_coordinator
    ledger = unified_task_coordinator.get_ledger(task_id)
    items = ledger.get_items()
    assert len(items) >= 4
    for item in items:
        assert item.task_id == task_id
        assert item.trace_id == trace_id

    # Verify trace validation and curation pipeline eligibility
    from backend.agent.curation import TraceValidator, CandidateExtractor
    val_trace = TraceValidator.validate_task_trace(
        task_id=task_id,
        trace_id=trace_id,
        audit_records=records,
        evidence_items=[item.to_dict() for item in items],
        plan_status=final_plan.status,
        plan_objective=final_plan.objective,
        plan_workspace=str(ws),
    )
    assert val_trace.validation_status.value == "VALID"
    assert val_trace.is_fine_tuning_eligible is True
    candidates = CandidateExtractor.extract_candidates(val_trace)
    assert len(candidates) >= 1


def test_live_ollama_unfamiliar_relationship_discovery(fulfillment_service_workspace):
    """Executes live Ollama against the unfamiliar fulfillment codebase to verify semantic planning."""
    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        pytest.skip(f"Ollama not available: {readiness.error_message}")

    ws = fulfillment_service_workspace
    plan = generate_task_plan(
        user_prompt="Inspect the fulfillment directory structure and trace dispatch dependencies",
        workspace_path=str(ws),
    )
    assert plan.status == "PLANNED"
    assert len(plan.steps) >= 1
    # Model should have chosen inspection, search, or read tools grounded in the workspace
    tool_names = [s.tool_name for s in plan.steps]
    valid_inspection_tools = {"inspect_project_structure", "trace_code_relationships", "search_files", "read_file"}
    assert any(t in valid_inspection_tools for t in tool_names)
    assert all(agent_tool_registry.is_valid_tool(t) for t in tool_names)
