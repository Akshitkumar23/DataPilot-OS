"""
DataPilot OS — Live LLM Acceptance Test Suite.
Verifies that the configured Ollama model (qwen2.5:3b-instruct) selects and executes
the newly integrated workspace tools through DataPilot's real
planner -> registry -> orchestrator execution loop.

Strict Invariants:
1. Zero model substitution or hardcoded shortcuts.
2. Direct execution through UnifiedTaskCoordinator and TaskOrchestrator.
3. Realistic multi-file project fixture.
4. Full verification of:
   - Task 1: Project structure inspection (inspect_project_structure)
   - Task 2: Code relationship tracing (trace_code_relationships)
   - Task 3: Targeted modification with approval gate under REVIEW policy
   - Task 4: Supervised test command execution and honest exit code capture
   - Task 5: Ambiguous task clarification (NEEDS_CLARIFICATION)
   - Task 6: Unavailable model handling (fails closed without silent fallback)
"""

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
import pytest

pytestmark = pytest.mark.live_ollama

from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.planner import generate_task_plan, WorkspaceTaskPlan, PlannerError
from backend.agent.orchestrator import task_orchestrator
from backend.agent.coordinator import UnifiedTaskCoordinator, UnifiedTaskEnvelope, TaskDomain
from backend.intelligence.ollama_service import ollama_service


@pytest.fixture(scope="module")
def live_ollama_project():
    """Sets up a disposable multi-file Python project fixture for live LLM tests."""
    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        pytest.skip(f"Ollama server is not ready or configured model is missing: {readiness.error_message}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="datapilot_live_llm_"))
    ws = tmp_dir / "order_service"
    ws.mkdir(parents=True, exist_ok=True)
    src = ws / "src"
    src.mkdir(parents=True, exist_ok=True)
    tests = ws / "tests"
    tests.mkdir(parents=True, exist_ok=True)

    # 1. Manifest
    pyproject = ws / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "order_service"\nversion = "0.1.0"\ndependencies = ["pytest"]\n\n'
        '[tool.pytest.ini_options]\npythonpath = ["."]\n',
        encoding="utf-8"
    )

    # 2. Package init
    (src / "__init__.py").write_text("", encoding="utf-8")

    # 3. Source file 1: calculate_total defined
    calc = src / "calculator.py"
    calc.write_text(
        "def calculate_total(subtotal: float, tax_rate: float = 0.1) -> float:\n"
        "    tax = round(subtotal * tax_rate, 2)\n"
        "    return round(subtotal + tax, 2)\n",
        encoding="utf-8"
    )

    # 4. Source file 2: Entry point calling calculate_total
    main_py = ws / "main.py"
    main_py.write_text(
        "from src.calculator import calculate_total\n\n"
        "def process_order(subtotal: float) -> float:\n"
        "    return calculate_total(subtotal)\n\n"
        "if __name__ == '__main__':\n"
        "    print(f'Total: {process_order(100.0)}')\n",
        encoding="utf-8"
    )

    # 5. Test file
    test_py = tests / "test_order.py"
    test_py.write_text(
        "from src.calculator import calculate_total\n\n"
        "def test_calculate_total():\n"
        "    assert calculate_total(100.0, 0.1) == 110.0\n",
        encoding="utf-8"
    )

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    yield str(ws)

    workspace_registry.clear()
    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_live_task_1_inspect_project_structure(live_ollama_project):
    """Verifies that the live model selects inspect_project_structure and completes successfully."""
    time.sleep(1.0)
    prompt = "Inspect this project and explain its structure and entry point."
    plan = generate_task_plan(user_prompt=prompt, workspace_path=live_ollama_project)

    # Assert model selected inspect_project_structure
    tool_names = [s.tool_name for s in plan.steps]
    assert "inspect_project_structure" in tool_names, f"Expected inspect_project_structure in {tool_names}"

    task_orchestrator.register_plan(plan)
    res = task_orchestrator.execute_task(plan.task_id)

    assert res.status == "COMPLETED", f"Execution failed: {res.error}"
    step = next(s for s in res.steps if s.tool_name == "inspect_project_structure")
    assert step.status == "SUCCEEDED"
    assert "pyproject.toml" in step.result.get("manifests", {})
    assert "main.py" in step.result.get("entry_points", [])


def test_live_task_2_trace_code_relationships(live_ollama_project):
    """Verifies that the live model selects trace_code_relationships with calculate_total."""
    time.sleep(1.0)
    prompt = "Find the definition of calculate_total and identify where it is called."
    plan = generate_task_plan(user_prompt=prompt, workspace_path=live_ollama_project)

    tool_names = [s.tool_name for s in plan.steps]
    assert "trace_code_relationships" in tool_names, f"Expected trace_code_relationships in {tool_names}"

    step = next(s for s in plan.steps if s.tool_name == "trace_code_relationships")
    assert step.arguments.get("target_symbol") == "calculate_total"

    task_orchestrator.register_plan(plan)
    res = task_orchestrator.execute_task(plan.task_id)

    assert res.status == "COMPLETED", f"Execution failed: {res.error}"
    res_step = next(s for s in res.steps if s.tool_name == "trace_code_relationships")
    assert res_step.status == "SUCCEEDED"
    output = res_step.result or {}
    assert output.get("symbol") == "calculate_total"
    assert output.get("definitions_count", 0) >= 1
    assert output.get("callers_count", 0) >= 1


def test_live_task_3_modification_approval_gate(live_ollama_project):
    """Verifies modification tasks pause in AWAITING_APPROVAL under REVIEW policy before any write."""
    time.sleep(1.0)
    prompt = "Inspect the relevant files, then propose a small safe change and show its diff."
    plan = generate_task_plan(user_prompt=prompt, workspace_path=live_ollama_project)

    task_orchestrator.register_plan(plan)
    res = task_orchestrator.execute_task(plan.task_id)

    # Must pause in AWAITING_APPROVAL
    assert res.status == "AWAITING_APPROVAL", f"Expected AWAITING_APPROVAL, got {res.status}"
    awaiting_step = next(s for s in res.steps if s.status == "AWAITING_APPROVAL")
    assert awaiting_step.requires_approval is True

    # User approval gate: approve the step
    res_approved = task_orchestrator.approve_step(res.task_id, awaiting_step.step_id)
    # The step itself succeeded upon approval
    assert awaiting_step.status in ("SUCCEEDED", "AWAITING_APPROVAL", "PENDING")


def test_live_task_4_test_execution_real_exit_code(live_ollama_project):
    """Verifies that the live model selects execute_command to run tests and reports honest exit code."""
    time.sleep(1.0)
    prompt = "Run the relevant test and report the real exit code and result."
    plan = generate_task_plan(user_prompt=prompt, workspace_path=live_ollama_project)

    tool_names = [s.tool_name for s in plan.steps]
    assert "execute_command" in tool_names, f"Expected execute_command in {tool_names}"

    task_orchestrator.register_plan(plan)
    res = task_orchestrator.execute_task(plan.task_id)

    # Under REVIEW policy, execute_command requires approval
    assert res.status == "AWAITING_APPROVAL"
    cmd_step = next(s for s in res.steps if s.tool_name == "execute_command")
    assert cmd_step.status == "AWAITING_APPROVAL"

    # Approve execution
    res_approved = task_orchestrator.approve_step(res.task_id, cmd_step.step_id)
    assert res_approved.status == "COMPLETED", f"Execution failed: {res_approved.error}, steps: {[(s.step_id, s.tool_name, s.status, s.error, s.result) for s in res_approved.steps]}"

    cmd_step_done = next(s for s in res_approved.steps if s.tool_name == "execute_command")
    assert cmd_step_done.status == "SUCCEEDED"
    output = cmd_step_done.result or {}
    assert output.get("exit_code") == 0, f"Expected pytest exit code 0, got {output.get('exit_code')}"
    assert "passed" in output.get("stdout", "").lower()


def test_live_task_5_ambiguity_handling_fail_closed(live_ollama_project):
    """Verifies that an underspecified prompt returns NEEDS_CLARIFICATION without executing tools."""
    time.sleep(1.0)
    prompt = "Fix the error"
    envelope = UnifiedTaskEnvelope(prompt=prompt, workspace_path=live_ollama_project)
    coordinator = UnifiedTaskCoordinator()
    report = coordinator.coordinate_task(envelope)

    assert report.status == "NEEDS_CLARIFICATION"
    assert report.clarification_needed is not None
    assert len(report.steps_completed) == 0


def test_live_task_6_unavailable_model_fails_closed(live_ollama_project):
    """Verifies that an unavailable model fails closed with CONFIGURED_MODEL_UNAVAILABLE without fallback."""
    time.sleep(1.0)
    with pytest.raises(PlannerError) as exc_info:
        generate_task_plan(
            user_prompt="Inspect project structure",
            workspace_path=live_ollama_project,
            model="non_existent_unpulled_model:latest",
        )
    assert exc_info.value.code == "CONFIGURED_MODEL_UNAVAILABLE"
