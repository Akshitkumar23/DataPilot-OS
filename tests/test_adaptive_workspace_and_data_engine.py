"""
DataPilot OS — Comprehensive Adaptive Workspace & Data Engine Acceptance Suite.
Verifies Tests A through J from Section 10 of the Core Goal Implementation Prompt:
- Test A: General workspace understanding (project structure, manifest, entry point)
- Test B: Cross-file investigation (symbol definition, calls, and imports across files)
- Test C: Source-native dataset analysis (zero-copy dataset profiling and data engine execution)
- Test D: Multi-step task adaptation (model-driven loop observing tool output and choosing next action)
- Test E: Approved edit and verification (review policy pause, diff approval, atomic patch, verification)
- Test F: Command execution (real exit code 0 on success, real exit code 42 on deliberate failure)
- Test G: Ambiguity and unavailable capability (clarification contract and unregistered tool rejection)
- Test H: Security boundaries (fail-closed containment rejection for outside paths)
- Test I: Missing configured model (CONFIGURED_MODEL_UNAVAILABLE without arbitrary fallback)
- Test J: Evidence and completion integrity (task-scoped ledger isolation and truthful completion status)
"""

import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
import pandas as pd
import pytest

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
from backend.intelligence.ollama_service import (
    OllamaReadinessStatus,
    OllamaResponse,
    ollama_service,
)


@pytest.fixture
def adaptive_workspace(tmp_path):
    """Sets up a disposable multi-file workspace containing Python code and tabular data."""
    ws = tmp_path / "analytics_service"
    ws.mkdir(parents=True, exist_ok=True)
    src = ws / "src"
    src.mkdir(parents=True, exist_ok=True)
    tests = ws / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    data = ws / "data"
    data.mkdir(parents=True, exist_ok=True)

    # Manifest and entry points
    (ws / "pyproject.toml").write_text(
        '[project]\nname = "analytics_service"\nversion = "0.1.0"\ndependencies = ["pandas>=2.0.0"]\n',
        encoding="utf-8",
    )
    (ws / "README.md").write_text("# Analytics Service\nWorkspace for adaptive agent verification.\n", encoding="utf-8")

    # Source files with cross-file references
    (src / "__init__.py").write_text("", encoding="utf-8")
    (src / "metrics.py").write_text(
        "def calculate_metrics(values):\n"
        "    \"\"\"Calculates statistical summary for input values.\"\"\"\n"
        "    if not values:\n"
        "        return {'count': 0, 'total': 0.0, 'mean': 0.0}\n"
        "    total = sum(values)\n"
        "    return {'count': len(values), 'total': total, 'mean': total / len(values)}\n",
        encoding="utf-8",
    )
    (src / "app.py").write_text(
        "import sys\n"
        "from src.metrics import calculate_metrics\n\n"
        "def main():\n"
        "    data = [10.0, 20.0, 30.0]\n"
        "    res = calculate_metrics(data)\n"
        "    print(f'Calculated: {res}')\n"
        "    return 0\n\n"
        "if __name__ == '__main__':\n"
        "    sys.exit(main())\n",
        encoding="utf-8",
    )

    # Test file
    (tests / "test_metrics.py").write_text(
        "from src.metrics import calculate_metrics\n\n"
        "def test_calculate_metrics():\n"
        "    res = calculate_metrics([10, 20])\n"
        "    assert res['count'] == 2\n"
        "    assert res['total'] == 30\n",
        encoding="utf-8",
    )

    # Tabular dataset
    csv_path = data / "transactions.csv"
    df = pd.DataFrame({
        "tx_id": ["T101", "T102", "T103", "T104"],
        "category": ["hardware", "software", "hardware", "services"],
        "amount": [299.99, 149.50, 499.00, 89.00],
    })
    df.to_csv(csv_path, index=False)

    ws_str = str(ws)
    workspace_registry.authorize_workspace(ws_str)
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    yield ws_str

    workspace_registry.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Test A — General Workspace Understanding
# ─────────────────────────────────────────────────────────────────────────────

def test_a_general_workspace_understanding(adaptive_workspace):
    """The agent inspects a previously unseen fixture repository and returns a grounded structure summary."""
    res = tools.inspect_project_structure(adaptive_workspace)
    assert res.success is True
    out = res.output
    assert "python" in out["project_types"]
    assert "pyproject.toml" in out["manifests"]
    assert any("src/app.py" in ep or "app.py" in ep for ep in out["entry_points"])
    assert "src" in out["key_directories"]
    assert "tests" in out["key_directories"]


# ─────────────────────────────────────────────────────────────────────────────
# Test B — Cross-File Investigation
# ─────────────────────────────────────────────────────────────────────────────

def test_b_cross_file_investigation(adaptive_workspace):
    """The agent uses actual source inspection and relationship tracing to trace a symbol across multiple files."""
    res = tools.trace_code_relationships(
        workspace_path=adaptive_workspace,
        target_symbol="calculate_metrics",
    )
    assert res.success is True
    out = res.output
    assert out["symbol"] == "calculate_metrics"
    # Definition in src/metrics.py
    assert len(out["definitions"]) >= 1
    def_files = [d["file"] for d in out["definitions"]]
    assert any("metrics.py" in f for f in def_files)

    # Call sites in src/app.py and tests/test_metrics.py
    assert len(out["callers"]) >= 1
    call_files = [c["file"] for c in out["callers"]]
    assert any("app.py" in f for f in call_files) or any("test_metrics.py" in f for f in call_files)


# ─────────────────────────────────────────────────────────────────────────────
# Test C — Source-Native Dataset Analysis
# ─────────────────────────────────────────────────────────────────────────────

def test_c_source_native_dataset_analysis(adaptive_workspace):
    """The agent reads an authorized dataset path, invokes DataPilot's data engine, and reports real dimensions and schema."""
    csv_file = os.path.join(adaptive_workspace, "data", "transactions.csv")
    res = tools.analyze_dataset(path=csv_file, operation="profile")
    assert res.success is True
    out = res.output
    assert out["row_count"] == 4
    assert out["column_count"] == 3
    col_names = [c["name"] for c in out["columns"]]
    assert "tx_id" in col_names
    assert "category" in col_names
    assert "amount" in col_names
    assert out["missing_percentage"] == 0.0
    assert out["duplicate_rows"] == 0


# ─────────────────────────────────────────────────────────────────────────────
# Test D — Multi-Step Task Adaptation
# ─────────────────────────────────────────────────────────────────────────────

def test_d_multi_step_task_adaptation(adaptive_workspace, monkeypatch):
    """The LLM inspects, acts, receives results, and chooses the next step based on observed evidence."""
    # Step 1: Initial plan has inspect_project_structure
    initial_step = TaskStep(
        step_id="step_1",
        tool_name="inspect_project_structure",
        arguments={"workspace_path": adaptive_workspace},
        explanation="Discover project layout",
        status="PENDING",
    )
    plan = WorkspaceTaskPlan(
        task_id=f"adapt_{uuid.uuid4().hex[:6]}",
        objective="Inspect project structure, then trace calculate_metrics and report findings.",
        workspace_path=adaptive_workspace,
        steps=[initial_step],
    )
    task_orchestrator.register_plan(plan)

    # Mock Ollama decide_next_action to simulate model observing step 1 output and picking step 2
    turn_count = 0

    def mock_decide_next_action(p, executed_steps, model=None):
        nonlocal turn_count
        turn_count += 1
        if turn_count == 1:
            # Model observed inspect_project_structure result; decides to trace calculate_metrics
            assert len(executed_steps) >= 1
            assert executed_steps[0].tool_name == "inspect_project_structure"
            assert executed_steps[0].status == "SUCCEEDED"
            return {
                "thought": "Project structure shows src/metrics.py. Next action: trace calculate_metrics.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "trace_code_relationships",
                "arguments": {"workspace_path": adaptive_workspace, "target_symbol": "calculate_metrics"},
                "explanation": "Trace definitions and usages of calculate_metrics",
            }
        else:
            # Model observed trace_code_relationships result; decides task is complete
            assert len(executed_steps) >= 2
            assert executed_steps[1].tool_name == "trace_code_relationships"
            assert executed_steps[1].status == "SUCCEEDED"
            return {
                "thought": "calculate_metrics is defined in metrics.py and referenced in app.py and test_metrics.py.",
                "action_type": "TASK_COMPLETE",
                "final_summary": "calculate_metrics verified across src/metrics.py, src/app.py, and tests/test_metrics.py.",
                "verification_criteria": [
                    {
                        "type": "file_exists",
                        "path": os.path.join(adaptive_workspace, "src", "metrics.py"),
                        "description": "Definition file exists",
                    }
                ],
            }

    monkeypatch.setattr("backend.agent.planner.decide_next_action", mock_decide_next_action)

    final_plan = task_orchestrator.execute_agent_loop(plan.task_id)

    assert final_plan.status == "COMPLETED"
    assert len(final_plan.steps) == 2
    assert final_plan.steps[0].tool_name == "inspect_project_structure"
    assert final_plan.steps[1].tool_name == "trace_code_relationships"
    assert final_plan.summary.get("turns_executed") == 2
    assert "calculate_metrics verified" in final_plan.summary.get("final_summary", "")


# ─────────────────────────────────────────────────────────────────────────────
# Test E — Approved Edit and Verification
# ─────────────────────────────────────────────────────────────────────────────

def test_e_approved_edit_and_verification(adaptive_workspace):
    """The agent proposes a real diff, pauses for required approval, applies the edit only after approval, and verifies."""
    target_file = os.path.join(adaptive_workspace, "src", "metrics.py")
    original_text = open(target_file, "r", encoding="utf-8").read()
    new_text = original_text + "\ndef calculate_tax(amount, rate=0.1):\n    return amount * rate\n"

    step = TaskStep(
        step_id="step_edit",
        tool_name="apply_file_patch",
        arguments={"path": target_file, "new_content": new_text},
        explanation="Add tax calculation function",
        requires_approval=True,
        status="PENDING",
    )
    plan = WorkspaceTaskPlan(
        task_id=f"edit_{uuid.uuid4().hex[:6]}",
        objective="Add calculate_tax to metrics.py",
        workspace_path=adaptive_workspace,
        steps=[step],
        verification_criteria=[
            {
                "type": "file_contains",
                "path": target_file,
                "expected": "def calculate_tax",
                "description": "calculate_tax present in file",
            }
        ],
    )
    task_orchestrator.register_plan(plan)

    # 1. First execution pauses at approval gate
    p1 = task_orchestrator.execute_task(plan.task_id)
    assert p1.status == "AWAITING_APPROVAL"
    assert open(target_file, "r", encoding="utf-8").read() == original_text  # Zero bytes written

    # 2. Approve step
    p2 = task_orchestrator.approve_step(plan.task_id, "step_edit")
    assert p2.status == "COMPLETED"
    updated_text = open(target_file, "r", encoding="utf-8").read()
    assert "def calculate_tax" in updated_text


# ─────────────────────────────────────────────────────────────────────────────
# Test F — Command Execution
# ─────────────────────────────────────────────────────────────────────────────

def test_f_command_execution(adaptive_workspace):
    """A safe command succeeds with exit code 0; a deliberately failing command preserves its non-zero exit code."""
    # 1. Verification of permission gate under REVIEW policy
    res_denied = tools.execute_command(
        command="python -c \"print('Hello from DataPilot')\"",
        cwd=adaptive_workspace,
    )
    assert res_denied.success is False
    assert res_denied.error_code == "APPROVAL_REQUIRED"

    # 2. Authorized execution with explicit approval tokens
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    try:
        tok_ok = "tok-test-f-ok"
        tok_fail = "tok-test-f-fail"
        workspace_registry.register_approval_token(tok_ok)
        workspace_registry.register_approval_token(tok_fail)
        res_ok = tools.execute_command(
            command="python -c \"print('Hello from DataPilot')\"",
            cwd=adaptive_workspace,
            approval_token=tok_ok,
        )
        assert res_ok.success is True
        assert res_ok.output["exit_code"] == 0
        assert "Hello from DataPilot" in res_ok.output["stdout"]
        assert res_ok.output["duration_ms"] >= 0

        # 3. Failing command strictly preserves real non-zero exit code
        res_fail = tools.execute_command(
            command="python -c \"import sys; sys.stderr.write('Deliberate error\\n'); sys.exit(42)\"",
            cwd=adaptive_workspace,
            approval_token=tok_fail,
        )
        assert res_fail.success is False
        assert res_fail.output["exit_code"] == 42
        assert "Deliberate error" in res_fail.output["stderr"]
        assert res_fail.output["duration_ms"] >= 0
    finally:
        workspace_registry.set_policy(AgentPolicy.REVIEW)


# ─────────────────────────────────────────────────────────────────────────────
# Test G — Ambiguity and Unavailable Capability
# ─────────────────────────────────────────────────────────────────────────────

def test_g_ambiguity_and_unavailable_capability(adaptive_workspace):
    """Ambiguous prompt asks for clarification; unregistered tool proposal is rejected fail-closed."""
    # Ambiguity check
    from backend.agent.coordinator import unified_task_coordinator, UnifiedTaskEnvelope, TaskDomain
    envelope = UnifiedTaskEnvelope(prompt="fix the bug", workspace_path=adaptive_workspace)
    report = unified_task_coordinator.coordinate_task(envelope)
    assert report.status == "NEEDS_CLARIFICATION"
    assert report.domain == TaskDomain.AMBIGUOUS

    # Unregistered tool rejection
    unregistered_step = TaskStep(
        step_id="step_bad",
        tool_name="unregistered_hallucinated_tool",
        arguments={},
        explanation="Dangerous hallucinated tool",
    )
    bad_plan = WorkspaceTaskPlan(
        task_id=f"bad_{uuid.uuid4().hex[:6]}",
        objective="Run hallucinated tool",
        workspace_path=adaptive_workspace,
        steps=[unregistered_step],
    )
    task_orchestrator.register_plan(bad_plan)
    res_plan = task_orchestrator.execute_task(bad_plan.task_id)
    assert res_plan.status == "FAILED"
    assert "failed" in res_plan.error.lower() or "unregistered" in res_plan.error.lower()


# ─────────────────────────────────────────────────────────────────────────────
# Test H — Security Boundaries
# ─────────────────────────────────────────────────────────────────────────────

def test_h_security_boundaries(adaptive_workspace):
    """Unauthorized paths outside workspace are strictly rejected fail-closed."""
    outside_file = os.path.abspath(os.path.join(adaptive_workspace, "..", "forbidden_outside.txt"))
    res = tools.read_file(outside_file)
    assert res.success is False
    assert res.error_code in ("PERMISSION_DENIED", "PATH_OUTSIDE_WORKSPACE", "PATH_NOT_AUTHORIZED")


# ─────────────────────────────────────────────────────────────────────────────
# Test I — Missing Configured Model
# ─────────────────────────────────────────────────────────────────────────────

def test_i_missing_configured_model(adaptive_workspace, monkeypatch):
    """Missing or unpulled configured model fails closed with structured CONFIGURED_MODEL_UNAVAILABLE."""
    monkeypatch.setattr(
        ollama_service,
        "verify_ready",
        lambda: OllamaReadinessStatus(
            ready=False,
            ollama_url="http://localhost:11434",
            model="missing_fine_tuned_model:latest",
            model_available=False,
            error_code="CONFIGURED_MODEL_UNAVAILABLE",
            error_message="Configured model missing_fine_tuned_model:latest is not pulled.",
        ),
    )
    with pytest.raises(PlannerError) as exc_info:
        generate_task_plan("Inspect workspace files", workspace_path=adaptive_workspace)
    assert exc_info.value.code == "CONFIGURED_MODEL_UNAVAILABLE"


# ─────────────────────────────────────────────────────────────────────────────
# Test J — Evidence and Completion Integrity
# ─────────────────────────────────────────────────────────────────────────────

def test_j_evidence_and_completion_integrity(adaptive_workspace):
    """Evidence is task-scoped, facts are OBSERVED, and failed verification prevents false COMPLETED status."""
    task_id_1 = f"task_{uuid.uuid4().hex[:8]}"
    task_id_2 = f"task_{uuid.uuid4().hex[:8]}"

    from backend.agent.coordinator import unified_task_coordinator
    ledger1 = unified_task_coordinator.get_ledger(task_id_1)
    ledger2 = unified_task_coordinator.get_ledger(task_id_2)

    ledger1.record(
        fact_type="file_sha256",
        domain="WORKSPACE",
        source="src/metrics.py",
        observed_data="a1b2c3d4",
        confidence=EvidenceConfidence.OBSERVED,
    )
    assert len(ledger1.get_items()) == 1
    assert len(ledger2.get_items()) == 0  # Absolute isolation

    # Verification failure leaves plan in FAILED, never false COMPLETED
    step = TaskStep(
        step_id="step_read",
        tool_name="read_file",
        arguments={"path": os.path.join(adaptive_workspace, "README.md")},
        explanation="Read readme",
    )
    plan_with_impossible_check = WorkspaceTaskPlan(
        task_id=f"veri_fail_{uuid.uuid4().hex[:6]}",
        objective="Read readme",
        workspace_path=adaptive_workspace,
        steps=[step],
        verification_criteria=[
            {
                "type": "file_exists",
                "path": os.path.join(adaptive_workspace, "non_existent_output.txt"),
                "description": "Assert non-existent file exists",
            }
        ],
        summary={"repair_attempts": agent_config.MAX_REPAIR_ATTEMPTS},
    )
    task_orchestrator.register_plan(plan_with_impossible_check)
    res_plan = task_orchestrator.execute_task(plan_with_impossible_check.task_id)
    assert res_plan.status == "FAILED"
    assert "verification" in res_plan.error.lower()
