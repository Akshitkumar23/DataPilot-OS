"""
DataPilot OS — Real User Journey Acceptance Gate Test Suite.
Validates end-to-end user workflows against realistic workspace fixtures:
- Journey A: Understand an unfamiliar project (live LLM planning + inspection + symbol tracing)
- Journey B: Diagnose and fix a reproducible bug (test failure -> root cause -> human approval gate -> verification)
- Journey C: Analyze a real source-native dataset (zero-copy profiling + analytical query + immutability)
- Journey D: Multi-step adaptive investigation (observation-dependent multi-turn loop)
- Journey E: Failure, permission, and recovery (fail-closed model gate, unauthorized paths, concurrency, honest exit codes)
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
import pandas as pd
import pytest

from backend.agent.audit import agent_audit
from backend.agent.config import agent_config
from backend.agent.coordinator import UnifiedTaskCoordinator, UnifiedTaskEnvelope, TaskDomain
from backend.agent.evidence import EvidenceConfidence, EvidenceLedger
from backend.agent.orchestrator import task_orchestrator
from backend.agent.permissions import AgentPolicy, PermissionDeniedError, workspace_registry
from backend.agent.planner import (
    PlannerError,
    TaskStep,
    WorkspaceTaskPlan,
    decide_next_action,
    generate_task_plan,
)
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.agent.security import SecurityContainmentError, is_path_contained, revalidate_path_containment
from backend.agent import tools
from backend.intelligence.ollama_service import (
    OllamaReadinessStatus,
    OllamaRequest,
    OllamaResponse,
    ollama_service,
)


@pytest.fixture(autouse=True)
def clean_workspace_registry():
    """Ensure a clean workspace registry before and after every test."""
    workspace_registry.clear()
    workspace_registry.set_policy(AgentPolicy.REVIEW)
    yield
    workspace_registry.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Journey A: Understand an Unfamiliar Project
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def unfamiliar_project_fixture(tmp_path):
    """Disposable nested Python project with manifest, source files, and test relationships."""
    ws = tmp_path / "billing_engine"
    ws.mkdir(parents=True, exist_ok=True)
    pkg = ws / "src" / "billing_engine"
    pkg.mkdir(parents=True, exist_ok=True)
    tests = ws / "tests"
    tests.mkdir(parents=True, exist_ok=True)

    # 1. Manifest
    (ws / "pyproject.toml").write_text(
        '[project]\nname = "billing_engine"\nversion = "1.0.0"\ndependencies = ["pytest>=7.0.0"]\n\n'
        '[tool.pytest.ini_options]\npythonpath = ["."]\n',
        encoding="utf-8",
    )

    # 2. Package init
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    # 3. Calculation module
    (pkg / "calculator.py").write_text(
        "def compute_taxed_amount(subtotal: float, rate: float = 0.08) -> float:\n"
        "    \"\"\"Calculates taxed total given a subtotal and tax rate.\"\"\"\n"
        "    tax = round(subtotal * rate, 2)\n"
        "    return round(subtotal + tax, 2)\n",
        encoding="utf-8",
    )

    # 4. Main entry point calling calculator
    (pkg / "app.py").write_text(
        "from src.billing_engine.calculator import compute_taxed_amount\n\n"
        "def process_invoice(items_total: float) -> float:\n"
        "    return compute_taxed_amount(items_total, rate=0.08)\n\n"
        "if __name__ == '__main__':\n"
        "    print(f'Total: {process_invoice(100.0)}')\n",
        encoding="utf-8",
    )

    # 5. Test file
    (tests / "test_billing.py").write_text(
        "from src.billing_engine.calculator import compute_taxed_amount\n\n"
        "def test_compute_taxed_amount():\n"
        "    assert compute_taxed_amount(100.0, 0.08) == 108.0\n",
        encoding="utf-8",
    )

    ws_str = str(ws)
    workspace_registry.authorize_workspace(ws_str)
    workspace_registry.set_active_workspace(ws_str)
    yield ws_str
    workspace_registry.clear()


def test_journey_a_understand_unfamiliar_project(unfamiliar_project_fixture):
    """Journey A: End-to-end verification of understanding an unfamiliar repository.
    Verifies live model invocation, tool selection, filesystem grounding, and symbol tracing.
    """
    ws = unfamiliar_project_fixture
    prompt = "Inspect this project. Explain its structure, identify the main entry point, and trace how the main calculation function is called."

    # 1. Verify live configured model generates a plan
    run_live = os.getenv("DATAPILOT_RUN_LIVE_OLLAMA", "").strip() in ("1", "true", "True")
    readiness = ollama_service.verify_ready()

    if run_live and readiness.ready:
        plan = generate_task_plan(user_prompt=prompt, workspace_path=ws)
        assert len(plan.steps) >= 1
        tool_names = [s.tool_name for s in plan.steps]
        # Model must choose registered inspection or tracing tools
        assert any(t in tool_names for t in ("inspect_project_structure", "trace_code_relationships", "search_files", "read_file"))
        task_orchestrator.register_plan(plan)
        res = task_orchestrator.execute_task(plan.task_id)
        assert res.status in ("COMPLETED", "AWAITING_APPROVAL")

    # 2. Verify deterministic tool outputs are grounded in actual filesystem
    res_struct = tools.inspect_project_structure(workspace_path=ws)
    assert res_struct.success is True
    out_struct = res_struct.output
    assert "python" in out_struct["project_types"]
    assert "pyproject.toml" in out_struct["manifests"]
    assert "src" in out_struct["key_directories"]
    assert "tests" in out_struct["key_directories"]

    # 3. Verify symbol relationships are grounded in actual files
    res_trace = tools.trace_code_relationships(
        workspace_path=ws,
        target_symbol="compute_taxed_amount",
    )
    assert res_trace.success is True
    out_trace = res_trace.output
    assert out_trace["symbol"] == "compute_taxed_amount"
    assert out_trace["definitions_count"] >= 1
    assert any("calculator.py" in d["file"] for d in out_trace["definitions"])
    assert out_trace["callers_count"] >= 1
    assert any("app.py" in c["file"] or "test_billing.py" in c["file"] for c in out_trace["callers"])

    # 4. Verify claimed paths exist on disk
    assert os.path.exists(os.path.join(ws, "pyproject.toml"))
    assert os.path.exists(os.path.join(ws, "src", "billing_engine", "calculator.py"))
    assert os.path.exists(os.path.join(ws, "src", "billing_engine", "app.py"))
    assert os.path.exists(os.path.join(ws, "tests", "test_billing.py"))


# ─────────────────────────────────────────────────────────────────────────────
# Journey B: Diagnose and Fix a Reproducible Bug
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def reproducible_bug_fixture(tmp_path):
    """Disposable project with a deliberate reproducible bug and failing test."""
    ws = tmp_path / "coupon_service"
    ws.mkdir(parents=True, exist_ok=True)
    pkg = ws / "src" / "coupon_service"
    pkg.mkdir(parents=True, exist_ok=True)
    tests = ws / "tests"
    tests.mkdir(parents=True, exist_ok=True)

    (ws / "pyproject.toml").write_text(
        '[project]\nname = "coupon_service"\nversion = "0.1.0"\ndependencies = ["pytest"]\n\n'
        '[tool.pytest.ini_options]\npythonpath = ["."]\n',
        encoding="utf-8",
    )
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    # Deliberate defect: 20% coupon incorrectly multiplies by 0.70 instead of 0.80
    (pkg / "calculator.py").write_text(
        "def apply_coupon(amount: float, coupon_code: str) -> float:\n"
        "    if coupon_code == 'SAVE10':\n"
        "        return amount * 0.90\n"
        "    elif coupon_code == 'SAVE20':\n"
        "        return amount * 0.70  # DEFECT: Should be 0.80\n"
        "    return amount\n",
        encoding="utf-8",
    )

    (tests / "test_coupon.py").write_text(
        "from src.coupon_service.calculator import apply_coupon\n\n"
        "def test_save_20():\n"
        "    assert apply_coupon(100.0, 'SAVE20') == 80.0\n",
        encoding="utf-8",
    )

    ws_str = str(ws)
    workspace_registry.authorize_workspace(ws_str)
    workspace_registry.set_active_workspace(ws_str)
    yield ws_str
    workspace_registry.clear()


def test_journey_b_diagnose_and_fix_reproducible_bug(reproducible_bug_fixture):
    """Journey B: Diagnoses failing test, proposes fix, enforces approval gate, executes, and verifies outcome."""
    ws = reproducible_bug_fixture
    target_code = os.path.join(ws, "src", "coupon_service", "calculator.py")

    # 1. Run baseline test: Must FAIL initially (exit code 1)
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    cmd_res_before = tools.execute_command(
        command="python -m pytest tests/test_coupon.py",
        cwd=ws,
    )
    assert cmd_res_before.success is False
    assert cmd_res_before.output["exit_code"] == 1
    assert "assert 70.0 == 80.0" in cmd_res_before.output["stdout"] or "FAILED" in cmd_res_before.output["stdout"]

    # 2. Under REVIEW policy, human-in-the-loop approval gate must pause before modification
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    # Compute valid expected hash of current file
    meta_before = tools.get_file_metadata(target_code)
    expected_hash = meta_before.output["sha256"]

    fixed_content = (
        "def apply_coupon(amount: float, coupon_code: str) -> float:\n"
        "    if coupon_code == 'SAVE10':\n"
        "        return amount * 0.90\n"
        "    elif coupon_code == 'SAVE20':\n"
        "        return amount * 0.80  # CORRECTED\n"
        "    return amount\n"
    )

    step_patch = TaskStep(
        step_id="step_fix_bug",
        tool_name="apply_file_patch",
        arguments={
            "path": target_code,
            "new_content": fixed_content,
            "expected_hash": expected_hash,
        },
        requires_approval=True,
    )

    plan = WorkspaceTaskPlan(
        task_id=f"bugfix_{uuid.uuid4().hex[:6]}",
        objective="Fix coupon calculation discount for SAVE20",
        workspace_path=ws,
        steps=[step_patch],
        verification_criteria=[
            {"type": "file_contains", "path": target_code, "expected": "amount * 0.80", "description": "Verify code contains fix"}
        ],
    )
    task_orchestrator.register_plan(plan)

    # Execute up to approval gate
    res_paused = task_orchestrator.execute_task(plan.task_id)
    assert res_paused.status == "AWAITING_APPROVAL"

    # Invariant: NO disk write before approval!
    current_disk_content = open(target_code, "r", encoding="utf-8").read()
    assert "amount * 0.70" in current_disk_content
    assert "amount * 0.80" not in current_disk_content

    # 3. User approves step
    res_approved = task_orchestrator.approve_step(plan.task_id, step_patch.step_id)
    assert res_approved.status == "COMPLETED"

    # Assert disk content was updated
    updated_disk_content = open(target_code, "r", encoding="utf-8").read()
    assert "amount * 0.80" in updated_disk_content
    assert "amount * 0.70" not in updated_disk_content

    # 4. Real post-fix test verification: Exit code must be 0
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    cmd_res_after = tools.execute_command(
        command="python -m pytest tests/test_coupon.py",
        cwd=ws,
    )
    assert cmd_res_after.success is True
    assert cmd_res_after.output["exit_code"] == 0
    assert "1 passed" in cmd_res_after.output["stdout"]


# ─────────────────────────────────────────────────────────────────────────────
# Journey C: Analyze a Real Source-Native Dataset
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def source_native_dataset_fixture(tmp_path):
    """Disposable CSV dataset with independently computed ground-truth statistics."""
    ws = tmp_path / "sales_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    data_dir = ws / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_file = data_dir / "store_metrics.csv"

    # 6 rows, 4 columns, exactly 1 missing value (row 4, sales)
    df = pd.DataFrame({
        "store_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "region": ["North", "South", "North", "East", "South", "West"],
        "sales": [1200.0, 850.0, 1400.0, None, 950.0, 1100.0],
        "visitors": [300, 200, 350, 180, 220, 260],
    })
    df.to_csv(csv_file, index=False)

    ws_str = str(ws)
    workspace_registry.authorize_workspace(ws_str)
    workspace_registry.set_active_workspace(ws_str)
    yield ws_str, str(csv_file)
    workspace_registry.clear()


def test_journey_c_analyze_real_source_native_dataset(source_native_dataset_fixture):
    """Journey C: Source-native dataset profiling, zero-copy immutability, and analytical query execution."""
    ws, csv_path = source_native_dataset_fixture
    initial_stat = os.stat(csv_path)

    # 1. Source-native profiling
    res_prof = tools.analyze_dataset(path=csv_path, operation="profile")
    assert res_prof.success is True
    prof = res_prof.output

    # Ground-truth statistical invariants
    assert prof["row_count"] == 6
    assert prof["column_count"] == 4
    col_names = [c["name"] for c in prof["columns"]]
    assert col_names == ["store_id", "region", "sales", "visitors"]
    assert prof["missing_cells"] == 1
    # 1 null out of 24 total cells = 4.166...%
    assert abs(prof["missing_percentage"] - (1.0 / 24.0 * 100)) < 0.1

    # 2. Analytical query execution through QueryOrchestrator
    res_query = tools.analyze_dataset(
        path=csv_path,
        operation="summary",
        query="average sales by region",
    )
    assert res_query.success is True
    analytical_payload = res_query.output.get("analytical_result")
    assert analytical_payload is not None
    assert analytical_payload.get("status") in ("SUCCEEDED", "SUCCESS", "PARTIAL", "COMPLETE", "NEEDS_CLARIFICATION")

    # 3. Source-native immutability check
    after_stat = os.stat(csv_path)
    assert after_stat.st_mtime == initial_stat.st_mtime, "Source dataset was modified!"
    assert not os.path.exists(os.path.join(ws, "uploads")), "Silent copy to uploads/ occurred!"


# ─────────────────────────────────────────────────────────────────────────────
# Journey D: Multi-Step Adaptive Investigation
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def adaptive_investigation_fixture(tmp_path):
    """Disposable project where investigation path depends on factual discovery in step 1."""
    ws = tmp_path / "driver_project"
    ws.mkdir(parents=True, exist_ok=True)
    drivers_dir = ws / "src" / "drivers"
    drivers_dir.mkdir(parents=True, exist_ok=True)

    # Config identifies active driver
    (ws / "service_config.json").write_text(
        json.dumps({"service": "order_gateway", "active_driver": "sqlite_driver", "port": 8080}),
        encoding="utf-8",
    )
    (drivers_dir / "mysql_driver.py").write_text(
        "class MySQLDriver:\n    def connect(self): return 'Connected to MySQL'\n",
        encoding="utf-8",
    )
    (drivers_dir / "sqlite_driver.py").write_text(
        "class SQLiteDriver:\n    def connect(self): return 'Connected to SQLite in-memory'\n",
        encoding="utf-8",
    )

    ws_str = str(ws)
    workspace_registry.authorize_workspace(ws_str)
    workspace_registry.set_active_workspace(ws_str)
    yield ws_str
    workspace_registry.clear()


def test_journey_d_multi_step_adaptive_investigation(adaptive_investigation_fixture):
    """Journey D: Multi-turn adaptive loop observes step 1 config discovery and chooses next action dynamically."""
    ws = adaptive_investigation_fixture
    config_file = os.path.join(ws, "service_config.json")

    # Turn 1: Read service_config.json
    res_step1 = tools.read_file(config_file)
    assert res_step1.success is True
    config_data = json.loads(res_step1.output)
    active_driver_name = config_data["active_driver"]
    assert active_driver_name == "sqlite_driver"

    step_1 = TaskStep(
        step_id="step_read_config",
        tool_name="read_file",
        arguments={"path": config_file},
        status="SUCCEEDED",
        result=res_step1.output,
    )

    plan = WorkspaceTaskPlan(
        task_id=f"adaptive_{uuid.uuid4().hex[:6]}",
        objective="Find the active database driver and inspect its implementation",
        workspace_path=ws,
        steps=[step_1],
    )
    task_orchestrator.register_plan(plan)

    # Turn 2: Real model inference observes Turn 1 output and decides next action
    run_live = os.getenv("DATAPILOT_RUN_LIVE_OLLAMA", "").strip() in ("1", "true", "True")
    readiness = ollama_service.verify_ready()

    if run_live and readiness.ready:
        decision = decide_next_action(plan=plan, executed_steps=[step_1])
        assert decision["action_type"] in ("EXECUTE_TOOL", "TASK_COMPLETE")
        if decision["action_type"] == "EXECUTE_TOOL":
            assert agent_tool_registry.is_valid_tool(decision.get("tool_name"))

    # Turn 2 deterministic verification: Driver file exists and is readable
    target_driver_file = os.path.join(ws, "src", "drivers", f"{active_driver_name}.py")
    res_driver = tools.read_file(target_driver_file)
    assert res_driver.success is True
    assert "class SQLiteDriver" in res_driver.output


# ─────────────────────────────────────────────────────────────────────────────
# Journey E: Failure, Permission, and Recovery
# ─────────────────────────────────────────────────────────────────────────────

def test_journey_e_failure_permission_and_recovery(unfamiliar_project_fixture, monkeypatch):
    """Journey E: Exercises all 5 fail-closed boundaries (model, path, command, concurrency, verification)."""
    ws = unfamiliar_project_fixture

    # 1. Missing or unavailable configured model fails closed
    monkeypatch.setattr(
        ollama_service,
        "verify_ready",
        lambda: OllamaReadinessStatus(
            ready=False,
            ollama_url="http://localhost:11434",
            model="unpulled_fine_tuned_model:latest",
            model_available=False,
            error_code="CONFIGURED_MODEL_UNAVAILABLE",
            error_message="Model is not downloaded or running.",
        ),
    )
    with pytest.raises(PlannerError) as exc_info:
        generate_task_plan("Inspect workspace files", workspace_path=ws)
    assert exc_info.value.code == "CONFIGURED_MODEL_UNAVAILABLE"

    # 2. Rejected unauthorized path
    res_unauth = tools.read_file("C:\\Windows\\System32\\drivers\\etc\\hosts")
    assert res_unauth.success is False
    assert res_unauth.error_code in ("PATH_NOT_AUTHORIZED", "SecurityContainmentError")

    # 3. Failed subprocess with honest non-zero exit code
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    res_fail_cmd = tools.execute_command(
        command="python -c \"import sys; sys.exit(42)\"",
        cwd=ws,
    )
    assert res_fail_cmd.success is False
    assert res_fail_cmd.output["exit_code"] == 42
    assert res_fail_cmd.error_code == "COMMAND_FAILED"

    # 4. Concurrent file modification rejects stale hash
    target_f = os.path.join(ws, "src", "billing_engine", "calculator.py")
    meta_orig = tools.get_file_metadata(target_f)
    stale_hash = meta_orig.output["sha256"]

    # External modification occurs
    with open(target_f, "a", encoding="utf-8") as f:
        f.write("\n# Concurrent edit by another process\n")

    res_patch_stale = tools.apply_file_patch(
        path=target_f,
        new_content="def compute_taxed_amount(): return 0.0\n",
        expected_hash=stale_hash,
    )
    assert res_patch_stale.success is False
    assert res_patch_stale.error_code == "CONCURRENT_MODIFICATION"
    assert "Concurrent edit by another process" in open(target_f, "r", encoding="utf-8").read()

    # 5. Verification failure strictly prevents COMPLETED status
    plan_failing_veri = WorkspaceTaskPlan(
        task_id=f"fail_veri_{uuid.uuid4().hex[:6]}",
        objective="Inspect files and verify missing phantom artifact",
        workspace_path=ws,
        steps=[
            TaskStep(
                step_id="step_read_manifest",
                tool_name="read_file",
                arguments={"path": os.path.join(ws, "pyproject.toml")},
            )
        ],
        verification_criteria=[
            {"type": "file_exists", "path": os.path.join(ws, "phantom_never_exists.txt"), "description": "Phantom file check"}
        ],
        summary={"repair_attempts": agent_config.MAX_REPAIR_ATTEMPTS},
    )
    task_orchestrator.register_plan(plan_failing_veri)
    res_veri = task_orchestrator.execute_task(plan_failing_veri.task_id)
    assert res_veri.status == "FAILED"
    assert res_veri.status != "COMPLETED"
    assert "verification" in res_veri.error.lower()
