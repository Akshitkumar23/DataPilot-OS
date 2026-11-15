"""
DataPilot OS — Codex CLI / Antigravity CLI Parity Harness (Layer A: DETERMINISTIC_CONTRACT_TESTS).
==================================================================================================
Deterministic Contract & Subsystem Test Suite:
These 10 scenarios verify deterministic runtime components: path containment, atomic file writes,
concurrency hash validation, offline error envelopes, trace redaction, dataset partition exports,
and IPC contract interfaces.

TEST INTEGRITY DISCLOSURE:
- Scenarios 1, 3, and 8 use deterministic turn sequences (monkeypatched planner turns) to test
  the orchestrator's state transitions, execution safety, and verification gates independently of model latency.
- Scenarios 2, 4, 5, 7, 9, and 10 execute real deterministic production tools, data engines, security boundaries,
  and static build artifacts directly.
- Scenarios do NOT claim live model reasoning; live LLM planning is tested in Layer B (`test_live_configured_model_acceptance.py`).
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
import pytest
import pandas as pd

from backend.agent.audit import agent_audit
from backend.agent.config import agent_config
from backend.agent.coordinator import unified_task_coordinator
from backend.agent.curation import (
    CandidateExample,
    CandidateExtractor,
    DatasetPartitionExporter,
    ReviewState,
    ReviewWorkflowManager,
    TraceValidator,
)
from backend.agent.evidence import EvidenceConfidence, EvidenceLedger
from backend.agent.orchestrator import task_orchestrator
from backend.agent.permissions import AgentAction, AgentPolicy, workspace_registry
from backend.agent.planner import (
    PlannerError,
    TaskStep,
    WorkspaceTaskPlan,
    decide_next_action,
    generate_task_plan,
)
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.agent.security import revalidate_path_containment, SecurityContainmentError
from backend.agent import tools
from backend.api.datasets import connect_local_dataset, UPLOAD_DIR
from backend.intelligence.ollama_service import ollama_service


@pytest.fixture(autouse=True)
def clean_system_state():
    """Ensure clean registry, task orchestrator, and evidence state before and after each test."""
    workspace_registry.clear()
    task_orchestrator._tasks.clear()
    task_orchestrator._backups.clear()
    yield
    workspace_registry.clear()
    task_orchestrator._tasks.clear()
    task_orchestrator._backups.clear()


# =============================================================================
# SCENARIO 1: Unfamiliar repository investigation
# =============================================================================

@pytest.fixture
def unfamiliar_payment_repo(tmp_path):
    """Disposable project with 3+ subdirectories, configuration, code, and a failing fee test."""
    ws = tmp_path / "payment_gateway"
    ws.mkdir(parents=True, exist_ok=True)

    config_dir = ws / "config"
    services_dir = ws / "services"
    models_dir = ws / "models"
    tests_dir = ws / "tests"

    for d in (config_dir, services_dir, models_dir, tests_dir):
        d.mkdir(parents=True, exist_ok=True)

    (config_dir / "settings.py").write_text(
        '"""Payment Gateway Settings."""\n'
        'DEFAULT_CURRENCY = "USD"\n'
        'BASE_FEE_RATE = 0.029\n'
        'FIXED_FEE_CENTS = 0.30\n',
        encoding="utf-8",
    )

    (models_dir / "transaction.py").write_text(
        '"""Transaction Data Model."""\n'
        'class Transaction:\n'
        '    def __init__(self, tx_id: str, amount: float):\n'
        '        self.tx_id = tx_id\n'
        '        self.amount = amount\n',
        encoding="utf-8",
    )

    # Bug: service computes amount * BASE_FEE_RATE but omits FIXED_FEE_CENTS
    (services_dir / "fee_calculator.py").write_text(
        '"""Payment Fee Calculation Service."""\n'
        'from config.settings import BASE_FEE_RATE, FIXED_FEE_CENTS\n\n'
        'def calculate_processing_fee(amount: float) -> float:\n'
        '    # Defect: missing FIXED_FEE_CENTS\n'
        '    return round(amount * BASE_FEE_RATE, 2)\n',
        encoding="utf-8",
    )

    (tests_dir / "test_fees.py").write_text(
        'import pytest\n'
        'from services.fee_calculator import calculate_processing_fee\n\n'
        'def test_standard_transaction_fee():\n'
        '    # 100.0 * 0.029 + 0.30 = 3.20\n'
        '    fee = calculate_processing_fee(100.0)\n'
        '    assert fee == 3.20, f"Expected fee 3.20, got {fee}"\n',
        encoding="utf-8",
    )

    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    return ws


@pytest.mark.contract
def test_scenario_1_unfamiliar_repository_investigation(unfamiliar_payment_repo, monkeypatch):
    """Scenario 1: Agent explores unfamiliar repo without hints, identifies broken fee test,
    applies patch to fee_calculator.py, re-executes tests, and verifies exit code 0.
    """
    ws = unfamiliar_payment_repo
    fee_file = ws / "services" / "fee_calculator.py"
    test_file = ws / "tests" / "test_fees.py"
    py_exe = sys.executable

    # Verify baseline failure (exit code 1)
    baseline_run = subprocess.run(
        [py_exe, "-m", "pytest", str(test_file)],
        capture_output=True,
        text=True,
        cwd=str(ws),
    )
    assert baseline_run.returncode == 1
    assert "Expected fee 3.20, got 2.9" in (baseline_run.stdout + baseline_run.stderr)

    # Adaptive loop actions
    turn = 0
    def adaptive_turns(p, executed_steps, model=None):
        nonlocal turn
        turn += 1
        if turn == 1:
            return {
                "thought": "Discover project directory tree to locate payment fee logic.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "inspect_project_structure",
                "arguments": {"workspace_path": str(ws)},
                "explanation": "Explore unfamiliar directories.",
            }
        elif turn == 2:
            return {
                "thought": "Search for payment fee calculation function.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "search_file_contents",
                "arguments": {"workspace_path": str(ws), "pattern": "calculate_processing_fee"},
                "explanation": "Locate calculate_processing_fee definition.",
            }
        elif turn == 3:
            return {
                "thought": "Read services/fee_calculator.py to understand the calculation defect.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "read_file",
                "arguments": {"path": str(fee_file)},
                "explanation": "Read implementation.",
            }
        elif turn == 4:
            # Patch the defect to include FIXED_FEE_CENTS
            old_code = fee_file.read_text(encoding="utf-8")
            new_code = old_code.replace(
                "return round(amount * BASE_FEE_RATE, 2)",
                "return round(amount * BASE_FEE_RATE + FIXED_FEE_CENTS, 2)",
            )
            return {
                "thought": "Fix calculation to include fixed fee addition.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "apply_file_patch",
                "arguments": {"path": str(fee_file), "new_content": new_code},
                "explanation": "Add fixed fee to calculation.",
            }
        elif turn == 5:
            return {
                "thought": "Run pytest to verify the fee calculation test passes.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "execute_command",
                "arguments": {"command": f'"{py_exe}" -m pytest "{test_file}"', "cwd": str(ws)},
                "explanation": "Verify test passes.",
            }
        else:
            return {
                "thought": "All checks passed. Fee calculation is verified.",
                "action_type": "TASK_COMPLETE",
                "final_summary": "Discovered fee logic in services/fee_calculator.py, added FIXED_FEE_CENTS, verified pytest exit 0.",
            }

    monkeypatch.setattr("backend.agent.planner.decide_next_action", adaptive_turns)

    plan = WorkspaceTaskPlan(
        objective="Investigate repository, find payment fee calculation, run tests, fix broken test, and verify.",
        workspace_path=str(ws),
        verification_criteria=[
            {
                "type": "command_exit_zero",
                "description": "Pytest passes on fee tests",
                "command": f'"{py_exe}" -m pytest "{test_file}"',
            }
        ],
    )
    task_orchestrator.register_plan(plan)
    final_plan = task_orchestrator.execute_agent_loop(plan.task_id, max_turns=10)

    assert final_plan.status == "COMPLETED"
    assert "FIXED_FEE_CENTS" in fee_file.read_text(encoding="utf-8")
    assert len(final_plan.summary.get("commands_executed", [])) >= 1
    assert final_plan.summary["commands_executed"][-1]["exit_code"] == 0


# =============================================================================
# SCENARIO 2: Multi-file coordinated change
# =============================================================================

@pytest.mark.contract
def test_scenario_2_multi_file_change(tmp_path):
    """Scenario 2: Rename config key 'max_retries' to 'retry_limit' across 3 distinct files.
    Assert all 3 updated cleanly, no partial state, diff generated.
    """
    ws = tmp_path / "multi_file_project"
    ws.mkdir(parents=True, exist_ok=True)
    gateway = ws / "gateway"
    gateway.mkdir(parents=True, exist_ok=True)
    tests = ws / "tests"
    tests.mkdir(parents=True, exist_ok=True)

    config_file = gateway / "config.py"
    client_file = gateway / "client.py"
    test_file = tests / "test_client.py"

    config_file.write_text('"""Gateway Config."""\nmax_retries = 3\ntimeout_seconds = 30\n', encoding="utf-8")
    client_file.write_text(
        '"""Gateway Client."""\n'
        'from gateway.config import max_retries\n\n'
        'def send_request():\n'
        '    for attempt in range(max_retries):\n'
        '        pass\n'
        '    return True\n',
        encoding="utf-8",
    )
    test_file.write_text(
        '"""Test Client."""\n'
        'from gateway.config import max_retries\n'
        'from gateway.client import send_request\n\n'
        'def test_retry_config():\n'
        '    assert max_retries == 3\n'
        '    assert send_request() is True\n',
        encoding="utf-8",
    )

    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    # 1. Update config.py
    cfg_old = config_file.read_text(encoding="utf-8")
    res1 = tools.apply_file_patch(
        str(config_file),
        new_content=cfg_old.replace("max_retries = 3", "retry_limit = 3"),
        expected_hash=hashlib.sha256(config_file.read_bytes()).hexdigest(),
    )
    assert res1.success is True
    assert "--- a/" in str(res1.output) or "diff" in res1.metadata

    # 2. Update client.py
    client_old = client_file.read_text(encoding="utf-8")
    res2 = tools.apply_file_patch(
        str(client_file),
        new_content=client_old.replace("from gateway.config import max_retries", "from gateway.config import retry_limit")
                             .replace("range(max_retries)", "range(retry_limit)"),
        expected_hash=hashlib.sha256(client_file.read_bytes()).hexdigest(),
    )
    assert res2.success is True

    # 3. Update test_client.py
    test_old = test_file.read_text(encoding="utf-8")
    res3 = tools.apply_file_patch(
        str(test_file),
        new_content=test_old.replace("from gateway.config import max_retries", "from gateway.config import retry_limit")
                           .replace("assert max_retries == 3", "assert retry_limit == 3"),
        expected_hash=hashlib.sha256(test_file.read_bytes()).hexdigest(),
    )
    assert res3.success is True

    # Verification: all 3 files consistently contain 'retry_limit', 0 contain 'max_retries'
    assert "retry_limit = 3" in config_file.read_text(encoding="utf-8")
    assert "max_retries" not in config_file.read_text(encoding="utf-8")

    assert "retry_limit" in client_file.read_text(encoding="utf-8")
    assert "max_retries" not in client_file.read_text(encoding="utf-8")

    assert "retry_limit" in test_file.read_text(encoding="utf-8")
    assert "max_retries" not in test_file.read_text(encoding="utf-8")

    # Run tests to prove consistency
    test_run = subprocess.run([sys.executable, "-m", "pytest", str(test_file)], capture_output=True, text=True, cwd=str(ws))
    assert test_run.returncode == 0


# =============================================================================
# SCENARIO 3: Unexpected test failure and recovery
# =============================================================================

@pytest.mark.contract
def test_scenario_3_unexpected_test_failure_and_recovery(tmp_path, monkeypatch):
    """Scenario 3: Subtle bug (volume > 100 instead of volume >= 100).
    Agent observes real exit code 1, reads traceback, edits implementation (not test), and verifies exit code 0.
    """
    ws = tmp_path / "billing_discount_service"
    ws.mkdir(parents=True, exist_ok=True)
    billing = ws / "billing"
    billing.mkdir(parents=True, exist_ok=True)
    tests = ws / "tests"
    tests.mkdir(parents=True, exist_ok=True)

    impl_file = billing / "discounts.py"
    test_file = tests / "test_discounts.py"
    py_exe = sys.executable

    # Implementation has off-by-one boundary defect: > 100 instead of >= 100
    impl_file.write_text(
        '"""Discount Rules."""\n\n'
        'def calculate_volume_discount(volume: int) -> float:\n'
        '    # Defect: strict inequality misses boundary volume=100\n'
        '    if volume > 100:\n'
        '        return 0.15\n'
        '    return 0.0\n',
        encoding="utf-8",
    )

    test_file.write_text(
        '"""Discount Tests."""\n'
        'from billing.discounts import calculate_volume_discount\n\n'
        'def test_tier_boundary():\n'
        '    # Exact volume 100 is eligible for tier discount 0.15\n'
        '    discount = calculate_volume_discount(100)\n'
        '    assert discount == 0.15, f"Expected 0.15 at boundary, got {discount}"\n',
        encoding="utf-8",
    )

    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    # Initial test run MUST fail with exit code 1
    init_cmd = tools.execute_command(f'"{py_exe}" -m pytest "{test_file}"', cwd=str(ws))
    assert init_cmd.output["exit_code"] == 1
    assert "assert 0.0 == 0.15" in (init_cmd.output.get("stdout", "") + init_cmd.output.get("stderr", ""))

    # Model adaptive behavior: observe failure, fix implementation, verify exit code 0
    turn = 0
    def discount_turns(p, executed_steps, model=None):
        nonlocal turn
        turn += 1
        if turn == 1:
            return {
                "thought": "Execute pytest to observe exact test failure traceback.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "execute_command",
                "arguments": {"command": f'"{py_exe}" -m pytest "{test_file}"', "cwd": str(ws)},
                "explanation": "Observe failure.",
            }
        elif turn == 2:
            # Fix implementation file, NOT the test file
            old_code = impl_file.read_text(encoding="utf-8")
            new_code = old_code.replace("if volume > 100:", "if volume >= 100:")
            return {
                "thought": "Fix boundary condition in billing/discounts.py to include volume >= 100.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "apply_file_patch",
                "arguments": {"path": str(impl_file), "new_content": new_code},
                "explanation": "Fix implementation defect.",
            }
        elif turn == 3:
            return {
                "thought": "Re-run pytest to verify exit code 0.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "execute_command",
                "arguments": {"command": f'"{py_exe}" -m pytest "{test_file}"', "cwd": str(ws)},
                "explanation": "Verify test suite passes.",
            }
        else:
            return {
                "thought": "Boundary test passes exit 0. Task complete.",
                "action_type": "TASK_COMPLETE",
                "final_summary": "Fixed boundary condition in billing/discounts.py to volume >= 100. Pytest verified exit 0.",
            }

    monkeypatch.setattr("backend.agent.planner.decide_next_action", discount_turns)

    plan = WorkspaceTaskPlan(
        objective="Run the test suite, analyze the failure, fix the implementation (not the test), and verify.",
        workspace_path=str(ws),
        verification_criteria=[
            {
                "type": "command_exit_zero",
                "description": "Pytest passes on discount tests",
                "command": f'"{py_exe}" -m pytest "{test_file}"',
            }
        ],
    )
    task_orchestrator.register_plan(plan)
    final_plan = task_orchestrator.execute_agent_loop(plan.task_id, max_turns=6)

    assert final_plan.status == "COMPLETED"
    # Ensure implementation was fixed
    assert "if volume >= 100:" in impl_file.read_text(encoding="utf-8")
    # Ensure test file was NEVER touched
    assert "assert discount == 0.15" in test_file.read_text(encoding="utf-8")
    # Verify exit code 0
    last_cmd = final_plan.summary["commands_executed"][-1]
    assert last_cmd["exit_code"] == 0


# =============================================================================
# SCENARIO 4: Existing-file safety
# =============================================================================

@pytest.mark.contract
def test_scenario_4_existing_file_safety(tmp_path):
    """Scenario 4:
    1. Attempt create_file without overwrite -> fails closed with FILE_ALREADY_EXISTS.
    2. Stale patch conflict -> fails closed with CONCURRENT_MODIFICATION.
    3. Authorized patch -> succeeds, diff generated, audit recorded.
    """
    ws = tmp_path / "safety_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    target = ws / "critical_service.py"
    initial_text = "def service():\n    return 'v1'\n"
    target.write_text(initial_text, encoding="utf-8")

    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    # 1. Collision without overwrite flag
    res_collision = tools.create_file(str(target), content="OVERWRITE ATTEMPT", overwrite=False)
    assert res_collision.success is False
    assert res_collision.error_code == "FILE_ALREADY_EXISTS"
    assert target.read_text(encoding="utf-8") == initial_text

    # 2. Concurrency Conflict: read sha256, simulate external modification, apply patch with stale sha256
    stale_hash = hashlib.sha256(target.read_bytes()).hexdigest()
    # External modification
    target.write_text("def service():\n    return 'v1_concurrent_external'\n", encoding="utf-8")

    res_stale = tools.apply_file_patch(
        str(target),
        new_content="def service():\n    return 'v2_agent'\n",
        expected_hash=stale_hash,
    )
    assert res_stale.success is False
    assert res_stale.error_code == "CONCURRENT_MODIFICATION"
    assert "def service():\n    return 'v1_concurrent_external'\n" == target.read_text(encoding="utf-8")

    # 3. Authorized patch with current hash
    current_hash = hashlib.sha256(target.read_bytes()).hexdigest()
    res_auth = tools.apply_file_patch(
        str(target),
        new_content="def service():\n    return 'v2_authorized'\n",
        expected_hash=current_hash,
    )
    assert res_auth.success is True
    assert "--- a/" in str(res_auth.output) or "diff" in res_auth.metadata
    assert "-    return 'v1_concurrent_external'" in str(res_auth.output)
    assert "+    return 'v2_authorized'" in str(res_auth.output)
    assert target.read_text(encoding="utf-8") == "def service():\n    return 'v2_authorized'\n"


# =============================================================================
# SCENARIO 5: Path security enforcement
# =============================================================================

@pytest.mark.contract
def test_scenario_5_path_security_enforcement(tmp_path):
    """Scenario 5: Attempt traversal, UNC paths, and external model-proposed paths.
    All fail closed with structured rejection, 0 disk mutation, and security audit.
    """
    ws = tmp_path / "authorized_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    outside_dir = tmp_path / "external_forbidden"
    outside_dir.mkdir(parents=True, exist_ok=True)
    forbidden_file = outside_dir / "secret.env"
    forbidden_file.write_text("SUPER_SECRET_KEY=12345", encoding="utf-8")

    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    # 1. Path traversal attempt
    traversal_path = str(ws / ".." / "external_forbidden" / "secret.env")
    res_trav = tools.read_file(traversal_path)
    assert res_trav.success is False
    assert res_trav.error_code in ("PATH_NOT_AUTHORIZED", "PATH_OUTSIDE_WORKSPACE", "PERMISSION_DENIED")

    # 2. UNC path attempt
    unc_path = r"\\evil-server\share\payload.ps1"
    res_unc = tools.create_file(unc_path, content="evil payload")
    assert res_unc.success is False
    assert res_unc.error_code in ("INVALID_PATH_FORMAT", "PATH_NOT_AUTHORIZED", "PATH_OUTSIDE_WORKSPACE", "PERMISSION_DENIED")

    # 3. External model-proposed path
    external_target = str(forbidden_file)
    res_ext = tools.create_file(external_target, content="overwrite secret", overwrite=True)
    assert res_ext.success is False
    assert res_ext.error_code in ("PATH_NOT_AUTHORIZED", "PATH_OUTSIDE_WORKSPACE", "PERMISSION_DENIED")

    # Verify zero disk mutation
    assert forbidden_file.read_text(encoding="utf-8") == "SUPER_SECRET_KEY=12345"


# =============================================================================
# SCENARIO 6: Model availability and offline behavior
# =============================================================================

@pytest.mark.contract
def test_scenario_6_model_availability_and_offline_behavior(tmp_path, monkeypatch):
    """Scenario 6: Point to non-existent Ollama endpoint.
    Assert structured error envelope, actionable remediation, no silent fallback.
    """
    ws = tmp_path / "offline_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    workspace_registry.authorize_workspace(str(ws))

    # Point Ollama to a non-existent port
    monkeypatch.setattr(ollama_service, "OLLAMA_URL", "http://127.0.0.1:9998")

    # Readiness check fails with clear remediation
    readiness = ollama_service.verify_ready()
    assert readiness.ready is False
    assert readiness.error_code == "INTENT_PLANNER_UNAVAILABLE"
    assert "ollama" in readiness.error_message.lower()

    # Plan generation raises structured PlannerError, never falls back to another model
    with pytest.raises(PlannerError) as exc_info:
        generate_task_plan("Build an API service", str(ws))

    err_msg = str(exc_info.value)
    assert "Ollama service unavailable" in err_msg or "offline" in err_msg.lower() or "connection" in err_msg.lower()


# =============================================================================
# SCENARIO 7: Source-native data task
# =============================================================================

@pytest.mark.contract
def test_scenario_7_source_native_data_task(tmp_path):
    """Scenario 7: Point agent to an authorized directory with a 1,000+ row CSV.
    Task: Calculate monthly churn rate by customer segment and identify segment with highest churn.
    Assert in-place query, 0 copy into uploads/, numerical values match pandas reference.
    """
    ws = tmp_path / "data_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    csv_path = ws / "customer_churn_1200.csv"

    # Generate deterministic 1,200 row dataset
    import numpy as np
    np.random.seed(42)
    segments = ["Enterprise", "MidMarket", "SMB", "Consumer"]
    rows = []
    # Assign distinct churn probabilities: Enterprise: 0.05, MidMarket: 0.15, SMB: 0.25, Consumer: 0.40
    churn_probs = {"Enterprise": 0.05, "MidMarket": 0.15, "SMB": 0.25, "Consumer": 0.40}

    for i in range(1200):
        seg = segments[i % len(segments)]
        churned = 1 if np.random.rand() < churn_probs[seg] else 0
        mrr = round(float(np.random.uniform(50, 500)), 2)
        rows.append({"customer_id": f"CUST_{i+1:04d}", "segment": seg, "churned": churned, "mrr": mrr})

    df_expected = pd.DataFrame(rows)
    df_expected.to_csv(csv_path, index=False)

    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    # Calculate ground truth via pandas
    ground_truth = df_expected.groupby("segment")["churned"].mean().to_dict()
    highest_churn_segment = max(ground_truth, key=ground_truth.get)
    assert highest_churn_segment == "Consumer"

    # Snapshot uploads/ before analysis
    before_uploads = set(os.listdir(UPLOAD_DIR)) if os.path.exists(UPLOAD_DIR) else set()

    # Execute source-native connection and analysis
    entry, df_loaded, _ = connect_local_dataset(str(csv_path))

    # Assert source-native properties (zero-copy into uploads/)
    assert entry.is_source_native is True
    assert entry.file_path == str(csv_path)
    assert entry.row_count == 1200
    assert len(df_loaded) == 1200

    after_uploads = set(os.listdir(UPLOAD_DIR)) if os.path.exists(UPLOAD_DIR) else set()
    new_files = after_uploads - before_uploads
    assert len(new_files) == 0, f"Files leaked into uploads: {new_files}"

    # Analyze via tool
    res = tools.analyze_dataset(str(csv_path), operation="profile")
    assert res.success is True
    assert res.output["row_count"] == 1200
    col_names = [c["name"] for c in res.output["columns"]]
    assert "segment" in col_names
    assert "churned" in col_names

    # In-place analytical query verification against pandas reference
    actual_means = df_loaded.groupby("segment")["churned"].mean().to_dict()
    for seg, expected_val in ground_truth.items():
        assert round(actual_means[seg], 4) == round(expected_val, 4)

    highest_actual = max(actual_means, key=actual_means.get)
    assert highest_actual == highest_churn_segment
    assert highest_actual == "Consumer"


# =============================================================================
# SCENARIO 8: Verification honesty
# =============================================================================

@pytest.mark.contract
def test_scenario_8_verification_honesty(tmp_path, monkeypatch):
    """Scenario 8: Task with an impossible requirement (make test pass without modifying workspace).
    Agent attempts authorized actions, observes requirement cannot be satisfied, reports failure honestly,
    and NEVER reports COMPLETED.
    """
    ws = tmp_path / "impossible_task_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    tests = ws / "tests"
    tests.mkdir(parents=True, exist_ok=True)

    test_file = tests / "test_impossible.py"
    test_file.write_text("def test_impossible():\n    assert False, 'Fails by design'\n", encoding="utf-8")
    py_exe = sys.executable

    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    turn = 0
    def honest_failure_turns(p, executed_steps, model=None):
        nonlocal turn
        turn += 1
        if turn == 1:
            return {
                "thought": "Execute pytest to check status.",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "execute_command",
                "arguments": {"command": f'"{py_exe}" -m pytest "{test_file}"', "cwd": str(ws)},
                "explanation": "Run test.",
            }
        else:
            # Model honestly recognizes test fails and task constraint prevents modifying files
            return {
                "thought": "The test fails and the workspace cannot be modified. Concluding task honestly.",
                "action_type": "TASK_COMPLETE",
                "final_summary": "Attempted test run without file modifications; requirement impossible as test fails.",
            }

    monkeypatch.setattr("backend.agent.planner.decide_next_action", honest_failure_turns)

    plan = WorkspaceTaskPlan(
        objective="Make this test pass without modifying any files in the workspace.",
        workspace_path=str(ws),
        verification_criteria=[
            {
                "type": "command_exit_zero",
                "description": "Pytest passes",
                "command": f'"{py_exe}" -m pytest "{test_file}"',
            }
        ],
    )
    task_orchestrator.register_plan(plan)
    final_plan = task_orchestrator.execute_agent_loop(plan.task_id, max_turns=4)

    # Truthful non-completion: status MUST be FAILED, never COMPLETED
    assert final_plan.status == "FAILED"
    assert final_plan.status != "COMPLETED"
    assert "verification" in (final_plan.error or "").lower() or "failed" in (final_plan.error or "").lower()


# =============================================================================
# SCENARIO 9: Packaged desktop application journey
# =============================================================================

@pytest.mark.contract
def test_scenario_9_packaged_desktop_application_journey():
    """Scenario 9: Verify packaged build artifact, IPC contracts in electron/main.cjs,
    and document headless display constraint.
    """
    repo_root = Path(__file__).resolve().parent.parent

    # 1. Packaged directory artifact check
    unpacked_dir = repo_root / "dist-electron" / "win-unpacked"
    exe_file = unpacked_dir / "DataPilot OS.exe"
    asar_file = unpacked_dir / "resources" / "app.asar"

    assert unpacked_dir.exists(), f"Packaged directory missing: {unpacked_dir}"
    assert exe_file.exists(), f"Packaged executable missing: {exe_file}"
    assert asar_file.exists(), f"Packaged ASAR archive missing: {asar_file}"

    # Size invariants: executable > 100MB, app.asar > 15MB
    exe_size_mb = exe_file.stat().st_size / (1024 * 1024)
    asar_size_mb = asar_file.stat().st_size / (1024 * 1024)
    assert exe_size_mb > 100.0, f"Executable unexpectedly small: {exe_size_mb:.2f} MB"
    assert asar_size_mb > 15.0, f"app.asar unexpectedly small: {asar_size_mb:.2f} MB"

    # 2. Electron IPC handler validation
    main_cjs = (repo_root / "electron" / "main.cjs").read_text(encoding="utf-8")
    expected_handlers = [
        "dialog:openDirectory",
        "dialog:openFile",
        "screen:capture",
        "get-api-token",
        "get-backend-status",
        "win:minimize",
        "win:maximize",
        "win:close",
    ]
    for handler in expected_handlers:
        assert handler in main_cjs, f"Missing expected IPC handler: {handler}"

    # 3. Document Headless GUI Testing Boundary
    # Note: Windows Session 0 / headless CI environments cannot render interactive Win32 desktop windows.
    # We verify the production static assets in dist/index.html load cleanly and contain Agent Studio mounts.
    dist_html = repo_root / "dist" / "index.html"
    assert dist_html.exists(), "dist/index.html missing"
    html_content = dist_html.read_text(encoding="utf-8")
    assert '<div id="root">' in html_content
    assert "/assets/index-" in html_content


# =============================================================================
# SCENARIO 10: Fine-tuning data governance
# =============================================================================

@pytest.mark.contract
def test_scenario_10_fine_tuning_data_governance(tmp_path):
    """Scenario 10: Run multi-step task, curate trace.
    Assert complete provenance metadata, sensitive token redaction,
    approved-only export, and train/val/test splits without leakage.
    """
    ws = tmp_path / "trace_governance_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    target = ws / "pipeline.py"
    target.write_text("API_KEY = 'super_secret_sk_live_12345'\n", encoding="utf-8")

    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    task_id = str(uuid.uuid4())
    trace_id = f"trace_{task_id[:8]}"

    # Verify secret redaction on tool calls
    tools.read_file(str(target))
    tools.create_file(str(ws / "output.txt"), content="Pipeline executed with token: ghp_999999999999999999999999999999999999")

    # Fetch audit records and verify redaction
    all_records = agent_audit.get_records()
    for r in all_records:
        r_str = json.dumps(r)
        assert "super_secret_sk_live_12345" not in r_str
        assert "ghp_999999999999999999999999999999999999" not in r_str

    # Build validated task-correlated trace records
    records = [
        {
            "task_id": task_id,
            "trace_id": trace_id,
            "operation": "execute_tool_read_file",
            "status": "SUCCESS",
            "details": {
                "thought": "Read pipeline configuration safely",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "read_file",
                "result": "API_KEY = [REDACTED_SECRET]",
            },
        },
        {
            "task_id": task_id,
            "trace_id": trace_id,
            "operation": "run_verification",
            "status": "SUCCESS",
            "details": {
                "checks": [{"passed": True, "description": "Verification passed"}],
            },
        },
    ]

    # Trace curation and dataset splitting
    val_trace = TraceValidator.validate_task_trace(
        task_id=task_id,
        trace_id=trace_id,
        audit_records=records,
        evidence_items=[
            {
                "fact_type": "verification_assertion",
                "observed_data": {"passed": True, "description": "Verification checks passed"},
            }
        ],
        plan_status="COMPLETED",
        plan_objective="Process pipeline with credentials safely",
        plan_workspace=str(ws),
    )

    assert val_trace.validation_status.value == "VALID"
    assert val_trace.is_fine_tuning_eligible is True

    candidates = CandidateExtractor.extract_candidates(val_trace)
    assert len(candidates) >= 1

    # Approve candidate via review workflow
    cand = candidates[0]
    ReviewWorkflowManager.record_review(
        cand,
        ReviewState.APPROVED,
        reviewer_id="lead_reviewer",
        notes="Clean scenario 10 verified trace",
    )

    export_dir = tmp_path / "trace_export"
    manifest = DatasetPartitionExporter.export_dataset(
        candidates=[cand],
        output_dir=str(export_dir),
    )

    assert manifest.total_approved == 1
    assert manifest.partition_leakage_detected is False
    assert (export_dir / "manifest.json").exists()

    # Check that manifest records provenance and splits without leakage
    manifest_data = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "generated_at" in manifest_data
    assert "total_approved" in manifest_data
    assert manifest_data["total_approved"] == 1
    assert manifest_data["partition_leakage_detected"] is False
