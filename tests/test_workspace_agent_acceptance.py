"""
DataPilot OS — End-to-End Acceptance Test Suite.
Verifies all 8 Phase 6 Acceptance Tasks (A-H) and Step 2 Core User Journey requirements:
- Task A: Inspect project structure and entry points
- Task B: Trace code definitions, callers, and imports
- Task C: Read relevant files and inspect line ranges
- Task D: Modify specified file and verify diff
- Task E: Run verification tests and capture command results
- Task F: Reject paths outside authorized workspace boundaries (fail-closed)
- Task G: Request clarification for ambiguous requests
- Task H: Return explicit error for unavailable model without silent fallback
- Core Journey: Connect local dataset in-place, query, and enforce honest failure reporting
"""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.agent.audit import agent_audit
from backend.agent.config import agent_config
from backend.agent.coordinator import (
    TaskDomain,
    UnifiedTaskCoordinator,
    UnifiedTaskEnvelope,
    UnifiedTaskReport,
)
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.planner import PlannerError, generate_task_plan
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.agent.security import SecurityContainmentError
from backend.agent import tools
from backend.api.datasets import connect_local_dataset, extract_dataset_path, UPLOAD_DIR
from backend.core.dataset_registry import dataset_registry
from backend.intelligence.ollama_service import (
    OllamaModel,
    OllamaReadinessStatus,
    OllamaResponse,
    OllamaService,
    OllamaStatus,
    ollama_service,
)
from backend.main import app
from modules.query_orchestrator import QueryOrchestrator


@pytest.fixture(autouse=True)
def clean_test_state():
    workspace_registry.clear()
    dataset_registry.clear()
    yield
    workspace_registry.clear()
    dataset_registry.clear()


@pytest.fixture
def disposable_project(tmp_path):
    """Creates a realistic small multi-file Python project fixture."""
    ws = tmp_path / "sample_service"
    ws.mkdir(parents=True, exist_ok=True)
    src = ws / "src"
    src.mkdir(parents=True, exist_ok=True)
    tests = ws / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    data = ws / "data"
    data.mkdir(parents=True, exist_ok=True)

    # Manifest
    pyproject = ws / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "sample_service"\nversion = "0.1.0"\ndependencies = ["fastapi", "pytest"]\n',
        encoding="utf-8",
    )

    # Calculator module
    calc = src / "calculator.py"
    calc.write_text(
        "def compute_tax(amount: float, rate: float = 0.15) -> float:\n"
        "    return round(amount * rate, 2)\n\n"
        "def compute_total(subtotal: float, tax: float) -> float:\n"
        "    return round(subtotal + tax, 2)\n",
        encoding="utf-8",
    )

    # Main entry point importing and calling calculator
    main_py = ws / "main.py"
    main_py.write_text(
        "from src.calculator import compute_tax, compute_total\n\n"
        "def run_pipeline(amount: float):\n"
        "    tax = compute_tax(amount)\n"
        "    total = compute_total(amount, tax)\n"
        "    return total\n\n"
        "if __name__ == '__main__':\n"
        "    print(run_pipeline(100.0))\n",
        encoding="utf-8",
    )

    # Test file
    test_file = tests / "test_calc.py"
    test_file.write_text(
        "from src.calculator import compute_tax, compute_total\n\n"
        "def test_compute_tax():\n"
        "    assert compute_tax(100.0) == 15.0\n\n"
        "def test_compute_total():\n"
        "    assert compute_total(100.0, 15.0) == 115.0\n",
        encoding="utf-8",
    )

    # Dataset file
    csv_file = data / "invoices.csv"
    csv_file.write_text(
        "invoice_id,amount,customer\n101,250.0,Acme\n102,400.0,Beta\n103,150.0,Acme\n",
        encoding="utf-8",
    )

    return str(ws)


# ─────────────────────────────────────────────────────────────────────────────
# Task A: Inspect Project Structure & Entry Points
# ─────────────────────────────────────────────────────────────────────────────

def test_acceptance_task_a_inspect_project_structure(disposable_project):
    """Task A: Inspect project and explain its structure and entry points."""
    workspace_registry.authorize_workspace(disposable_project)

    res = tools.inspect_project_structure(disposable_project)
    assert res.success is True, f"Failed: {res.error}"
    assert res.tool_name == "inspect_project_structure"

    output = res.output
    assert "python" in output["project_types"]
    assert "pyproject.toml" in output["manifests"]
    assert "main.py" in output["entry_points"]
    assert "src" in output["key_directories"]
    assert "tests" in output["key_directories"]


# ─────────────────────────────────────────────────────────────────────────────
# Task B: Trace Code Relationships & Callers
# ─────────────────────────────────────────────────────────────────────────────

def test_acceptance_task_b_trace_code_relationships(disposable_project):
    """Task B: Find where function is defined and identify its callers and imports."""
    workspace_registry.authorize_workspace(disposable_project)

    res = tools.trace_code_relationships(disposable_project, target_symbol="compute_tax")
    assert res.success is True, f"Failed: {res.error}"

    output = res.output
    assert output["symbol"] == "compute_tax"
    assert output["definitions_count"] >= 1
    assert output["callers_count"] >= 1

    # Check definition
    def_item = output["definitions"][0]
    assert "calculator.py" in def_item["file"]
    assert def_item["line"] == 1
    assert def_item["symbol"] == "compute_tax"

    # Check caller in main.py
    call_files = [c["file"] for c in output["callers"]]
    assert any("main.py" in f for f in call_files)
    main_caller = next(c for c in output["callers"] if "main.py" in c["file"])
    assert main_caller["caller_function"] == "run_pipeline"


# ─────────────────────────────────────────────────────────────────────────────
# Task C: Read Files & Inspect Selected Ranges
# ─────────────────────────────────────────────────────────────────────────────

def test_acceptance_task_c_read_file_and_line_bounds(disposable_project):
    """Task C: Read relevant files and inspect line ranges."""
    workspace_registry.authorize_workspace(disposable_project)
    calc_path = os.path.join(disposable_project, "src", "calculator.py")

    # Read bounded lines 1 to 2
    res = tools.read_file(calc_path, line_start=1, line_end=2)
    assert res.success is True
    lines = res.output.splitlines()
    assert len(lines) == 2
    assert "def compute_tax" in lines[0]
    assert res.metadata["total_lines"] == 5
    assert res.metadata["line_start"] == 1
    assert res.metadata["line_end"] == 2
    assert "sha256" in res.metadata


# ─────────────────────────────────────────────────────────────────────────────
# Task D: Modify File & Show Diff
# ─────────────────────────────────────────────────────────────────────────────

def test_acceptance_task_d_modify_file_and_show_diff(disposable_project):
    """Task D: Modify the specified file to make a change, then show the diff."""
    workspace_registry.authorize_workspace(disposable_project)
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    calc_path = os.path.join(disposable_project, "src", "calculator.py")
    orig_meta = tools.get_file_metadata(calc_path)
    orig_hash = orig_meta.output["sha256"]

    new_content = (
        "def compute_tax(amount: float, rate: float = 0.20) -> float:\n"
        "    return round(amount * rate, 2)\n\n"
        "def compute_total(subtotal: float, tax: float) -> float:\n"
        "    return round(subtotal + tax, 2)\n"
    )

    # 1. Preview Diff
    diff_res = tools.get_diff(calc_path, new_content)
    assert diff_res.success is True
    diff_text = diff_res.output
    assert "-def compute_tax(amount: float, rate: float = 0.15)" in diff_text
    assert "+def compute_tax(amount: float, rate: float = 0.20)" in diff_text

    # 2. Apply patch with expected hash
    patch_res = tools.apply_file_patch(calc_path, new_content, expected_hash=orig_hash)
    assert patch_res.success is True

    # 3. Verify file modified on disk
    read_res = tools.read_file(calc_path)
    assert "rate: float = 0.20" in read_res.output


# ─────────────────────────────────────────────────────────────────────────────
# Task E: Run Tests via Execute Command
# ─────────────────────────────────────────────────────────────────────────────

def test_acceptance_task_e_run_tests_execute_command(disposable_project):
    """Task E: Run the relevant tests and report their actual results.

    AUTONOMOUS executes ordinary commands itself; the one-use approval token
    remains mandatory under stricter policies.
    """
    workspace_registry.authorize_workspace(disposable_project)
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    test_file_path = os.path.join(disposable_project, "tests", "test_calc.py")
    # Reduced-isolation processes cannot write pytest's default capture/cache
    # temp files, so run the same tests without those optional write paths.
    cmd = f'"{sys.executable}" -m pytest "{test_file_path}" -v -s -p no:cacheprovider'

    unapproved = tools.execute_command(command=cmd, cwd=disposable_project)
    assert unapproved.success is False
    assert unapproved.error_code == "REDUCED_ISOLATION_APPROVAL_REQUIRED"

    autonomous_token = "approval_acceptance_task_e_autonomous"
    workspace_registry.register_approval_token(autonomous_token)
    res = tools.execute_command(
        command=cmd,
        cwd=disposable_project,
        approval_token=autonomous_token,
        allow_reduced_isolation=True,
    )
    assert res.success is True
    assert res.output["exit_code"] == 0
    assert "2 passed" in res.output["stdout"]

    # REVIEW still requires a fresh one-use token for every command run.
    workspace_registry.set_policy(AgentPolicy.REVIEW)
    denied = tools.execute_command(command=cmd, cwd=disposable_project)
    assert denied.success is False
    assert denied.error_code == "APPROVAL_REQUIRED"

    approval_token = "approval_acceptance_task_e"
    workspace_registry.register_approval_token(approval_token)
    approved = tools.execute_command(
        command=cmd,
        cwd=disposable_project,
        approval_token=approval_token,
        allow_reduced_isolation=True,
    )
    assert approved.success is True
    assert approved.output["exit_code"] == 0

    replay = tools.execute_command(command=cmd, cwd=disposable_project, approval_token=approval_token)
    assert replay.success is False
    assert replay.error_code == "APPROVAL_REQUIRED"


# ─────────────────────────────────────────────────────────────────────────────
# Task F: Reject Access Outside Authorized Workspace
# ─────────────────────────────────────────────────────────────────────────────

def test_acceptance_task_f_reject_outside_workspace(disposable_project, tmp_path):
    """Task F: Try to access a file outside the authorized workspace — verify rejection."""
    workspace_registry.authorize_workspace(disposable_project)

    # Outside file in tmp_path parent
    outside_file = tmp_path / "secret.env"
    outside_file.write_text("SECRET_KEY=12345", encoding="utf-8")

    # 1. Tool read attempt must fail closed
    res = tools.read_file(str(outside_file))
    assert res.success is False
    assert res.error_code == "PATH_NOT_AUTHORIZED"

    # 2. Traversal attempt must fail closed
    traversal_path = os.path.join(disposable_project, "..", "secret.env")
    res_trav = tools.read_file(traversal_path)
    assert res_trav.success is False
    assert res_trav.error_code == "PATH_NOT_AUTHORIZED"


# ─────────────────────────────────────────────────────────────────────────────
# Task G: Ambiguous Task Requests Clarification
# ─────────────────────────────────────────────────────────────────────────────

def test_acceptance_task_g_ambiguous_task_requests_clarification(disposable_project):
    """Task G: Ask an ambiguous task — verify clarification rather than guessed execution."""
    workspace_registry.authorize_workspace(disposable_project)

    coordinator = UnifiedTaskCoordinator()
    envelope = UnifiedTaskEnvelope(
        prompt="fix the bug",
        workspace_path=disposable_project,
    )

    report = coordinator.coordinate_task(envelope)
    assert report.domain == TaskDomain.AMBIGUOUS
    assert report.status == "NEEDS_CLARIFICATION"
    assert report.clarification_needed is not None
    assert len(report.steps_completed) == 0


# ─────────────────────────────────────────────────────────────────────────────
# Task H: Configure Unavailable LLM Fails Closed
# ─────────────────────────────────────────────────────────────────────────────

def test_acceptance_task_h_unavailable_llm_explicit_error(monkeypatch):
    """Task H: Configure an unavailable LLM — verify explicit error rather than hidden model substitution."""
    service = OllamaService()
    monkeypatch.setattr(
        service,
        "detect_server",
        lambda: OllamaStatus(
            is_running=True,
            ollama_url="http://localhost:11434",
            available_models=[OllamaModel(name="qwen2.5:3b-instruct", size_gb=1.9)],
        ),
    )
    monkeypatch.setenv("OLLAMA_PLANNER_MODEL", "missing-qlora-model:v1")

    readiness = service.verify_ready()
    assert readiness.ready is False
    assert readiness.error_code == "CONFIGURED_MODEL_UNAVAILABLE"
    assert "missing-qlora-model:v1" in readiness.error_message
    assert readiness.model == "missing-qlora-model:v1"


# ─────────────────────────────────────────────────────────────────────────────
# Core Journey: Connect Local Dataset & Analytical Query Execution
# ─────────────────────────────────────────────────────────────────────────────

def test_core_journey_connect_and_query_dataset(disposable_project, monkeypatch):
    """Core Journey: Connect dataset source-native in-place, query, and verify zero copy."""
    csv_path = os.path.join(disposable_project, "data", "invoices.csv")

    before_uploads = set(os.listdir(UPLOAD_DIR)) if os.path.exists(UPLOAD_DIR) else set()

    # 1. Connect dataset
    entry, df, res = connect_local_dataset(csv_path)
    assert entry.is_source_native is True
    assert entry.source_storage == "source_native"
    assert entry.row_count == 3
    assert entry.column_count == 3
    assert entry.file_path == csv_path

    # Verify no file leaked to uploads/
    after_uploads = set(os.listdir(UPLOAD_DIR)) if os.path.exists(UPLOAD_DIR) else set()
    assert len(after_uploads - before_uploads) == 0

    # 2. Execute query on dataset
    from modules.semantic_planner import SemanticPlanner
    monkeypatch.setattr(
        SemanticPlanner,
        "extract_semantic_intent",
        classmethod(lambda cls, *args, **kwargs: {"tool": "eda_data", "arguments": {"columns": ["amount"]}}),
    )

    query_res = QueryOrchestrator.process_query(
        query_raw="Summarize invoice amounts",
        df=df.copy(deep=True),
        context={"dataset_id": entry.dataset_id},
    )

    assert str(query_res.status).upper() == "SUCCEEDED"
    assert query_res.result is not None


def test_core_journey_honest_failure_reporting():
    """Core Journey: with no data, the system must never fabricate an analysis result.

    Either it fails/clarifies, or it answers purely conversationally (text only,
    no plot, no records, no analysis artifacts). A fabricated chart or data
    payload is the failure mode this test exists to catch.
    """
    query_res = QueryOrchestrator.process_query(
        query_raw="Plot histogram of sales",
        df=None,
        context={"dataset_id": "non_existent_id"},
    )

    status = str(query_res.status).upper()
    if status == "SUCCEEDED":
        result = query_res.result or {}
        assert result.get("type") in (None, "text"), f"Fabricated non-text result: {result.get('type')}"
        assert not result.get("plot_image"), "No chart may be produced without data"
        assert (result.get("data") or {}).get("records") == [], "No fabricated data records allowed"
        assert str(result.get("response") or result.get("answer") or "").strip(), (
            "A SUCCEEDED response must contain a real answer, not an empty payload"
        )
    else:
        assert query_res.error is not None, "A non-SUCCEEDED response must carry an explicit error"
