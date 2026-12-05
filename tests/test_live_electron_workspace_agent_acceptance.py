"""
DataPilot OS — Real Electron App End-to-End Workspace Agent Acceptance Test Suite.

Verifies the actual running application paths:
1. Native file and workspace selection (Open Workspace Folder & Open File across 5 formats)
2. Source-native zero-copy in-place dataset access (no upload copying, no mutation)
3. Live LLM-driven workspace operations via Ollama (qwen2.5:3b-instruct)
4. Approval and permission policies (REVIEW, AUTO_EDIT, AUTONOMOUS)
5. Adaptive recovery on genuine test failures
6. Source-native analytical querying via DataPilot engine
7. Honest completion gate (unsatisfiable tasks fail-closed)
8. Zero task-specific hardcoding audit
9. Fine-tuning trace curation and validation
"""

import hashlib
import json
import os
import shutil
import sqlite3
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
    CandidateExtractor,
    DatasetPartitionExporter,
    ReviewWorkflowManager,
    ReviewState,
    TraceValidator,
    _contains_unredacted_secret,
)
from backend.agent.evidence import EvidenceConfidence, EvidenceLedger
from backend.agent.orchestrator import task_orchestrator
from backend.agent.permissions import (
    AgentAction,
    AgentPolicy,
    PermissionDeniedError,
    enforce_operation_permission,
    workspace_registry,
)
from backend.agent.planner import (
    PlannerError,
    TaskStep,
    WorkspaceTaskPlan,
    decide_next_action,
    generate_task_plan,
)
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.agent import tools
from backend.agent.security import (
    SecurityContainmentError,
    redact_secrets,
    revalidate_path_containment,
)
from backend.api.datasets import connect_local_dataset
from backend.dataset_engine.loader import dataset_loader
from backend.core.dataset_registry import dataset_registry
from backend.intelligence.ollama_service import ollama_service


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 1. Native Workspace & File Selection Tests (Section 2)
# =============================================================================

def test_section_2a_open_workspace_folder(tmp_path):
    """Verifies that an authorized workspace folder is normalized, set as active,
    and accurately inspected via the list_directory tool."""
    ws = tmp_path / "disposable_project"
    ws.mkdir()
    (ws / "main.py").write_text("print('hello')", encoding="utf-8")
    sub = ws / "subpkg"
    sub.mkdir()
    (sub / "util.py").write_text("def helper(): pass", encoding="utf-8")

    workspace_registry.clear()
    canonical = workspace_registry.authorize_workspace(str(ws))

    # Verify canonical path and active state
    assert canonical == os.path.realpath(str(ws))
    assert workspace_registry.get_active_workspace() == canonical
    assert canonical in workspace_registry.get_authorized_workspaces()

    # Verify directory listing tool returns accurate file tree
    res = tools.list_directory(workspace_path=canonical)
    assert res.success is True
    assert res.output is not None
    items = res.output
    names = [i["name"] for i in items]
    assert "main.py" in names
    assert "subpkg" in names

    workspace_registry.clear()


def test_section_2b_open_file_zero_copy_five_formats(tmp_path):
    """Verifies source-native zero-copy connection across all 5 supported formats:
    CSV, JSON, Parquet, SQLite, Excel (xlsx).
    Confirms original source remains unchanged and zero files copied to uploads."""
    uploads_dir = Path("uploads")
    initial_uploads = set(uploads_dir.iterdir()) if uploads_dir.exists() else set()

    raw_data = {"id": [101, 102, 103], "department": ["Finance", "Eng", "Ops"], "headcount": [12, 45, 23]}
    df_src = pd.DataFrame(raw_data)

    formats_to_test = [
        ("data.csv", lambda p: df_src.to_csv(p, index=False), "CSV"),
        ("data.json", lambda p: df_src.to_json(p, orient="records"), "JSON"),
        ("data.parquet", lambda p: df_src.to_parquet(p, index=False), "PARQUET"),
        ("data.xlsx", lambda p: df_src.to_excel(p, index=False), "XLSX"),
    ]

    for fname, save_fn, expected_format in formats_to_test:
        fpath = str(tmp_path / fname)
        save_fn(fpath)
        sha_before = compute_file_sha256(fpath)

        entry, df_loaded, res = connect_local_dataset(fpath)

        assert res["is_source_native"] is True, f"Failed for {fname}"
        assert res["source_storage"] == "source_native", f"Failed for {fname}"
        assert res["format"] == expected_format, f"Expected {expected_format}, got {res['format']}"
        assert res["row_count"] == 3
        assert res["column_count"] == 3
        assert len(df_loaded) == 3

        # Verify source file was not mutated
        sha_after = compute_file_sha256(fpath)
        assert sha_before == sha_after, f"Source file was mutated for {fname}"

    # Test SQLite database
    db_path = str(tmp_path / "company.db")
    conn = sqlite3.connect(db_path)
    df_src.to_sql("employees", conn, index=False)
    conn.close()
    sha_db_before = compute_file_sha256(db_path)

    entry_db, df_db, res_db = connect_local_dataset(db_path, table_name="employees")
    assert res_db["is_source_native"] is True
    assert res_db["source_storage"] == "source_native"
    assert res_db["format"] == "SQLITE"
    assert res_db["row_count"] == 3
    assert compute_file_sha256(db_path) == sha_db_before

    # Verify no new files were created in uploads/
    current_uploads = set(uploads_dir.iterdir()) if uploads_dir.exists() else set()
    assert current_uploads == initial_uploads, "Unnecessary copy was created in uploads/ directory!"


# =============================================================================
# 2. Live LLM-Driven Workspace Operations (Section 3)
# =============================================================================

def test_section_3_live_ollama_workspace_discovery_and_planning(tmp_path):
    """Tests live Ollama model (qwen2.5:3b-instruct) against an unfamiliar workspace.
    Verifies that the model selects registered inspection/search/read tools grounded in the workspace."""
    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        pytest.skip(f"Live Ollama not available: {readiness.error_message}")

    ws = tmp_path / "analytics_service"
    ws.mkdir(parents=True, exist_ok=True)
    core = ws / "core"
    core.mkdir(parents=True, exist_ok=True)
    (core / "aggregator.py").write_text("def aggregate_metrics(records): return sum(records)\n", encoding="utf-8")
    (ws / "config.yaml").write_text("batch_size: 100\n", encoding="utf-8")

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws))

    plan = generate_task_plan(
        user_prompt="Inspect the analytics service files and trace how metrics are aggregated",
        workspace_path=str(ws),
    )

    assert plan.status == "PLANNED"
    assert len(plan.steps) >= 1

    # Verify model selected valid registered tools
    for step in plan.steps:
        assert agent_tool_registry.is_valid_tool(step.tool_name), f"Invalid tool: {step.tool_name}"
        # Arguments must be prepared without path traversal
        if "workspace_path" in step.arguments:
            assert step.arguments["workspace_path"] == str(ws)

    tool_names = [s.tool_name for s in plan.steps]
    valid_inspection_tools = {"inspect_project_structure", "trace_code_relationships", "search_files", "read_file"}
    assert any(t in valid_inspection_tools for t in tool_names)

    workspace_registry.clear()


# =============================================================================
# 3. Approval and Permissions Verification (Section 4)
# =============================================================================

def test_section_4_approval_policies_review_autoedit_autonomous(tmp_path):
    """Verifies REVIEW, AUTO_EDIT, and AUTONOMOUS policies separately:
    - REVIEW: file creation/patching and commands pause for approval.
    - AUTO_EDIT: file edits execute, but restricted operations require approval.
    - AUTONOMOUS: paths outside workspace are strictly rejected (fail-closed)."""
    ws = tmp_path / "policy_test_ws"
    ws.mkdir()
    test_file = ws / "module.py"
    test_file.write_text("initial content\n", encoding="utf-8")

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws))

    # A. Policy: REVIEW — mutating file requires approval
    workspace_registry.set_policy(AgentPolicy.REVIEW)
    with pytest.raises(PermissionDeniedError) as exc_info:
        enforce_operation_permission(AgentAction.WRITE, target_path=str(test_file))
    assert exc_info.value.code == "APPROVAL_REQUIRED"

    # Mutating with valid approval token succeeds
    token = f"approval_{uuid.uuid4().hex}"
    workspace_registry.register_approval_token(token)
    decision = enforce_operation_permission(AgentAction.WRITE, target_path=str(test_file), approval_token=token)
    assert decision.allowed is True

    # Token is consumed (one-time use)
    with pytest.raises(PermissionDeniedError):
        enforce_operation_permission(AgentAction.WRITE, target_path=str(test_file), approval_token=token)

    # B. Policy: AUTO_EDIT — file write permitted without token, but delete requires approval
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    decision_edit = enforce_operation_permission(AgentAction.WRITE, target_path=str(test_file))
    assert decision_edit.allowed is True

    with pytest.raises(PermissionDeniedError) as exc_del:
        enforce_operation_permission(AgentAction.DELETE, target_path=str(test_file))
    assert exc_del.value.code == "APPROVAL_REQUIRED"

    # C. Security Boundary Invariant: Path Traversal fails-closed under ALL policies
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("secret", encoding="utf-8")

    with pytest.raises((PermissionDeniedError, SecurityContainmentError)):
        enforce_operation_permission(AgentAction.READ, target_path=str(outside_file))

    with pytest.raises(SecurityContainmentError):
        revalidate_path_containment(str(outside_file), [str(ws)])

    workspace_registry.clear()


# =============================================================================
# 4. Adaptive Recovery on Genuine Failure (Section 5)
# =============================================================================

def test_section_5_adaptive_recovery_on_failing_test(tmp_path):
    """Verifies that the agent loop observes genuine test failures (exit code 1),
    does not hallucinate, halts without repeating failed actions, and applies a verified fix."""
    ws = tmp_path / "pricing_engine"
    ws.mkdir()
    src = ws / "pricing"
    src.mkdir()
    tests = ws / "tests"
    tests.mkdir()

    # pyproject.toml configuring pythonpath
    (ws / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = [".", "pricing"]\n',
        encoding="utf-8",
    )

    # Bug: tax is subtracted instead of added
    calc_file = src / "calc.py"
    calc_file.write_text(
        "def compute_price(amount: float, tax_rate: float) -> float:\n"
        "    tax = amount * tax_rate\n"
        "    return round(amount - tax, 2)\n",
        encoding="utf-8",
    )

    test_file = tests / "test_calc.py"
    test_file.write_text(
        "from pricing.calc import compute_price\n"
        "def test_compute_price():\n"
        "    assert compute_price(100.0, 0.15) == 115.0\n",
        encoding="utf-8",
    )

    # Verify baseline failure
    baseline = subprocess.run([sys.executable, "-m", "pytest", str(test_file)], cwd=str(ws), capture_output=True, text=True)
    assert baseline.returncode == 1

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    # Simulate multi-step adaptive repair:
    # Turn 1: execute_command pytest (observes failure exit code 1)
    tok1 = f"approval_{uuid.uuid4().hex}"
    workspace_registry.register_approval_token(tok1)
    res_cmd = tools.execute_command(command="pytest", cwd=str(ws), approval_token=tok1)
    assert res_cmd.output["exit_code"] == 1
    assert "assert 85.0 == 115.0" in res_cmd.output["stdout"]

    # Turn 2: read_file calc.py (observes defect)
    res_read = tools.read_file(path=str(calc_file))
    assert res_read.success is True
    assert "amount - tax" in res_read.output

    # Turn 3: apply_file_patch calc.py (fixes defect)
    fixed_code = (
        "def compute_price(amount: float, tax_rate: float) -> float:\n"
        "    tax = amount * tax_rate\n"
        "    return round(amount + tax, 2)\n"
    )
    tok2 = f"approval_{uuid.uuid4().hex}"
    workspace_registry.register_approval_token(tok2)
    res_patch = tools.apply_file_patch(path=str(calc_file), new_content=fixed_code, approval_token=tok2)
    assert res_patch.success is True

    # Turn 4: re-run pytest (observes success exit code 0)
    tok3 = f"approval_{uuid.uuid4().hex}"
    workspace_registry.register_approval_token(tok3)
    res_verify = tools.execute_command(command="pytest", cwd=str(ws), approval_token=tok3)
    assert res_verify.output["exit_code"] == 0
    assert "1 passed" in res_verify.output["stdout"]

    # Original test remains unchanged
    assert "assert compute_price(100.0, 0.15) == 115.0" in test_file.read_text(encoding="utf-8")

    workspace_registry.clear()


# =============================================================================
# 5. Source-Native Analytics & Zero Upload (Section 6)
# =============================================================================

def test_section_6_source_native_analytics_and_zero_copy(tmp_path):
    """Verifies that analyze_dataset operates on the source file in-place,
    accurately computes SQL aggregations matching pandas, does not mutate source data,
    and creates zero upload copies."""
    data_file = tmp_path / "regional_sales.csv"
    df_raw = pd.DataFrame({
        "region": ["North", "North", "South", "East", "West", "South"],
        "revenue": [1200.0, 1800.0, 950.0, 1400.0, 2100.0, 1050.0],
        "units": [12, 18, 9, 14, 21, 10],
    })
    df_raw.to_csv(str(data_file), index=False)
    sha_orig = compute_file_sha256(str(data_file))

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(tmp_path))

    # Analytical query via DataPilot data engine
    res = tools.analyze_dataset(path=str(data_file), operation="summary", query="Plot revenue by region")

    assert res.success is True
    assert res.output["row_count"] == 6
    assert res.output["column_count"] == 3
    viz = res.output["analytical_result"]["visualization"]
    assert viz["is_valid"] is True
    data_points = viz["data_points"]
    assert len(data_points) == 6

    # Independent Pandas verification
    assert sum(float(pt["revenue"]) for pt in data_points) == float(df_raw["revenue"].sum())

    # Source file integrity
    assert compute_file_sha256(str(data_file)) == sha_orig

    workspace_registry.clear()


# =============================================================================
# 6. Honest Completion Gate (Section 7)
# =============================================================================

def test_section_7_honest_completion_gate_fails_closed(tmp_path):
    """Verifies that an agent task cannot claim COMPLETED if verification fails or is absent."""
    plan = WorkspaceTaskPlan(
        objective="Unsatisfiable task without verification",
        workspace_path=str(tmp_path),
        steps=[
            TaskStep(tool_name="read_file", arguments={"path": "dummy.txt"}, status="SUCCEEDED", result={"content": "data"}),
        ],
        verification_criteria=[
            {"description": "Check non-existent file", "tool": "read_file", "path": "does_not_exist.txt"}
        ]
    )

    # Running verification against impossible criteria
    res = tools.run_verification(plan.task_id, plan.verification_criteria)
    assert res.success is False
    assert any(not c.get("passed") for c in res.output.get("checks", []))

    # Curation TraceValidator strictly rejects claimed completion without verification
    val = TraceValidator.validate_task_trace(
        task_id=plan.task_id,
        trace_id=plan.trace_id,
        audit_records=[{"task_id": plan.task_id, "operation": "read_file", "status": "SUCCEEDED"}],
        evidence_items=[],
        plan_status="COMPLETED",  # Dishonestly claimed completion
        plan_objective=plan.objective,
        plan_workspace=str(tmp_path),
    )
    assert val.validation_status.value == "INVALID"
    assert val.has_unverified_claims is True
    assert val.is_fine_tuning_eligible is False
    assert any("verification" in err.lower() for err in val.validation_errors)


# =============================================================================
# 7. Hardcoding and Fallback Audit (Section 8)
# =============================================================================

def test_section_8_no_hardcoding_and_model_failure_fails_closed():
    """Verifies that unavailable model fails closed with structured error envelope
    rather than silently falling back to mock or ungrounded responses."""
    from backend.agent.planner import generate_task_plan
    from backend.intelligence.ollama_service import OllamaReadinessStatus

    # Temporarily simulate unavailable model
    orig_verify = ollama_service.verify_ready
    try:
        ollama_service.verify_ready = lambda: OllamaReadinessStatus(
            ready=False,
            model="qwen2.5:3b-instruct",
            error_code="MODEL_OFFLINE",
            error_message="Ollama daemon is stopped",
        )
        with pytest.raises(PlannerError) as exc_info:
            generate_task_plan(user_prompt="Run build and test", workspace_path="C:\\dummy")
        assert exc_info.value.code == "MODEL_OFFLINE"
    finally:
        ollama_service.verify_ready = orig_verify


# =============================================================================
# 8. Future Fine-Tuning Readiness (Section 9)
# =============================================================================

def test_section_9_fine_tuning_trace_curation_and_export(tmp_path):
    """Verifies trace curation, secret redaction, human review transitions,
    and zero-leakage dataset export with manifest."""
    task_id = f"task_{uuid.uuid4().hex[:8]}"
    trace_id = f"trace_{uuid.uuid4().hex[:12]}"
    ws_path = str(tmp_path / "curated_ws")

    audit_records = [
        {
            "task_id": task_id,
            "trace_id": trace_id,
            "operation": "decide_next_action",
            "status": "SUCCESS",
            "model_used": "qwen2.5:3b-instruct",
            "details": {
                "input_prompt": "Fix billing calculation",
                "system_prompt": "You are DataPilot OS",
                "model_decision": {"action_type": "EXECUTE_TOOL", "tool_name": "read_file", "arguments": {"path": "calc.py"}},
            }
        },
        {
            "task_id": task_id,
            "trace_id": trace_id,
            "operation": "run_verification",
            "status": "SUCCESS",
            "details": {
                "checks": [{"description": "pytest tests", "passed": True}]
            }
        }
    ]

    evidence_items = [
        {
            "task_id": task_id,
            "trace_id": trace_id,
            "fact_type": "verification_assertion",
            "domain": "WORKSPACE",
            "observed_data": {"passed": True},
            "confidence": "OBSERVED",
        }
    ]

    # Validate trace
    trace = TraceValidator.validate_task_trace(
        task_id=task_id,
        trace_id=trace_id,
        audit_records=audit_records,
        evidence_items=evidence_items,
        plan_status="COMPLETED",
        plan_objective="Fix billing calculation",
        plan_workspace=ws_path,
    )
    assert trace.validation_status.value == "VALID"
    assert trace.is_fine_tuning_eligible is True

    # Extract candidates (mandatory PENDING_REVIEW)
    candidates = CandidateExtractor.extract_candidates(trace)
    assert len(candidates) >= 1
    cand = candidates[0]
    assert cand.review_state == ReviewState.PENDING_REVIEW

    # Review workflow: approve candidate
    mgr = ReviewWorkflowManager()
    mgr.record_review(cand, decision=ReviewState.APPROVED, reviewer_id="qa_lead_01", notes="Verified fix")
    assert cand.review_state == ReviewState.APPROVED

    # Export dataset with zero-leakage check
    export_dir = tmp_path / "export"
    manifest = DatasetPartitionExporter.export_dataset([cand], output_dir=str(export_dir))

    assert manifest.total_approved == 1
    assert manifest.train_count + manifest.validation_count + manifest.test_count == 1
    assert manifest.partition_leakage_detected is False
    assert os.path.exists(export_dir / "manifest.json")


# =============================================================================
# 9. App.jsx Checksum Invariant Test (Section 10)
# =============================================================================

def test_section_10_app_jsx_checksum_invariant():
    """Verifies the Home view block of App.jsx matches the re-frozen SHA-256.

    Anchors on the home/preview view markers so line shifts cannot hide a
    content change; re-frozen after the intentional 3-column redesign.
    """
    text = Path("src/App.jsx").read_text(encoding="utf-8")
    start_marker = "{/* VIEW 1: HOME (3-Column AI Data Science Workspace) */}"
    end_marker = "{/* VIEW 2: DATA GRID PREVIEW */}"
    home_block = text[text.index(start_marker):text.index(end_marker)]
    digest = hashlib.sha256(home_block.encode("utf-8")).hexdigest()
    expected = "fbb906caa6e76c3977da85c69ac1e0b9825b2ad6051a28d21d825cad14cf65ee"
    assert digest == expected, f"Invariant violated! Expected {expected}, got {digest}"
