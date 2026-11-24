"""
End-to-End Adversarial Test Suite for Autonomous Investigation Lifecycle.
Verifies Phase 21 against reference documents:
  - Video Early-Exit Investigation specifications
  - Autonomous Data Science Workflow specifications

Strict Testing Standards:
  1. Decoupled Black-Box Testing: No mocking of mathematical engines or ML classifiers.
  2. Zero-Hardcoding Assertion: Must operate dynamically on unseen datasets with arbitrary schemas.
  3. Multi-Mode Lifecycle: Verifies both Plan mode decomposition and Act mode execution.
  4. Cryptographic Seal: Validates tamper-evidence with HMAC-SHA256 signature verification.
"""

import json
import os
import re
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# Ensure deterministic signing key for verifiable execution across tests
os.environ.setdefault("DATAPILOT_SIGNING_KEY", "datapilot-phase21-autonomous-investigation-key")

from server import app
from backend.core.dataset_registry import dataset_registry
from backend.api.chat import _get_investigation_store
from backend.ds_engine.execution_receipt import ExecutionReceipt, verify_receipt


# Module-level cache to sequence plan-mode and act-mode cleanly without duplicate ML runs
_BANK_PLAN_CACHE = {}


@pytest.fixture(scope="module")
def api_client():
    """Initializes FastAPI test client and ensures datasets are loaded."""
    client = TestClient(app)
    # Register bank marketing dataset
    bank_path = "sample_datasets/bank_marketing.csv"
    if os.path.exists(bank_path):
        bank_df = pd.read_csv(bank_path)
        dataset_registry.register("bank_marketing", bank_df)
    return client


def test_investigation_plan_mode_decomposition(api_client):
    """
    Test Case 1: Plan Mode Decomposition.
    Verifies that an investigation query produces a structured multi-stage DAG
    containing >= 5 analytical stages, assigns durable approvals, and persists to InvestigationStore.
    """
    query = "Investigate why customers do not subscribe to term deposit and find root causes"
    response = api_client.post("/api/chat", json={
        "query": query,
        "dataset_id": "bank_marketing",
        "execution_mode": "plan"
    })

    assert response.status_code == 200, f"Expected 200 OK, got {response.status_code}: {response.text}"
    data = response.json()

    # Verify decision/status
    assert data.get("decision") in ("plan", "execute"), f"Unexpected decision: {data.get('decision')}"
    plan = data.get("plan", {})
    assert plan, "Response did not contain an execution plan"

    plan_id = plan.get("plan_id")
    plan_version = plan.get("plan_version")
    assert plan_id, "Plan is missing plan_id"
    assert plan_version is not None, "Plan is missing plan_version"

    # Verify execution_plan contains >= 5 sequential analytical stages
    commands = plan.get("commands", [])
    assert len(commands) >= 5, f"Expected >= 5 analytical stages, found {len(commands)}"

    planned_tools = [cmd.get("tool") for cmd in commands]
    required_stages = ["eda_data", "group_data", "correlate_data", "statistical_test", "train_model"]
    for required_tool in required_stages:
        assert required_tool in planned_tools, f"Required stage '{required_tool}' missing from plan: {planned_tools}"

    # Verify durable execution approvals
    approvals = plan.get("execution_approvals", [])
    assert len(approvals) >= 5, f"Expected >= 5 durable execution approvals, found {len(approvals)}"

    # Verify storage in InvestigationStore
    store = _get_investigation_store()
    stored_plan = store.get_plan_version(plan_id, plan_version)
    assert stored_plan is not None, f"Plan {plan_id} v{plan_version} was not persisted in InvestigationStore"

    # Verify durable approval records in SQLite DB
    task_id = approvals[0].get("task_id") if approvals else (plan.get("task_envelope", {}).get("task_id") or plan.get("task_id"))
    assert task_id, "Missing task_id in approvals binding"
    with store._transaction() as conn:
        rows = conn.execute("SELECT approval_id, tool_id FROM approvals WHERE task_id = ?", (task_id,)).fetchall()
        assert len(rows) >= 5, f"Expected >= 5 approval records in InvestigationStore for task {task_id}, found {len(rows)}"

    # Cache plan for act-mode execution
    _BANK_PLAN_CACHE["plan_id"] = plan_id
    _BANK_PLAN_CACHE["plan_version"] = plan_version
    _BANK_PLAN_CACHE["task_id"] = task_id
    _BANK_PLAN_CACHE["query"] = query


def test_investigation_act_mode_execution(api_client):
    """
    Test Case 2: Act Mode Autonomous Execution.
    Executes the approved investigation plan, verifies all stages succeed,
    confirms intermediate evidence artifacts in InvestigationStore, and checks the 7 report sections.
    """
    # Ensure plan exists from Test Case 1
    if "plan_id" not in _BANK_PLAN_CACHE:
        test_investigation_plan_mode_decomposition(api_client)

    plan_id = _BANK_PLAN_CACHE["plan_id"]
    plan_version = _BANK_PLAN_CACHE["plan_version"]
    query = _BANK_PLAN_CACHE["query"]

    response = api_client.post("/api/chat", json={
        "query": query,
        "dataset_id": "bank_marketing",
        "execution_mode": "act",
        "plan_id": plan_id,
        "plan_version": plan_version,
        "approval": True
    })

    assert response.status_code == 200, f"Expected 200 OK, got {response.status_code}: {response.text}"
    data = response.json()

    assert data.get("status") == "SUCCEEDED", f"Investigation act failed with status: {data.get('status')}"
    result = data.get("result", {})

    # Assert all steps executed successfully
    stage_summaries = result.get("stage_summaries", [])
    assert len(stage_summaries) >= 5, f"Expected >= 5 stage summaries, got {len(stage_summaries)}"
    for stage in stage_summaries:
        assert stage.get("status") == "SUCCEEDED", f"Stage '{stage.get('tool')}' did not succeed: {stage}"

    # Assert intermediate evidence artifacts are recorded in InvestigationStore
    store = _get_investigation_store()
    task_id = result.get("task_id") or _BANK_PLAN_CACHE.get("task_id")
    if task_id:
        with store._transaction() as conn:
            artifact_rows = conn.execute("SELECT kind, fingerprint FROM artifacts WHERE task_id = ?", (task_id,)).fetchall()
            assert len(artifact_rows) >= 5, f"Expected >= 5 evidence artifacts for task {task_id}, found {len(artifact_rows)}"
            kinds = [r["kind"] for r in artifact_rows]
            assert any("eda_data" in k for k in kinds), f"Missing eda_data evidence artifact in {kinds}"
            assert any("train_model" in k for k in kinds), f"Missing train_model evidence artifact in {kinds}"
            assert any("executive_investigation_report" in k or "report" in k for k in kinds), f"Missing report evidence in {kinds}"

    # Assert that an executive report INVESTIGATION_REPORT_bank_marketing.md is produced
    report_path = result.get("report_path")
    assert report_path and (os.path.exists(report_path) or os.path.exists("INVESTIGATION_REPORT_bank_marketing.md")), \
        f"Report file was not found at {report_path} or root"

    active_report_path = report_path if os.path.exists(report_path) else "INVESTIGATION_REPORT_bank_marketing.md"
    with open(active_report_path, "r", encoding="utf-8") as f:
        report_text = f.read()

    # Assert all 7 standard sections are present
    required_sections = [
        "Executive Summary & Problem Framing",
        "Data Quality & Measurement Audit",
        "Funnel & Segment Drop-Off Diagnostics",
        "Hypothesis",
        "Root Cause",
        "Recommendations",
        "Cryptographic Execution Receipt"
    ]
    for section in required_sections:
        assert any(re.search(re.escape(section), line, re.IGNORECASE) for line in report_text.splitlines()), \
            f"Required report section '{section}' not found in investigation report"

    # Cache report text for receipt test
    _BANK_PLAN_CACHE["report_text"] = report_text
    _BANK_PLAN_CACHE["receipt_dict"] = result.get("receipt")


def test_investigation_zero_hardcoding_unseen_dataset(api_client):
    """
    Test Case 3: Zero-Hardcoding on Unseen Dataset.
    Constructs an adversarial dataset with novel columns (user_uuid, active_time_mins,
    churn_status, device_category, ping_ms) and verifies that the planner and execution
    engine dynamically infer schemas without referencing YouTube-specific columns.
    """
    np.random.seed(99)
    n = 120
    df_novel = pd.DataFrame({
        "user_uuid": [f"usr_{i:05d}" for i in range(n)],
        "active_time_mins": np.random.exponential(scale=25.0, size=n),
        "churn_status": np.random.choice(["retained", "churned"], size=n, p=[0.75, 0.25]),
        "device_category": np.random.choice(["phone", "laptop", "smart_tv", "console"], size=n),
        "ping_ms": np.random.normal(loc=45.0, scale=12.0, size=n).clip(5.0, 300.0)
    })
    dataset_registry.register("novel_telemetry_churn", df_novel)

    query = "Find root cause of customer churn and analyze drop offs"

    # 1. Plan Mode Check
    res_plan = api_client.post("/api/chat", json={
        "query": query,
        "dataset_id": "novel_telemetry_churn",
        "execution_mode": "plan"
    })
    assert res_plan.status_code == 200, f"Plan mode failed on novel dataset: {res_plan.text}"
    plan = res_plan.json().get("plan", {})
    assert plan, "Novel dataset plan missing"

    commands = plan.get("commands", [])
    assert len(commands) >= 5, f"Expected >= 5 commands for novel dataset, found {len(commands)}"

    # STRICT ASSERTION: Planner must NOT search for or reference YouTube domain columns
    banned_terms = ["watch_time", "video_id", "exit_timestamp", "drop_off_point", "viewer_id"]
    for cmd in commands:
        cmd_str = json.dumps(cmd).lower()
        for banned in banned_terms:
            assert banned not in cmd_str, f"Hardcoded domain leakage! Found banned column '{banned}' in command: {cmd}"

    # 2. Act Mode Check
    res_act = api_client.post("/api/chat", json={
        "query": query,
        "dataset_id": "novel_telemetry_churn",
        "execution_mode": "act",
        "plan_id": plan.get("plan_id"),
        "plan_version": plan.get("plan_version"),
        "approval": True
    })
    assert res_act.status_code == 200, f"Act mode failed on novel dataset: {res_act.text}"
    act_data = res_act.json()
    assert act_data.get("status") == "SUCCEEDED", f"Novel dataset execution failed: {act_data}"

    act_result = act_data.get("result", {})
    for summary in act_result.get("stage_summaries", []):
        assert summary.get("status") == "SUCCEEDED", f"Novel dataset stage failed: {summary}"

    novel_report = act_result.get("report_path")
    assert novel_report and os.path.exists(novel_report), f"Novel report not generated at {novel_report}"


def test_investigation_receipt_cryptographic_verification():
    """
    Test Case 4: Cryptographic Receipt Integrity & Tamper Detection.
    Verifies that the HMAC-SHA256 sealed receipt embedded in the report validates cleanly,
    and adversarial mutation triggers immediate tamper detection.
    """
    report_text = _BANK_PLAN_CACHE.get("report_text")
    if not report_text:
        # Load from disk
        path = "INVESTIGATION_REPORT_bank_marketing.md"
        assert os.path.exists(path), "Bank marketing investigation report not found on disk"
        with open(path, "r", encoding="utf-8") as f:
            report_text = f.read()

    # Extract JSON receipt block
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", report_text, re.DOTALL)
    assert json_match, "No cryptographic JSON receipt block found in investigation report"

    receipt_dict = json.loads(json_match.group(1))
    receipt = ExecutionReceipt.model_validate(receipt_dict)

    # 1. Genuine Receipt Verification
    verification = verify_receipt(receipt)
    assert verification.valid is True, f"Receipt verification failed: {verification.reason}"
    assert verification.tampered is False, "Genuine receipt was flagged as tampered"
    assert verification.checks_passed.get("signature_match") is True, "Signature HMAC mismatch"
    assert verification.checks_passed.get("payload_hash_match") is True, "Payload hash mismatch"

    # 2. Adversarial Tamper Detection Check: Mutate input row count
    tampered_dict = json.loads(json_match.group(1))
    tampered_dict["inputs"][0]["row_count"] += 9999
    tampered_receipt = ExecutionReceipt.model_validate(tampered_dict)

    tampered_verification = verify_receipt(tampered_receipt)
    assert tampered_verification.valid is False, "Tampered receipt was accepted as valid!"
    assert tampered_verification.tampered is True, "Tamper detection failed on mutated row_count"
