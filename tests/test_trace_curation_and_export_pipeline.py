"""Tests for DataPilot OS Trace Curation, Integrity Validation, Review Workflow,
Zero-Leakage Partitioning, and Dataset Export Pipeline.
"""

import json
import pytest
from pathlib import Path
from backend.agent.curation import (
    TraceValidator,
    CandidateExtractor,
    ReviewWorkflowManager,
    DatasetPartitionExporter,
    ValidationStatus,
    ReviewState,
    CandidateExample,
)


def test_trace_validation_detects_malformed_and_missing_metadata():
    """Verify that traces with missing task_id, trace_id, or audit records are flagged as invalid/incomplete."""
    # 1. Empty audit records
    rec_incomplete = TraceValidator.validate_task_trace(
        task_id="task_1",
        trace_id="trace_1",
        audit_records=[],
    )
    assert rec_incomplete.validation_status == ValidationStatus.INCOMPLETE
    assert not rec_incomplete.is_fine_tuning_eligible

    # 2. Missing task_id
    rec_missing_task = TraceValidator.validate_task_trace(
        task_id="",
        trace_id="trace_1",
        audit_records=[{"operation": "test"}],
    )
    assert rec_missing_task.validation_status == ValidationStatus.INVALID
    assert any("Missing required task_id" in e for e in rec_missing_task.validation_errors)


def test_trace_validation_detects_mismatched_and_uncorrelated_ids():
    """Verify that mismatched task_id or trace_id within audit records is caught."""
    audit_records = [
        {"task_id": "task_expected", "trace_id": "trace_expected", "operation": "step_1"},
        {"task_id": "task_WRONG", "trace_id": "trace_expected", "operation": "step_2"},
    ]
    val_rec = TraceValidator.validate_task_trace(
        task_id="task_expected",
        trace_id="trace_expected",
        audit_records=audit_records,
    )
    assert val_rec.validation_status == ValidationStatus.INVALID
    assert any("Mismatched task_id" in e for e in val_rec.validation_errors)
    assert not val_rec.is_fine_tuning_eligible


def test_trace_validation_rejects_claimed_completion_without_verification():
    """Verify that a task claiming COMPLETED without verified assertions is flagged as unverified and ineligible."""
    audit_records = [
        {
            "task_id": "task_claim",
            "trace_id": "trace_claim",
            "operation": "decide_next_action",
            "status": "COMPLETED",
            "model_used": "qwen2.5:3b-instruct",
            "prompt_version": "1.0",
            "schema_version": "1.0",
            "details": {"action_type": "TASK_COMPLETE", "final_summary": "Done"},
        }
    ]
    # Claimed completed with NO verification records
    val_rec = TraceValidator.validate_task_trace(
        task_id="task_claim",
        trace_id="trace_claim",
        audit_records=audit_records,
        plan_status="COMPLETED",
    )
    assert val_rec.has_unverified_claims is True
    assert val_rec.validation_status == ValidationStatus.INVALID
    assert not val_rec.is_fine_tuning_eligible
    assert any("zero verification checks" in e for e in val_rec.validation_errors)


def test_trace_validation_rejects_claimed_completion_with_failed_verification():
    """Verify that a task claiming COMPLETED but having failed verification checks is flagged."""
    audit_records = [
        {
            "task_id": "task_fail_verify",
            "trace_id": "trace_fail_verify",
            "operation": "run_verification",
            "status": "FAILED",
            "verification_status": "FAILED",
            "details": {
                "checks": [{"description": "pytest passes", "passed": False, "error": "AssertionError"}]
            },
        }
    ]
    val_rec = TraceValidator.validate_task_trace(
        task_id="task_fail_verify",
        trace_id="trace_fail_verify",
        audit_records=audit_records,
        plan_status="COMPLETED",
    )
    assert val_rec.has_unverified_claims is True
    assert val_rec.validation_status == ValidationStatus.INVALID
    assert not val_rec.is_fine_tuning_eligible
    assert any("failed verification assertion" in e for e in val_rec.validation_errors)


def test_trace_validation_preserves_failed_status_truthfully():
    """Verify that a task that failed execution preserves FAILED status and is not rewritten as success."""
    audit_records = [
        {
            "task_id": "task_failed",
            "trace_id": "trace_failed",
            "operation": "execute_tool_execute_command",
            "status": "FAILED",
            "exit_code": 1,
            "error_code": "COMMAND_FAILED",
            "details": {"error": "ModuleNotFoundError"},
        }
    ]
    val_rec = TraceValidator.validate_task_trace(
        task_id="task_failed",
        trace_id="trace_failed",
        audit_records=audit_records,
        plan_status="FAILED",
    )
    assert val_rec.status == "FAILED"
    assert not val_rec.is_fine_tuning_eligible


def test_trace_validation_detects_unredacted_secrets():
    """Verify that unredacted raw secrets in traces cause validation failure."""
    raw_api_key = "sk-live-1234567890abcdef1234567890"
    audit_records = [
        {
            "task_id": "task_secret",
            "trace_id": "trace_secret",
            "operation": "execute_tool_read_file",
            "status": "SUCCESS",
            "details": {"output": f"API_KEY={raw_api_key}"},
        }
    ]
    val_rec = TraceValidator.validate_task_trace(
        task_id="task_secret",
        trace_id="trace_secret",
        audit_records=audit_records,
    )
    assert val_rec.secret_detected is True
    assert val_rec.validation_status == ValidationStatus.INVALID
    assert not val_rec.is_fine_tuning_eligible


def test_candidate_extraction_and_mandatory_pending_review():
    """Verify that candidate examples are extracted only from valid verified traces and start as PENDING_REVIEW."""
    audit_records = [
        {
            "task_id": "task_valid_1",
            "trace_id": "trace_valid_1",
            "step_id": "step_1",
            "operation": "decide_next_action",
            "status": "SUCCESS",
            "model_used": "qwen2.5:3b-instruct",
            "prompt_version": "1.0",
            "schema_version": "1.0",
            "details": {
                "input_prompt": "Inspect codebase",
                "system_prompt": "You are DataPilot OS agent",
                "thought": "List directory to discover files",
                "action_type": "EXECUTE_TOOL",
                "tool_name": "list_directory",
                "arguments": {"path": "."},
                "explanation": "Explore workspace",
            },
        },
        {
            "task_id": "task_valid_1",
            "trace_id": "trace_valid_1",
            "operation": "run_verification",
            "status": "SUCCESS",
            "verification_status": "PASSED",
            "details": {
                "checks": [{"description": "Files exist", "passed": True}]
            },
        },
    ]

    val_rec = TraceValidator.validate_task_trace(
        task_id="task_valid_1",
        trace_id="trace_valid_1",
        audit_records=audit_records,
        plan_status="COMPLETED",
        plan_objective="Inspect codebase and verify",
        plan_workspace="C:/projects/hub",
    )
    assert val_rec.is_fine_tuning_eligible is True

    candidates = CandidateExtractor.extract_candidates(val_rec)
    assert len(candidates) == 1
    cand = candidates[0]
    assert cand.task_id == "task_valid_1"
    assert cand.review_state == ReviewState.PENDING_REVIEW  # Must NEVER be automatically approved
    assert cand.target_decision["tool_name"] == "list_directory"
    assert cand.reviewer_id is None


def test_review_workflow_enforces_human_decision_rules():
    """Verify review transitions: PENDING_REVIEW -> APPROVED / REJECTED, reviewer validation, and override guards."""
    cand = CandidateExample(
        task_id="task_rev_1",
        trace_id="trace_rev_1",
        turn_index=1,
        source_workspace="C:/ws",
        input_context={"prompt": "do something"},
        target_decision={"action_type": "TASK_COMPLETE"},
    )
    assert cand.review_state == ReviewState.PENDING_REVIEW

    # Reviewer ID required
    with pytest.raises(ValueError, match="Reviewer ID is required"):
        ReviewWorkflowManager.record_review(cand, ReviewState.APPROVED, reviewer_id="")

    # Valid approval
    ReviewWorkflowManager.record_review(cand, ReviewState.APPROVED, reviewer_id="alice_eng", notes="Verified good step")
    assert cand.review_state == ReviewState.APPROVED
    assert cand.reviewer_id == "alice_eng"
    assert cand.reviewed_at is not None

    # Cannot re-review without override flag
    with pytest.raises(ValueError, match="already been reviewed"):
        ReviewWorkflowManager.record_review(cand, ReviewState.REJECTED, reviewer_id="bob_lead")

    # Override allowed when explicit
    ReviewWorkflowManager.record_review(cand, ReviewState.REJECTED, reviewer_id="bob_lead", notes="Found subtle issue", allow_override=True)
    assert cand.review_state == ReviewState.REJECTED
    assert cand.reviewer_id == "bob_lead"


def test_dataset_export_excludes_unapproved_and_enforces_zero_leakage(tmp_path):
    """Verify that export only includes APPROVED examples, isolates quarantined evaluation tasks,
    and enforces strict zero-leakage partitions with a reproducible manifest."""
    # Candidate A: Approved in Workspace 1
    cand_a = CandidateExample(
        task_id="task_prod_01",
        trace_id="trace_01",
        turn_index=1,
        source_workspace="C:/workspace/billing_service",
        input_context={"input_prompt": "Fix billing bug"},
        target_decision={"tool_name": "apply_file_patch"},
        review_state=ReviewState.APPROVED,
        reviewer_id="lead_reviewer",
        reviewed_at="2026-10-24T20:00:00Z",
    )
    # Candidate B: Approved in Workspace 2
    cand_b = CandidateExample(
        task_id="task_prod_02",
        trace_id="trace_02",
        turn_index=1,
        source_workspace="C:/workspace/inventory_service",
        input_context={"input_prompt": "Update inventory check"},
        target_decision={"tool_name": "read_file"},
        review_state=ReviewState.APPROVED,
        reviewer_id="lead_reviewer",
        reviewed_at="2026-10-24T20:05:00Z",
    )
    # Candidate C: Pending review (must be excluded from export)
    cand_c = CandidateExample(
        task_id="task_prod_03",
        trace_id="trace_03",
        turn_index=1,
        source_workspace="C:/workspace/auth_service",
        input_context={"input_prompt": "Refactor auth"},
        target_decision={"tool_name": "read_file"},
        review_state=ReviewState.PENDING_REVIEW,
    )
    # Candidate D: Rejected (must be excluded from export)
    cand_d = CandidateExample(
        task_id="task_prod_04",
        trace_id="trace_04",
        turn_index=1,
        source_workspace="C:/workspace/legacy_service",
        input_context={"input_prompt": "Bad proposal"},
        target_decision={"tool_name": "delete_file"},
        review_state=ReviewState.REJECTED,
        reviewer_id="lead_reviewer",
    )
    # Candidate E: Approved benchmark/evaluation task (must be quarantined to test split)
    cand_e = CandidateExample(
        task_id="task_eval_order_hub",
        trace_id="trace_eval_01",
        turn_index=1,
        source_workspace="C:/workspace/order_fulfillment_hub",
        input_context={"input_prompt": "Benchmark scenario"},
        target_decision={"tool_name": "list_directory"},
        review_state=ReviewState.APPROVED,
        reviewer_id="lead_reviewer",
    )

    all_candidates = [cand_a, cand_b, cand_c, cand_d, cand_e]
    export_dir = tmp_path / "dataset_export"

    manifest = DatasetPartitionExporter.export_dataset(
        candidates=all_candidates,
        output_dir=str(export_dir),
        quarantined_task_ids={"task_eval_order_hub"},
        quarantined_workspaces={"order_fulfillment_hub"},
    )

    # Inspect manifest counts
    assert manifest.total_candidates_inspected == 5
    assert manifest.total_approved == 3
    assert manifest.total_pending_excluded == 1
    assert manifest.total_rejected_excluded == 1
    assert manifest.partition_leakage_detected is False

    # Check partition files
    train_file = export_dir / "train.jsonl"
    val_file = export_dir / "validation.jsonl"
    test_file = export_dir / "test.jsonl"
    manifest_file = export_dir / "manifest.json"

    assert train_file.exists()
    assert val_file.exists()
    assert test_file.exists()
    assert manifest_file.exists()

    # The evaluation task MUST be strictly in test split and NEVER in train
    assert "task_eval_order_hub" in manifest.test_task_ids
    assert "task_eval_order_hub" not in manifest.train_task_ids
    assert "task_eval_order_hub" not in manifest.validation_task_ids

    # Zero task overlap across splits
    assert len(set(manifest.train_task_ids) & set(manifest.validation_task_ids)) == 0
    assert len(set(manifest.train_task_ids) & set(manifest.test_task_ids)) == 0
    assert len(set(manifest.validation_task_ids) & set(manifest.test_task_ids)) == 0

    # Verify sha256 hashes are present and valid in manifest
    assert "train.jsonl" in manifest.files
    assert len(manifest.files["train.jsonl"]["sha256"]) == 64
    assert len(manifest.files["test.jsonl"]["sha256"]) == 64
