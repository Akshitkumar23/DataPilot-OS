"""
Test Suite: Phase 22 Cross-Industry Evaluation Benchmark Suite.

Verifies:
1. Benchmark Datasets Integrity: Schema, row counts, and realistic distributions across 5 industries.
2. Zero-Hardcoding & Domain Independence: Dynamic target selection with zero hardcoded column leaks.
3. End-to-End Investigation Execution: Automated 5-industry benchmark runner execution.
4. Cryptographic Provenance: HMAC-SHA256 signed receipts verify cleanly and catch adversarial tampering.
5. Senior DS Deliverables: 7 canonical report sections and SQLite InvestigationStore evidence persistence.
"""

import json
import os
import re
from pathlib import Path
import pandas as pd
import pytest

# Ensure benchmark signing key
os.environ.setdefault("DATAPILOT_SIGNING_KEY", "datapilot-cross-industry-benchmark-key")

from backend.investigation.benchmarks import (
    BENCHMARK_SPECS,
    BenchmarkSpec,
    CrossIndustryBenchmarkRunner,
)
from backend.investigation.campaign_planner import InvestigationCampaignPlanner
from backend.persistence.investigation_store import InvestigationStore
from backend.ds_engine.execution_receipt import ExecutionReceipt, verify_receipt


def test_benchmark_datasets_exist_and_match_specs():
    """
    Test 1: Verify all 4 new datasets plus bank_marketing exist with exact column schemas and valid rows.
    """
    expected_schemas = {
        "ecommerce_churn": {
            "path": "sample_datasets/ecommerce_churn.csv",
            "columns": ["customer_id", "recency_days", "frequency_orders", "monetary_spend", "abandoned_cart_count", "has_churned"],
            "min_rows": 500,
            "max_rows": 1000,
            "target": "has_churned",
        },
        "telecom_subscription": {
            "path": "sample_datasets/telecom_subscription.csv",
            "columns": ["subscriber_uuid", "tenure_months", "monthly_bill_amt", "contract_type", "tech_support_calls", "churn_label"],
            "min_rows": 500,
            "max_rows": 1000,
            "target": "churn_label",
        },
        "clinical_trial_adverse": {
            "path": "sample_datasets/clinical_trial_adverse.csv",
            "columns": ["patient_id", "age", "dosage_mg", "biomarker_a", "systolic_bp", "adverse_event_flag"],
            "min_rows": 500,
            "max_rows": 1000,
            "target": "adverse_event_flag",
        },
        "media_video_engagement": {
            "path": "sample_datasets/media_video_engagement.csv",
            "columns": ["stream_session_id", "duration_seconds", "buffering_events", "network_type", "early_exit_drop"],
            "min_rows": 500,
            "max_rows": 1000,
            "target": "early_exit_drop",
        },
        "bank_marketing": {
            "path": "sample_datasets/bank_marketing.csv",
            "columns": ["age", "job", "marital", "education", "default", "balance", "housing", "loan", "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome", "y"],
            "min_rows": 1000,
            "max_rows": 50000,
            "target": "y",
        },
    }

    for ds_id, expected in expected_schemas.items():
        csv_path = Path(expected["path"])
        assert csv_path.exists(), f"Dataset file missing: {csv_path}"

        df = pd.read_csv(csv_path)
        assert len(df) >= expected["min_rows"], f"{ds_id} row count {len(df)} is below minimum {expected['min_rows']}"
        assert len(df) <= expected["max_rows"], f"{ds_id} row count {len(df)} exceeds maximum {expected['max_rows']}"

        actual_cols = list(df.columns)
        assert actual_cols == expected["columns"], f"{ds_id} columns mismatch!\nExpected: {expected['columns']}\nActual: {actual_cols}"

        # Assert no nulls in target column
        target_col = expected["target"]
        assert df[target_col].isna().sum() == 0, f"{ds_id} target column {target_col} contains null values"

        # Assert target column has binary variation
        unique_targets = df[target_col].nunique()
        assert unique_targets == 2, f"{ds_id} target column {target_col} should have 2 unique values, found {unique_targets}"


def test_planner_zero_hardcoding_across_all_industries():
    """
    Test 2: Verifies that InvestigationCampaignPlanner decomposes queries dynamically
    for each industry without leaking domain-specific terms across datasets.
    """
    for spec in BENCHMARK_SPECS:
        df = pd.read_csv(spec.dataset_path, nrows=50)
        plan_commands = InvestigationCampaignPlanner.decompose_investigation(
            query_raw=spec.query,
            df=df,
        )

        assert len(plan_commands) >= 5, f"Expected >= 5 stages for {spec.dataset_id}, got {len(plan_commands)}"

        # Check required capabilities are planned
        tools = [c.get("tool") for c in plan_commands]
        assert "eda_data" in tools
        assert "group_data" in tools
        assert "correlate_data" in tools
        assert "train_model" in tools

        # Assert that YouTube domain columns are NOT referenced in non-video datasets
        if spec.dataset_id != "media_video_engagement":
            banned = ["buffering_events", "duration_seconds", "early_exit_drop", "watch_time"]
            plan_dump = json.dumps(plan_commands).lower()
            for b in banned:
                assert b not in plan_dump, f"Domain leakage! Found '{b}' in plan for {spec.dataset_id}"


def test_cross_industry_benchmark_runner_single_dataset(tmp_path):
    """
    Test 3: Executes benchmark for an individual industry dataset and audits
    report generation, SQLite evidence persistence, and receipt verification.
    """
    db_file = tmp_path / "benchmarks_single.sqlite3"
    store = InvestigationStore(db_file)
    runner = CrossIndustryBenchmarkRunner()

    spec = next(s for s in BENCHMARK_SPECS if s.dataset_id == "ecommerce_churn")
    result = runner.run_benchmark_dataset(spec, store=store)

    assert result["status"] == "PASSED"
    assert result["passed"] is True
    assert result["executed_stage_count"] >= 5
    assert result["all_stages_succeeded"] is True

    # Audit report file
    report_path = Path(result["report_path"])
    assert report_path.exists(), f"Report file missing: {report_path}"
    report_text = report_path.read_text(encoding="utf-8")

    for section in CrossIndustryBenchmarkRunner.REQUIRED_REPORT_SECTIONS:
        assert re.search(re.escape(section), report_text, re.IGNORECASE), f"Report missing section: {section}"

    # Audit receipt
    assert result["receipt_valid"] is True
    assert result["receipt_tampered"] is False

    # Audit SQLite persistence
    assert result["evidence_artifacts_persisted"] >= 5


def test_cross_industry_generalization_5_domains(tmp_path):
    """
    Test Case 1: Cross-Industry Generalization Across 5 Domains.
    Executes the autonomous investigation campaign runner across all 5 industry benchmarks:
      1. E-Commerce (Target: has_churned)
      2. Telecom (Target: churn_label)
      3. Clinical (Target: adverse_event_flag)
      4. Media (Target: early_exit_drop)
      5. Banking (Target: y)

    Strict Verifications:
      - 5/5 domains complete all 7 analytical stages with status SUCCEEDED.
      - Target columns resolved dynamically without hardcoding.
      - ZERO domain leakage (no YouTube column names in Telecom/Clinical; no banking names in Media).
      - All 5 generated reports exist and their HMAC-SHA256 receipts validate valid=True.
    """
    db_file = tmp_path / "benchmarks_5_domains.sqlite3"
    store = InvestigationStore(db_file)
    runner = CrossIndustryBenchmarkRunner()

    suite_summary = runner.run_all_benchmarks(store=store, max_rows=500)

    # 1. Overall Suite Health Assertions
    assert suite_summary.get("status") == "PASSED", f"Benchmark suite failed: {suite_summary}"
    assert suite_summary.get("total_benchmarks") == 5, f"Expected 5 domains, got {suite_summary.get('total_benchmarks')}"
    assert suite_summary.get("passed_benchmarks") == 5, f"Expected 5 passed, got {suite_summary.get('passed_benchmarks')}"
    assert suite_summary.get("failed_benchmarks") == 0, f"Expected 0 failures, got {suite_summary.get('failed_benchmarks')}"

    results = suite_summary.get("results", {})
    assert len(results) == 5, f"Expected 5 domain results, got {len(results)}"

    required_stages = [
        "eda_data",
        "clean_data",
        "group_data",
        "correlate_data",
        "statistical_test",
        "train_model",
        "explain_features",
    ]

    expected_targets = {
        "ecommerce_churn": "has_churned",
        "telecom_subscription": "churn_label",
        "clinical_trial_adverse": "adverse_event_flag",
        "media_video_engagement": "early_exit_drop",
        "bank_marketing": "y",
    }

    banned_youtube_columns = ["watch_time", "video_id", "exit_timestamp", "drop_off_point", "viewer_id"]
    banned_banking_columns = ["balance", "campaign_calls", "pdays", "poutcome", "deposit", "euribor3m"]

    for spec in BENCHMARK_SPECS:
        ds_id = spec.dataset_id
        res = results.get(ds_id)
        assert res is not None, f"Results missing for benchmark dataset '{ds_id}'"

        # 2. 7 Stages SUCCEEDED Assertion
        assert res.get("status") == "PASSED", f"Domain '{ds_id}' status was not PASSED: {res}"
        assert res.get("all_stages_succeeded") is True, f"Domain '{ds_id}' had failing stages: {res.get('succeeded_stages')}"
        assert res.get("executed_stage_count") >= 7, f"Domain '{ds_id}' ran {res.get('executed_stage_count')} stages; expected >= 7"

        succeeded = res.get("succeeded_stages", [])
        for stage in required_stages:
            assert stage in succeeded, f"Required stage '{stage}' missing from succeeded stages in '{ds_id}': {succeeded}"

        # 3. Dynamic Target Column Resolution Assertion
        expected_target = expected_targets[ds_id]
        actual_target = res.get("target_column")
        assert actual_target == expected_target, (
            f"Target column mismatch for '{ds_id}'! Expected '{expected_target}', got '{actual_target}'"
        )

        # 4. Zero Domain Leakage Assertion
        report_path = res.get("report_path")
        assert report_path and Path(report_path).exists(), f"Report file missing at '{report_path}'"
        report_text = Path(report_path).read_text(encoding="utf-8")
        report_text_lower = report_text.lower()

        # Telecom & Clinical must NOT leak YouTube schema
        if ds_id in ("telecom_subscription", "clinical_trial_adverse"):
            for banned in banned_youtube_columns:
                assert banned not in report_text_lower, (
                    f"Domain leakage! Banned YouTube term '{banned}' found in {ds_id} report."
                )

        # Media must NOT leak Banking schema
        if ds_id == "media_video_engagement":
            for banned in banned_banking_columns:
                assert banned not in report_text_lower, (
                    f"Domain leakage! Banned banking term '{banned}' found in {ds_id} report."
                )

        # 5. Cryptographic Receipt Assertion (valid=True)
        assert res.get("receipt_valid") is True, f"Receipt for domain '{ds_id}' invalid: {res.get('receipt_checks')}"
        assert res.get("receipt_tampered") is False, f"Receipt for domain '{ds_id}' flagged as tampered"
        assert len(res.get("missing_report_sections", [])) == 0, (
            f"Domain '{ds_id}' report missing sections: {res.get('missing_report_sections')}"
        )

        # Independent extraction and verification of embedded cryptographic receipt
        json_match = re.search(r"```json\s*(\{.*?\})\s*```", report_text, re.DOTALL)
        assert json_match, f"No embedded JSON receipt block found in {ds_id} report"

        embedded_receipt_dict = json.loads(json_match.group(1))
        embedded_receipt = ExecutionReceipt.model_validate(embedded_receipt_dict)
        verification = verify_receipt(embedded_receipt, secret_key=runner.signing_key)

        assert verification.valid is True, f"Independent receipt verification failed for '{ds_id}': {verification.reason}"
        assert verification.tampered is False, f"Receipt for '{ds_id}' flagged as tampered"
        assert verification.checks_passed.get("signature_match") is True, f"Signature mismatch for '{ds_id}'"
        assert verification.checks_passed.get("payload_hash_match") is True, f"Payload hash mismatch for '{ds_id}'"


def test_cross_industry_benchmark_runner_all_5_industries(tmp_path):
    """
    Test 4: Executes the full cross-industry benchmark suite across all 5 domains.
    Uses max_rows=500 for fast CI-grade execution while testing real logic and ML.
    """
    db_file = tmp_path / "benchmarks_suite.sqlite3"
    store = InvestigationStore(db_file)
    runner = CrossIndustryBenchmarkRunner()

    # Run all 5 benchmarks (capped at 500 rows for fast execution)
    suite_summary = runner.run_all_benchmarks(store=store, max_rows=500)

    assert suite_summary["status"] == "PASSED"
    assert suite_summary["total_benchmarks"] == 5
    assert suite_summary["passed_benchmarks"] == 5
    assert suite_summary["failed_benchmarks"] == 0

    results = suite_summary["results"]
    for spec in BENCHMARK_SPECS:
        ds_id = spec.dataset_id
        assert ds_id in results, f"Missing benchmark result for {ds_id}"
        ds_res = results[ds_id]
        assert ds_res["status"] == "PASSED", f"Benchmark {ds_id} failed: {ds_res}"
        assert ds_res["receipt_valid"] is True
        assert Path(ds_res["report_path"]).exists()

    # Verify consolidated suite report exists
    suite_report = Path("workspace/output/CROSS_INDUSTRY_BENCHMARK_REPORT.md")
    assert suite_report.exists()
    suite_text = suite_report.read_text(encoding="utf-8")
    assert "Cross-Industry Generalization Matrix" in suite_text
    assert "E-Commerce & Retail" in suite_text
    assert "Telecommunications" in suite_text
    assert "Healthcare & Clinical Trials" in suite_text
    assert "Media & Streaming Entertainment" in suite_text
    assert "Banking & Financial Services" in suite_text


def test_adversarial_receipt_tamper_detection_in_benchmark(tmp_path):
    """
    Test 5: Adversarially tampers with an execution receipt to verify tamper detection.
    """
    db_file = tmp_path / "benchmarks_tamper.sqlite3"
    store = InvestigationStore(db_file)
    runner = CrossIndustryBenchmarkRunner()

    spec = next(s for s in BENCHMARK_SPECS if s.dataset_id == "clinical_trial_adverse")
    result = runner.run_benchmark_dataset(spec, store=store, max_rows=200)

    # Load report and extract genuine receipt
    report_text = Path(result["report_path"]).read_text(encoding="utf-8")
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", report_text, re.DOTALL)
    assert json_match

    receipt_dict = json.loads(json_match.group(1))

    # Genuine receipt verification
    receipt_obj = ExecutionReceipt.model_validate(receipt_dict)
    res_clean = verify_receipt(receipt_obj, secret_key=runner.signing_key)
    assert res_clean.valid is True
    assert res_clean.tampered is False

    # Adversarially tamper with systolic BP row count or status
    tampered_dict = json.loads(json_match.group(1))
    tampered_dict["status"] = "FAILURE_ALTERED"
    receipt_tampered = ExecutionReceipt.model_validate(tampered_dict)
    res_tampered = verify_receipt(receipt_tampered, secret_key=runner.signing_key)

    assert res_tampered.valid is False
    assert res_tampered.tampered is True
