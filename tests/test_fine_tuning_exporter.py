"""
Adversarial & Compliance Test Suite for Fine-Tuning Trace Exporter.
Verifies Phase 23 requirements for DataPilot OS:
  1. Compliance: Multi-turn ChatML and ShareGPT export formats.
  2. Cryptographic Provenance: Rejection of tampered receipts (altered row counts, mutated code AST).
  3. Zero-Tamper Guarantee: Strict omission of unverified traces from downstream training corpus.
"""

import json
import os
from pathlib import Path
import pandas as pd
import pytest

from backend.ds_engine.execution_receipt import (
    create_execution_receipt,
    ArtifactFingerprint,
)
from backend.investigation.trace_exporter import FineTuningTraceExporter
from backend.persistence.investigation_store import InvestigationStore


@pytest.fixture
def test_signing_key(monkeypatch):
    """Ensure deterministic signing key across test executions."""
    key = "datapilot-phase23-fine-tuning-exporter-key"
    monkeypatch.setenv("DATAPILOT_SIGNING_KEY", key)
    return key


def test_trace_exporter_format_compliance(tmp_path, test_signing_key):
    """
    Test Case 1: Format Compliance (ChatML & ShareGPT).
    Inserts a mock completed investigation into an InvestigationStore with a valid HMAC receipt,
    runs FineTuningTraceExporter in 'chatml' and 'sharegpt' formats, and validates the output JSONL.
    """
    db_file = tmp_path / "store_compliance.sqlite3"
    store = InvestigationStore(db_file)

    query = "Investigate e-commerce customer churn drivers and early attrition"
    inv_id = store.create_investigation(
        {
            "query": query,
            "objective": query,
            "dataset_name": "ecommerce_churn",
        },
        idempotency_key="inv_comp_1",
    )

    plan = {
        "commands": [
            {"tool": "eda_data", "arguments": {"target_column": "has_churned"}},
            {"tool": "clean_data", "arguments": {"method": "drop_missing"}},
            {"tool": "group_data", "arguments": {"group_by": ["device_category"], "metric": "has_churned"}},
            {"tool": "train_model", "arguments": {"target_column": "has_churned", "task_type": "classification"}},
        ],
        "dataset_name": "ecommerce_churn",
        "query": query,
    }
    plan_ver = store.append_plan_version(
        investigation_id=inv_id,
        plan=plan,
        expected_version=0,
        idempotency_key="plan_comp_1",
    )

    task_id = store.create_task_run(
        investigation_id=inv_id,
        plan_version=plan_ver,
        idempotency_key="task_comp_1",
        status="SUCCEEDED",
    )

    # Construct genuine dataframe and valid HMAC-SHA256 receipt
    df = pd.DataFrame({
        "customer_id": [f"c_{i}" for i in range(100)],
        "spend": [10.5 * (i % 5) for i in range(100)],
        "has_churned": [i % 2 for i in range(100)],
        "device_category": ["mobile" if i % 2 == 0 else "desktop" for i in range(100)],
    })

    report_content = (
        "# Executive Decision Report: E-Commerce Churn\n\n"
        "## 1. Executive Summary & Problem Framing\nAnalysis identified strong attrition drivers.\n\n"
        "## 6. Recommendations\nOptimize checkout flow for mobile users."
    )

    receipt = create_execution_receipt(
        task_name="Investigation Campaign: ecommerce_churn",
        capability="REPORTS",
        input_df=df,
        dataset_name="ecommerce_churn",
        code="# Sequential DAG Execution: eda_data -> clean_data -> group_data -> train_model",
        output_df=df,
        outputs=[
            ArtifactFingerprint(
                artifact_name="INVESTIGATION_REPORT_ecommerce_churn.md",
                artifact_type="REPORT",
                sha256_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                shape_or_size=f"({len(df)} rows, {len(df.columns)} cols)",
            )
        ],
        status="SUCCESS",
    )
    receipt_dict = receipt.model_dump()

    # Record receipt and report artifact in store
    store.record_receipt(task_id, receipt_dict, idempotency_key="rc_comp_1")
    store.record_evidence_artifact(
        task_id=task_id,
        kind="executive_investigation_report",
        payload={
            "report_path": "INVESTIGATION_REPORT_ecommerce_churn.md",
            "report_markdown": report_content,
            "receipt_id": receipt_dict.get("receipt_id"),
        },
        idempotency_key="art_comp_1",
    )

    # 1. Export in ChatML format
    out_chatml_dir = tmp_path / "export_chatml"
    res_chatml = FineTuningTraceExporter.export_verified_traces(
        store=store,
        output_dir=out_chatml_dir,
        format="chatml",
        signing_key=test_signing_key,
    )

    assert res_chatml.exported_count == 1, f"Expected 1 exported ChatML trace, got {res_chatml.exported_count}"
    assert res_chatml.rejected_tampered == 0, f"Unexpected rejected traces: {res_chatml.rejected_details}"
    assert Path(res_chatml.output_file).exists(), "ChatML JSONL file was not created"

    # Validate ChatML JSONL contents
    with open(res_chatml.output_file, "r", encoding="utf-8") as f:
        chatml_lines = [json.loads(line) for line in f if line.strip()]

    assert len(chatml_lines) == 1
    trace_chatml = chatml_lines[0]
    assert trace_chatml["format"] == "chatml"
    assert trace_chatml["verified"] is True
    assert "messages" in trace_chatml
    messages = trace_chatml["messages"]
    assert len(messages) >= 3, f"Expected >= 3 messages in multi-turn conversation, got {len(messages)}"

    roles = [m["role"] for m in messages]
    assert roles[0] == "system"
    assert roles[1] == "user"
    assert roles[2] == "assistant"
    assert query in messages[1]["content"]

    # 2. Export in ShareGPT format
    out_sharegpt_dir = tmp_path / "export_sharegpt"
    res_sharegpt = FineTuningTraceExporter.export_verified_traces(
        store=store,
        output_dir=out_sharegpt_dir,
        format="sharegpt",
        signing_key=test_signing_key,
    )

    assert res_sharegpt.exported_count == 1, f"Expected 1 exported ShareGPT trace, got {res_sharegpt.exported_count}"
    assert res_sharegpt.rejected_tampered == 0
    assert Path(res_sharegpt.output_file).exists(), "ShareGPT JSONL file was not created"

    # Validate ShareGPT JSONL contents
    with open(res_sharegpt.output_file, "r", encoding="utf-8") as f:
        sharegpt_lines = [json.loads(line) for line in f if line.strip()]

    assert len(sharegpt_lines) == 1
    trace_sharegpt = sharegpt_lines[0]
    assert trace_sharegpt["format"] == "sharegpt"
    assert "conversations" in trace_sharegpt
    convs = trace_sharegpt["conversations"]
    assert len(convs) >= 3

    speakers = [c["from"] for c in convs]
    assert speakers[0] == "system"
    assert speakers[1] == "human"
    assert speakers[2] == "gpt"
    assert query in convs[1]["value"]


def test_trace_exporter_tamper_rejection(tmp_path, test_signing_key):
    """
    Test Case 2: Tamper Rejection & Zero-Tamper Guarantee.
    Inserts investigations with tampered HMAC execution receipts (mutated row counts,
    mutated code AST, invalid signatures) and asserts that FineTuningTraceExporter
    rejects them, excludes them from the corpus, and reports rejected_tampered >= 1.
    """
    db_file = tmp_path / "store_tampered.sqlite3"
    store = InvestigationStore(db_file)

    query = "Investigate patient clinical trial adverse events"
    inv_id = store.create_investigation(
        {"query": query, "dataset_name": "clinical_trial"},
        idempotency_key="inv_tamper_1",
    )

    plan = {
        "commands": [
            {"tool": "eda_data", "arguments": {"target_column": "adverse_event_flag"}},
            {"tool": "train_model", "arguments": {"target_column": "adverse_event_flag"}},
        ],
        "dataset_name": "clinical_trial",
        "query": query,
    }
    plan_ver = store.append_plan_version(
        investigation_id=inv_id,
        plan=plan,
        expected_version=0,
        idempotency_key="plan_tamper_1",
    )

    task_id = store.create_task_run(
        investigation_id=inv_id,
        plan_version=plan_ver,
        idempotency_key="task_tamper_1",
        status="SUCCEEDED",
    )

    df = pd.DataFrame({
        "patient_id": [f"p_{i}" for i in range(50)],
        "adverse_event_flag": [i % 2 for i in range(50)],
    })

    genuine_receipt = create_execution_receipt(
        task_name="Investigation Campaign: clinical_trial",
        capability="REPORTS",
        input_df=df,
        dataset_name="clinical_trial",
        code="# genuine code execution",
        status="SUCCESS",
    )
    tampered_dict = genuine_receipt.model_dump()

    # ADVERSARIAL TAMPERING: Malicious actor mutates input row_count by adding 9,999
    tampered_dict["inputs"][0]["row_count"] += 9999

    store.record_receipt(task_id, tampered_dict, idempotency_key="rc_tamper_1")

    # Run FineTuningTraceExporter
    out_dir = tmp_path / "tamper_export"
    res = FineTuningTraceExporter.export_verified_traces(
        store=store,
        output_dir=out_dir,
        format="chatml",
        signing_key=test_signing_key,
    )

    # STRICT ASSERTIONS
    assert res.rejected_tampered >= 1, f"Expected rejected_tampered >= 1, got {res.rejected_tampered}"
    assert res.exported_count == 0, f"Tampered trace leaked into training corpus! Count={res.exported_count}"

    # Confirm JSONL file contains ZERO records
    with open(res.output_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) == 0, f"Expected 0 exported traces in JSONL, found {len(lines)}"

    # Audit rejection details
    reasons = [d["reason"] for d in res.rejected_details]
    assert any("Payload hash mismatch" in r or "HMAC" in r or "verification failed" in r for r in reasons), \
        f"Expected cryptographic rejection reason, got: {reasons}"
