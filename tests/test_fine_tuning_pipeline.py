"""
DataPilot OS — Phase 23: Test Suite for Local LLM Fine-Tuning Pipeline & Trace Exporter.

Verifies:
1. End-to-end export of verified successful investigation traces into ChatML, ShareGPT, and Alpaca formats.
2. Strict Quality Filter & HMAC-SHA256 Cryptographic Tamper Detection.
3. Rejection of investigations with missing receipts, invalid signatures, tampered payloads, or errored stages.
4. Schema summary grounding (columns, data types, sample values) in user prompt.
5. Senior Data Scientist persona with registered ToolSpecs in system instruction.
6. Multi-stage DAG, tool arguments, statistical interpretations, and 7-section executive report in assistant response.
7. CLI functionality of `datapilot_finetune.py` (`export` and `generate-config`).
8. Production-grade 4-bit QLoRA YAML configuration specifications for Axolotl / Unsloth.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from backend.core.dataset_registry import dataset_registry
from backend.ds_engine.execution_receipt import (
    ArtifactFingerprint,
    ExecutionReceipt,
    ReceiptSigner,
    create_execution_receipt,
    verify_receipt,
)
from backend.intelligence.fine_tuning_exporter import FineTuningTraceExporter
from backend.investigation.campaign_runner import InvestigationCampaignRunner
from backend.persistence.investigation_store import InvestigationStore
from datapilot_finetune import build_lora_config, run_export, run_generate_config


@pytest.fixture
def mock_telecom_data():
    """Provides structured tabular dataset for testing investigation execution without leakage."""
    import numpy as np
    rng = np.random.default_rng(42)
    n = 200
    monthly_spend = rng.uniform(20.0, 120.0, size=n)
    tenure_months = rng.integers(1, 72, size=n)
    contract_type = rng.choice(["Month-to-month", "One year", "Two year"], size=n)

    # Probabilistic churn with realistic variance (no deterministic leakage)
    noise = rng.normal(0, 0.8, size=n)
    score = (monthly_spend / 80.0) - (tenure_months / 40.0) + noise
    churn = (score > 0).astype(int)

    return pd.DataFrame({
        "customer_id": [f"CUST_{i:04d}" for i in range(n)],
        "contract_type": contract_type,
        "monthly_spend": monthly_spend,
        "tenure_months": tenure_months,
        "churn": churn,
    })


@pytest.fixture
def executed_investigation_store(tmp_path, mock_telecom_data):
    """Executes a real analytical investigation campaign and persists it to InvestigationStore."""
    from backend.investigation.campaign_planner import InvestigationCampaignPlanner
    db_path = tmp_path / "test_investigations.sqlite3"
    store = InvestigationStore(db_path)

    ds_name = "telecom_customer_churn"
    dataset_registry.register(ds_name, mock_telecom_data)

    inv_id = store.create_investigation(
        {"goal": "Investigate why customers churn early", "dataset_name": ds_name},
        idempotency_key="inv_telecom_churn_01",
    )

    planner_commands = InvestigationCampaignPlanner.decompose_investigation(
        "Investigate why customers churn early",
        mock_telecom_data,
    )
    plan = {
        "commands": planner_commands,
        "dataset_name": ds_name,
        "goal": "Investigate why customers churn early",
    }

    runner = InvestigationCampaignRunner()
    task_id = "task_churn_run_01"
    runner.execute_campaign(
        plan=plan,
        df=mock_telecom_data,
        task_id=task_id,
        investigation_id=inv_id,
        store=store,
        dataset_name=ds_name,
        query="Investigate why customers churn early",
    )

    return store, inv_id, task_id, ds_name


def test_fine_tuning_exporter_successful_export_chatml(executed_investigation_store, tmp_path):
    """Verifies successful investigation trace export in ChatML format."""
    store, inv_id, task_id, ds_name = executed_investigation_store
    output_jsonl = tmp_path / "traces_chatml.jsonl"

    exporter = FineTuningTraceExporter()
    summary = exporter.export_verified_traces(store, str(output_jsonl), format="chatml")

    assert summary["total_investigations"] == 1
    assert summary["exported_traces"] == 1
    assert summary["rejected_tampered"] == 0
    assert output_jsonl.exists()

    lines = [json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").strip().splitlines()]
    assert len(lines) == 1
    record = lines[0]

    assert "messages" in record
    messages = record["messages"]
    assert len(messages) == 3

    # 1. System Instruction Check: Persona & ToolSpecs
    sys_msg = messages[0]
    assert sys_msg["role"] == "system"
    assert "DataPilot OS" in sys_msg["content"]
    assert "Registered Tool Specifications" in sys_msg["content"]
    assert "eda_data" in sys_msg["content"]
    assert "group_data" in sys_msg["content"]

    # 2. User Message Check: Query & Schema Grounding
    usr_msg = messages[1]
    assert usr_msg["role"] == "user"
    assert "Dataset Schema & Context" in usr_msg["content"]
    assert "contract_type" in usr_msg["content"]
    assert "monthly_spend" in usr_msg["content"]
    assert "Investigate why customers churn early" in usr_msg["content"]

    # 3. Assistant Response Check: DAG, Interpretations, 7-Section Report
    asst_msg = messages[2]
    assert asst_msg["role"] == "assistant"
    assert "Multi-Stage Investigation DAG" in asst_msg["content"]
    assert "Intermediate Statistical Interpretations" in asst_msg["content"]
    assert "Executive Decision Report" in asst_msg["content"]
    assert "# Executive Summary & Problem Framing" in asst_msg["content"]
    assert "Cryptographic Execution Receipt" in asst_msg["content"]


def test_fine_tuning_exporter_sharegpt_and_alpaca_formats(executed_investigation_store, tmp_path):
    """Verifies trace export across ShareGPT and Alpaca schemas."""
    store, inv_id, task_id, ds_name = executed_investigation_store

    # Test ShareGPT
    sharegpt_path = tmp_path / "traces_sharegpt.jsonl"
    exporter = FineTuningTraceExporter()
    summary_sg = exporter.export_verified_traces(store, str(sharegpt_path), format="sharegpt")
    assert summary_sg["exported_traces"] == 1

    sg_records = [json.loads(line) for line in sharegpt_path.read_text(encoding="utf-8").strip().splitlines()]
    assert len(sg_records) == 1
    sg = sg_records[0]
    assert "conversations" in sg
    convs = sg["conversations"]
    assert [c["from"] for c in convs] == ["system", "human", "gpt"]

    # Test Alpaca
    alpaca_path = tmp_path / "traces_alpaca.jsonl"
    summary_alp = exporter.export_verified_traces(store, str(alpaca_path), format="alpaca")
    assert summary_alp["exported_traces"] == 1

    alp_records = [json.loads(line) for line in alpaca_path.read_text(encoding="utf-8").strip().splitlines()]
    assert len(alp_records) == 1
    alp = alp_records[0]
    assert "instruction" in alp
    assert "input" in alp
    assert "output" in alp
    assert "Registered Tool Specifications" in alp["instruction"]
    assert "Dataset Schema" in alp["input"]
    assert "Executive Decision Report" in alp["output"]


def test_quality_filter_rejects_tampered_receipt(executed_investigation_store, tmp_path):
    """
    Adversarial Check: Modifies the execution receipt payload without updating HMAC signature.
    The quality filter MUST detect the tampering and reject the trace.
    """
    store, inv_id, task_id, ds_name = executed_investigation_store

    # Tamper receipt in the receipts table
    with store._transaction(write=True) as conn:
        receipt_row = conn.execute("SELECT receipt_json FROM receipts WHERE task_id = ?", (task_id,)).fetchone()
        assert receipt_row is not None
        receipt_data = json.loads(receipt_row["receipt_json"])

        # Tamper payload by altering task_name
        receipt_data["task_name"] = "TAMPERED_INSPECTION_ATTACK"

        conn.execute(
            "UPDATE receipts SET receipt_json = ? WHERE task_id = ?",
            (json.dumps(receipt_data), task_id),
        )

    out_file = tmp_path / "tampered_export.jsonl"
    exporter = FineTuningTraceExporter()
    summary = exporter.export_verified_traces(store, str(out_file), format="chatml")

    assert summary["total_investigations"] == 1
    assert summary["exported_traces"] == 0
    assert summary["rejected_tampered"] == 1


def test_quality_filter_rejects_missing_receipt(tmp_path, mock_telecom_data):
    """Adversarial Check: Investigation with missing receipt must be rejected."""
    db_path = tmp_path / "missing_receipt.sqlite3"
    store = InvestigationStore(db_path)

    inv_id = store.create_investigation(
        {"goal": "Investigate without receipt", "dataset_name": "test_ds"},
        idempotency_key="inv_no_receipt",
    )
    store.append_plan_version(
        inv_id,
        {"steps": [{"step_id": "1", "tool": "eda_data", "depends_on": []}]},
        expected_version=0,
        idempotency_key="plan_v1_no_rcpt",
    )
    store.create_task_run(inv_id, 1, task_id="task_no_receipt", idempotency_key="task_no_rcpt")

    # Add stage artifact but NO receipt
    store.record_evidence_artifact(
        task_id="task_no_receipt",
        kind="investigation_step_1_eda_data",
        payload={"status": "SUCCEEDED", "summary": "EDA done"},
        idempotency_key="step_1",
    )

    out_file = tmp_path / "missing_rcpt_export.jsonl"
    exporter = FineTuningTraceExporter()
    summary = exporter.export_verified_traces(store, str(out_file), format="chatml")

    assert summary["total_investigations"] == 1
    assert summary["exported_traces"] == 0
    assert summary["rejected_tampered"] == 1


def test_quality_filter_rejects_failed_stage(executed_investigation_store, tmp_path):
    """Adversarial Check: Investigation where any analytical stage failed must be rejected."""
    store, inv_id, task_id, ds_name = executed_investigation_store

    # Insert a failed stage artifact into the investigation
    store.record_evidence_artifact(
        task_id=task_id,
        kind="investigation_step_4_failed_model",
        payload={"status": "FAILED", "error": "ConvergenceWarning: Model failed to converge on data"},
        idempotency_key="step_4_fail",
    )

    out_file = tmp_path / "failed_stage_export.jsonl"
    exporter = FineTuningTraceExporter()
    summary = exporter.export_verified_traces(store, str(out_file), format="chatml")

    assert summary["total_investigations"] == 1
    assert summary["exported_traces"] == 0
    assert summary["rejected_tampered"] == 1


def test_datapilot_finetune_cli_export(executed_investigation_store, tmp_path):
    """Verifies datapilot_finetune CLI export command end-to-end."""
    store, inv_id, task_id, ds_name = executed_investigation_store
    output_jsonl = tmp_path / "cli_exported_traces.jsonl"

    cmd = [
        sys.executable,
        "datapilot_finetune.py",
        "export",
        "--store",
        str(store.db_path),
        "--output",
        str(output_jsonl),
        "--format",
        "chatml",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"CLI export failed: {proc.stderr}\n{proc.stdout}"
    assert "Export Summary" in proc.stdout
    assert "Successfully Exported Traces : 1" in proc.stdout
    assert output_jsonl.exists()


def test_datapilot_finetune_cli_generate_config(tmp_path):
    """Verifies datapilot_finetune CLI generate-config command for Qwen and Llama."""
    qwen_config_path = tmp_path / "test_qwen_config.yaml"
    cmd_qwen = [
        sys.executable,
        "datapilot_finetune.py",
        "generate-config",
        "--model",
        "Qwen/Qwen2.5-Coder-14B-Instruct",
        "--output",
        str(qwen_config_path),
        "--framework",
        "axolotl",
        "--lr",
        "0.0002",
        "--lora-r",
        "16",
        "--lora-alpha",
        "32",
    ]
    proc = subprocess.run(cmd_qwen, capture_output=True, text=True)
    assert proc.returncode == 0, f"Generate config failed: {proc.stderr}"
    assert qwen_config_path.exists()

    with open(qwen_config_path, "r", encoding="utf-8") as f:
        qwen_cfg = yaml.safe_load(f)

    assert qwen_cfg["base_model"] == "Qwen/Qwen2.5-Coder-14B-Instruct"
    assert qwen_cfg["load_in_4bit"] is True
    assert qwen_cfg["adapter"] == "qlora"
    assert qwen_cfg["lora_r"] == 16
    assert qwen_cfg["lora_alpha"] == 32
    assert qwen_cfg["learning_rate"] == 0.0002
    assert qwen_cfg["lora_target_modules"] == [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ]


def test_production_qwen_lora_config_yaml():
    """Verifies the canonical configs/qwen_lora_config.yaml against production specifications."""
    config_path = Path("configs/qwen_lora_config.yaml")
    assert config_path.exists(), "configs/qwen_lora_config.yaml must exist"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Base Model & 4-Bit Quantization
    assert cfg["base_model"] == "Qwen/Qwen2.5-Coder-14B-Instruct"
    assert cfg["load_in_4bit"] is True
    assert cfg["adapter"] == "qlora"

    # LoRA Target Modules & Rank
    required_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert cfg["lora_target_modules"] == required_modules
    assert cfg["lora_r"] == 16
    assert cfg["lora_alpha"] == 32

    # Optimization
    assert cfg["learning_rate"] == 0.0002
    assert cfg["optimizer"] == "paged_adamw_8bit"
    assert cfg["lr_scheduler"] == "cosine"
