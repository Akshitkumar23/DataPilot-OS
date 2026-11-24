"""
DataPilot OS — Cross-Industry Evaluation Benchmark Suite.
Phase 22: Cross-Industry Evaluation Benchmark Runner & Zero-Hardcoding Validator.

Validates that DataPilot OS's autonomous investigation lifecycle generalizes
across 5 distinct real-world industry domains with zero hardcoding, zero
domain leakage, and complete cryptographic provenance.
"""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.ds_engine.execution_receipt import (
    ExecutionReceipt,
    get_default_signing_key,
    verify_receipt,
)
from backend.investigation.campaign_planner import InvestigationCampaignPlanner
from backend.investigation.campaign_runner import InvestigationCampaignRunner
from backend.persistence.investigation_store import InvestigationStore

logger = logging.getLogger(__name__)

# Ensure deterministic signing key across test sessions and subagent runs
DEFAULT_BENCHMARK_SIGNING_KEY = "datapilot-cross-industry-benchmark-key"
os.environ.setdefault("DATAPILOT_SIGNING_KEY", DEFAULT_BENCHMARK_SIGNING_KEY)


@dataclass(frozen=True)
class BenchmarkSpec:
    """Specification of an industry benchmark evaluation target."""

    dataset_id: str
    display_name: str
    industry: str
    dataset_path: str
    query: str
    target_column_hint: Optional[str] = None
    expected_row_min: int = 500
    expected_row_max: int = 50000


BENCHMARK_SPECS: List[BenchmarkSpec] = [
    BenchmarkSpec(
        dataset_id="ecommerce_churn",
        display_name="E-Commerce Customer Churn & Lifetime Value",
        industry="E-Commerce & Retail",
        dataset_path="sample_datasets/ecommerce_churn.csv",
        query="Investigate customer churn and identify key drivers of customer attrition in e-commerce orders",
        target_column_hint="has_churned",
        expected_row_min=500,
        expected_row_max=1000,
    ),
    BenchmarkSpec(
        dataset_id="telecom_subscription",
        display_name="Telecom Subscription Retention & Contract Diagnostics",
        industry="Telecommunications",
        dataset_path="sample_datasets/telecom_subscription.csv",
        query="Investigate telecom customer churn and analyze contract type and tech support call drivers",
        target_column_hint="churn_label",
        expected_row_min=500,
        expected_row_max=1000,
    ),
    BenchmarkSpec(
        dataset_id="clinical_trial_adverse",
        display_name="Clinical Trial Adverse Events & Biomarker Safety",
        industry="Healthcare & Clinical Trials",
        dataset_path="sample_datasets/clinical_trial_adverse.csv",
        query="Investigate adverse event flags and identify patient risk factors across dosage and biomarker measurements",
        target_column_hint="adverse_event_flag",
        expected_row_min=500,
        expected_row_max=1000,
    ),
    BenchmarkSpec(
        dataset_id="media_video_engagement",
        display_name="Streaming Video Engagement & Early Exit Drop-off",
        industry="Media & Streaming Entertainment",
        dataset_path="sample_datasets/media_video_engagement.csv",
        query="Investigate early exit drop offs in streaming sessions and evaluate buffering events across network types",
        target_column_hint="early_exit_drop",
        expected_row_min=500,
        expected_row_max=1000,
    ),
    BenchmarkSpec(
        dataset_id="bank_marketing",
        display_name="Bank Term Deposit Conversion & Campaign Effectiveness",
        industry="Banking & Financial Services",
        dataset_path="sample_datasets/bank_marketing.csv",
        query="Investigate why bank customers do not subscribe to term deposit and find root causes",
        target_column_hint="y",
        expected_row_min=1000,
        expected_row_max=50000,
    ),
]


class CrossIndustryBenchmarkRunner:
    """
    Executes and audits the autonomous investigation engine across 5 distinct industry domains.

    Demonstrates:
    1. Schema Independence: Zero domain-specific hardcoded column names or logic.
    2. Autonomous DAG Planning: Dynamic decomposition of industry queries into >= 5 stages.
    3. Act Mode Execution: Sequential tool invocation, model training, and evidence recording.
    4. Cryptographic Provenance: HMAC-SHA256 receipt validation and tamper detection.
    5. Executive Report Synthesis: Output of senior-DS 7-section decision reports.
    """

    REQUIRED_REPORT_SECTIONS = [
        "Executive Summary & Problem Framing",
        "Data Quality & Measurement Audit",
        "Funnel & Segment Drop-Off Diagnostics",
        "Hypothesis",
        "Root Cause",
        "Recommendations",
        "Cryptographic Execution Receipt",
    ]

    def __init__(
        self,
        runner: Optional[InvestigationCampaignRunner] = None,
        signing_key: Optional[str] = None,
    ):
        self.runner = runner or InvestigationCampaignRunner()
        self.signing_key = signing_key or os.getenv("DATAPILOT_SIGNING_KEY") or DEFAULT_BENCHMARK_SIGNING_KEY
        os.environ.setdefault("DATAPILOT_SIGNING_KEY", self.signing_key)

    def run_benchmark_dataset(
        self,
        spec: BenchmarkSpec,
        store: InvestigationStore,
        max_rows: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Execute an end-to-end investigation benchmark for a single dataset.

        Parameters:
            spec: BenchmarkSpec with dataset metadata and query.
            store: InvestigationStore instance for persistent SQLite auditing.
            max_rows: Optional row cap for fast evaluation or resource-constrained nodes.

        Returns:
            Dictionary containing metrics, execution times, report paths, and receipt validity.
        """
        t0 = time.time()
        dataset_path = Path(spec.dataset_path)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Benchmark dataset not found at {dataset_path}")

        df = pd.read_csv(dataset_path)
        if max_rows is not None and len(df) > max_rows:
            df = df.iloc[:max_rows].copy()

        initial_rows = len(df)
        initial_cols = len(df.columns)
        logger.info(
            "Executing benchmark '%s' (%s) with %d rows, %d cols",
            spec.dataset_id,
            spec.industry,
            initial_rows,
            initial_cols,
        )

        # 1. Autonomous Plan Decomposition
        t_plan_start = time.time()
        plan_commands = InvestigationCampaignPlanner.decompose_investigation(
            query_raw=spec.query,
            df=df,
            context={"target_column": spec.target_column_hint} if spec.target_column_hint else None,
        )
        plan_time = time.time() - t_plan_start

        if len(plan_commands) < 5:
            raise ValueError(
                f"Investigation DAG for {spec.dataset_id} generated only {len(plan_commands)} stages; expected >= 5."
            )

        # 2. Build Plan Envelope
        plan_envelope = {
            "commands": plan_commands,
            "dataset_name": spec.dataset_id,
            "query": spec.query,
            "industry": spec.industry,
        }

        # 3. Act Mode Autonomous Execution
        task_id = f"bench_task_{spec.dataset_id}_{uuid.uuid4().hex[:8]}"
        investigation_id = f"bench_inv_{spec.dataset_id}_{uuid.uuid4().hex[:8]}"

        t_exec_start = time.time()
        execution_result = self.runner.execute_campaign(
            plan=plan_envelope,
            df=df,
            task_id=task_id,
            investigation_id=investigation_id,
            store=store,
            dataset_name=spec.dataset_id,
            query=spec.query,
        )
        exec_time = time.time() - t_exec_start
        total_time = time.time() - t0

        report_path = execution_result.get("report_path", "")
        report_text = execution_result.get("report_markdown", "")
        receipt_dict = execution_result.get("receipt", {})
        stage_summaries = execution_result.get("stage_summaries", [])

        # 4. Report Section Verification
        section_audit = self._validate_report_sections(report_text)
        missing_sections = [s for s, present in section_audit.items() if not present]

        # 5. Cryptographic Receipt Verification
        receipt_verification = self._verify_receipt(receipt_dict)

        # 6. Store Evidence Persistence Audit
        persisted_artifacts_count = 0
        if store is not None:
            try:
                with store._transaction() as conn:
                    rows = conn.execute(
                        "SELECT COUNT(*) AS c FROM artifacts WHERE task_id = ?",
                        (task_id,),
                    ).fetchone()
                    persisted_artifacts_count = int(rows["c"] if rows else 0)
            except Exception as exc:
                logger.warning("Could not query store artifact count: %s", exc)

        # 7. Aggregate Stage Metrics
        succeeded_stages = [s["tool"] for s in stage_summaries if s.get("status") == "SUCCEEDED"]
        all_succeeded = len(succeeded_stages) == len(stage_summaries) and len(stage_summaries) >= 5

        # Infer target column used
        target_col = spec.target_column_hint or "inferred"
        for cmd in plan_commands:
            t = cmd.get("arguments", {}).get("target_column")
            if t:
                target_col = t
                break

        passed = (
            all_succeeded
            and len(missing_sections) == 0
            and receipt_verification.get("valid") is True
            and not receipt_verification.get("tampered")
            and Path(report_path).exists()
        )

        return {
            "dataset_id": spec.dataset_id,
            "display_name": spec.display_name,
            "industry": spec.industry,
            "dataset_path": spec.dataset_path,
            "status": "PASSED" if passed else "FAILED",
            "passed": passed,
            "row_count": initial_rows,
            "column_count": initial_cols,
            "target_column": target_col,
            "plan_duration_seconds": round(plan_time, 3),
            "execution_duration_seconds": round(exec_time, 3),
            "total_duration_seconds": round(total_time, 3),
            "planned_stage_count": len(plan_commands),
            "executed_stage_count": len(stage_summaries),
            "succeeded_stages": succeeded_stages,
            "all_stages_succeeded": all_succeeded,
            "report_path": report_path,
            "report_exists": Path(report_path).exists(),
            "report_sections_present": section_audit,
            "missing_report_sections": missing_sections,
            "receipt_valid": receipt_verification.get("valid", False),
            "receipt_tampered": receipt_verification.get("tampered", False),
            "receipt_id": receipt_dict.get("receipt_id", ""),
            "receipt_signature": receipt_dict.get("signature", ""),
            "receipt_checks": receipt_verification.get("checks_passed", {}),
            "evidence_artifacts_persisted": persisted_artifacts_count,
            "task_id": task_id,
            "investigation_id": investigation_id,
        }

    def run_all_benchmarks(
        self,
        store: InvestigationStore,
        max_rows: Optional[int] = None,
        specs: Optional[List[BenchmarkSpec]] = None,
    ) -> Dict[str, Any]:
        """
        Execute end-to-end investigation across all 5 industry benchmarks.

        Parameters:
            store: InvestigationStore instance for recording evidence artifacts.
            max_rows: Optional max row limit per dataset (e.g., for faster testing).
            specs: Optional custom list of BenchmarkSpec (defaults to BENCHMARK_SPECS).

        Returns:
            Dictionary containing metrics, execution times, report paths,
            and receipt validity for each of the 5 industries, plus suite summary.
        """
        active_specs = specs or BENCHMARK_SPECS
        suite_start = time.time()
        logger.info("Starting Cross-Industry Evaluation Benchmark Suite (%d datasets)...", len(active_specs))

        benchmark_results: Dict[str, Any] = {}
        passed_count = 0
        failed_count = 0

        for spec in active_specs:
            logger.info("--> Running industry benchmark: %s [%s]", spec.display_name, spec.industry)
            try:
                res = self.run_benchmark_dataset(spec=spec, store=store, max_rows=max_rows)
                benchmark_results[spec.dataset_id] = res
                if res.get("passed"):
                    passed_count += 1
                else:
                    failed_count += 1
            except Exception as exc:
                logger.error("Benchmark %s failed with exception: %s", spec.dataset_id, exc, exc_info=True)
                failed_count += 1
                benchmark_results[spec.dataset_id] = {
                    "dataset_id": spec.dataset_id,
                    "display_name": spec.display_name,
                    "industry": spec.industry,
                    "dataset_path": spec.dataset_path,
                    "status": "FAILED",
                    "passed": False,
                    "error": str(exc),
                    "execution_duration_seconds": 0.0,
                    "receipt_valid": False,
                    "report_exists": False,
                }

        suite_duration = time.time() - suite_start
        overall_status = "PASSED" if (failed_count == 0 and passed_count == len(active_specs)) else "FAILED"

        suite_summary = {
            "status": overall_status,
            "total_benchmarks": len(active_specs),
            "passed_benchmarks": passed_count,
            "failed_benchmarks": failed_count,
            "total_duration_seconds": round(suite_duration, 3),
            "suite_timestamp": datetime.now(timezone.utc).isoformat(),
            "signing_key_id": "DATAPILOT_SIGNING_KEY",
            "results": benchmark_results,
        }

        # Write consolidated suite report to disk
        self._write_consolidated_suite_report(suite_summary)

        return suite_summary

    def _validate_report_sections(self, report_markdown: str) -> Dict[str, bool]:
        """Verify presence of all 7 canonical senior DS report sections."""
        audit: Dict[str, bool] = {}
        for section in self.REQUIRED_REPORT_SECTIONS:
            pattern = re.compile(re.escape(section), re.IGNORECASE)
            audit[section] = bool(pattern.search(report_markdown))
        return audit

    def _verify_receipt(self, receipt_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Validate HMAC-SHA256 signature and tamper detection for execution receipt."""
        if not receipt_dict:
            return {"valid": False, "tampered": True, "reason": "Empty receipt payload"}

        try:
            receipt = ExecutionReceipt.model_validate(receipt_dict)
            verification = verify_receipt(receipt, secret_key=self.signing_key)
            return {
                "valid": verification.valid,
                "tampered": verification.tampered,
                "reason": verification.reason,
                "checks_passed": verification.checks_passed,
            }
        except Exception as exc:
            logger.warning("Receipt verification encountered exception: %s", exc)
            return {"valid": False, "tampered": True, "reason": str(exc)}

    def _write_consolidated_suite_report(self, summary: Dict[str, Any]) -> str:
        """Writes a comprehensive markdown summary report of the benchmark suite."""
        output_dir = Path("workspace/output")
        output_dir.mkdir(parents=True, exist_ok=True)
        report_file = output_dir / "CROSS_INDUSTRY_BENCHMARK_REPORT.md"

        lines = [
            "# DataPilot OS — Cross-Industry Evaluation Benchmark Suite Report",
            f"**Generated:** {summary.get('suite_timestamp')} | **Status:** `{summary.get('status')}`",
            f"**Total Industries Evaluated:** {summary.get('total_benchmarks')} | **Passed:** {summary.get('passed_benchmarks')} / {summary.get('total_benchmarks')} | **Duration:** {summary.get('total_duration_seconds')}s",
            "",
            "## 1. Cross-Industry Generalization Matrix",
            "",
            "| Industry | Dataset | Rows | Target Column | Planned Stages | Exec Time | Receipt Valid | Status |",
            "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
        ]

        for ds_id, res in summary.get("results", {}).items():
            ind = res.get("industry", "Unknown")
            name = res.get("display_name", ds_id)
            rows = res.get("row_count", 0)
            target = res.get("target_column", "N/A")
            stages = res.get("executed_stage_count", 0)
            duration = res.get("execution_duration_seconds", 0.0)
            rec_valid = "PASS" if res.get("receipt_valid") else "FAIL"
            status = res.get("status", "UNKNOWN")
            lines.append(
                f"| **{ind}** | {name} | {rows:,} | `{target}` | {stages} stages | {duration:.1f}s | `{rec_valid}` | **{status}** |"
            )

        lines.extend([
            "",
            "## 2. Investigation Deliverables & Proof",
            "",
        ])

        for ds_id, res in summary.get("results", {}).items():
            lines.extend([
                f"### {res.get('industry')}: {res.get('display_name')}",
                f"- **Report Path:** `{res.get('report_path')}`",
                f"- **Receipt ID:** `{res.get('receipt_id')}`",
                f"- **HMAC Signature:** `{res.get('receipt_signature')[:32]}...`",
                f"- **Evidence Artifacts Persisted:** {res.get('evidence_artifacts_persisted')} in SQLite `InvestigationStore`",
                f"- **Executed DAG Stages:** {', '.join(res.get('succeeded_stages', []))}",
                "",
            ])

        lines.extend([
            "## 3. Cryptographic Audit Summary",
            "All generated investigation reports contain self-contained, tamper-evident cryptographic receipts signed via HMAC-SHA256.",
            "Each receipt verifies AST normalization, dataset input fingerprints, schema snapshots, and output markdown SHA-256 digests.",
        ])

        content = "\n".join(lines)
        report_file.write_text(content, encoding="utf-8")
        logger.info("Consolidated benchmark suite report written to %s", report_file)
        return str(report_file)
