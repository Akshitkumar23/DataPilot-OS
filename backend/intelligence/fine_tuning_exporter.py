"""
DataPilot OS — Phase 23: Evaluation-Driven Local LLM Fine-Tuning Pipeline & Trace Exporter.

Curates verified successful investigation traces from InvestigationStore into standard
LLM fine-tuning datasets (ChatML, ShareGPT, Alpaca) with cryptographic HMAC-SHA256
execution receipt verification. Rejects any missing, corrupt, tampered, or errored investigations.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import pandas as pd

from backend.core.dataset_registry import dataset_registry
from backend.ds_engine.execution_receipt import (
    ExecutionReceipt,
    ReceiptVerificationResult,
    receipt_repo,
    verify_receipt,
)
from backend.persistence.investigation_store import InvestigationStore

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class FineTuningTraceExporter:
    """
    Exports verified investigation traces from InvestigationStore into fine-tuning datasets.

    Strict Quality Filter:
    - Cryptographically verifies execution receipts with HMAC-SHA256.
    - Rejects traces with missing receipts, invalid signatures, or tampered payloads.
    - Rejects any investigation where any execution stage failed or produced unhandled errors.
    """

    def __init__(self, system_persona: Optional[str] = None):
        self.system_persona = system_persona or self.build_default_persona()

    @classmethod
    def build_default_persona(cls) -> str:
        """Constructs canonical Senior Data Scientist autonomous planning persona with registered ToolSpecs."""
        tool_descriptions: List[str] = []
        try:
            from modules.capability_registry import capability_registry
            specs = capability_registry.list_tool_specs()
            for s in specs:
                desc = (s.description or "").strip()
                cat = getattr(s, "category", "general")
                tool_descriptions.append(f"- Tool: `{s.name}` (Category: {cat})\n  Description: {desc}")
        except Exception as exc:
            logger.warning("Could not query CapabilityRegistry dynamically: %s", exc)
            # Safe foundational fallback
            for tool_name, desc in [
                ("eda_data", "Profile dataset shapes, column types, null fractions, and summary statistics."),
                ("clean_data", "Impute missing values, drop degenerate columns, and remove duplicates."),
                ("group_data", "Compute multi-dimensional aggregations, metrics, and rate comparisons."),
                ("correlate_data", "Calculate Pearson/Spearman correlation matrices and detect multicollinearity."),
                ("statistical_test", "Run hypothesis testing: t-test, ANOVA, Kruskal-Wallis, Mann-Whitney U."),
                ("train_model", "Train predictive models (GBDT, Random Forest) with leakage guards and metrics."),
                ("explain_features", "Compute global and local feature importance via SHAP values."),
            ]:
                tool_descriptions.append(f"- Tool: `{tool_name}`\n  Description: {desc}")

        tools_block = "\n".join(tool_descriptions)

        return (
            "You are DataPilot OS, an autonomous Senior Data Scientist, Lead Quantitative Researcher, and ML Engineer.\n"
            "Your role is to autonomously investigate complex analytical business questions grounded strictly in dataset evidence.\n"
            "Operational Protocol:\n"
            "1. Analyze the user question and the dynamic schema (columns, types, sample values).\n"
            "2. Propose a deterministic, multi-stage Directed Acyclic Graph (DAG) using only registered tools.\n"
            "3. Ground all tool arguments strictly in available columns and declared types.\n"
            "4. Provide intermediate statistical interpretations for each step.\n"
            "5. Deliver a comprehensive 7-section executive decision report with findings, root causes, and business recommendations.\n\n"
            "### Registered Tool Specifications\n"
            f"{tools_block}"
        )

    def export_verified_traces(
        self,
        store: InvestigationStore,
        output_path: str,
        format: str = "chatml",
    ) -> Dict[str, Any]:
        """
        Scans InvestigationStore, applies strict cryptographic verification, and writes JSONL traces.

        Args:
            store: InvestigationStore instance.
            output_path: Destination JSONL file path.
            format: Target format ('chatml', 'sharegpt', or 'alpaca').

        Returns:
            Summary dict with total_investigations, exported_traces, rejected_tampered, output_file.
        """
        normalized_format = format.strip().lower()
        if normalized_format not in ("chatml", "sharegpt", "alpaca"):
            raise ValueError(
                f"Unsupported format '{format}'. Supported formats are: 'chatml', 'sharegpt', 'alpaca'."
            )

        total_investigations = 0
        exported_traces: List[Dict[str, Any]] = []
        rejected_tampered = 0

        # Query all investigations
        with store._transaction() as conn:
            inv_rows = conn.execute(
                "SELECT investigation_id, spec_json, status, created_at FROM investigations ORDER BY created_at ASC"
            ).fetchall()

        total_investigations = len(inv_rows)

        for inv_row in inv_rows:
            inv_id = str(inv_row["investigation_id"])
            spec = self._safe_json_decode(inv_row["spec_json"])
            query = (
                spec.get("goal")
                or spec.get("query")
                or spec.get("objective")
                or "Investigate dataset drivers and patterns"
            )

            # Retrieve task runs for this investigation
            with store._transaction() as conn:
                task_rows = conn.execute(
                    "SELECT task_id, plan_version, status, error_json FROM task_runs WHERE investigation_id = ?",
                    (inv_id,),
                ).fetchall()

            if not task_rows:
                logger.info("Investigation %s has no task runs — rejecting", inv_id)
                rejected_tampered += 1
                continue

            # Check for failed task runs
            has_task_error = any(
                (t["status"] or "").lower() in ("failed", "error", "cancelled") or t["error_json"]
                for t in task_rows
            )
            if has_task_error:
                logger.info("Investigation %s has failed task run — rejecting", inv_id)
                rejected_tampered += 1
                continue

            task_ids = [str(t["task_id"]) for t in task_rows]

            # 1. Look up execution receipt
            receipt_obj = self._resolve_receipt(store, task_ids)
            if receipt_obj is None:
                logger.info("Investigation %s missing execution receipt — rejecting", inv_id)
                rejected_tampered += 1
                continue

            # 2. Strict HMAC-SHA256 Cryptographic Verification
            verification: ReceiptVerificationResult = verify_receipt(receipt_obj)
            if not verification.valid or verification.tampered:
                logger.warning(
                    "Investigation %s failed receipt cryptographic verification (%s) — rejecting",
                    inv_id,
                    verification.reason,
                )
                rejected_tampered += 1
                continue

            if receipt_obj.status != "SUCCESS":
                logger.info("Investigation %s receipt status is %s — rejecting", inv_id, receipt_obj.status)
                rejected_tampered += 1
                continue

            # 3. Retrieve stage artifacts & verify zero stage errors
            stage_artifacts = self._resolve_stage_artifacts(store, task_ids)
            if not stage_artifacts:
                logger.info("Investigation %s has no stage artifacts — rejecting", inv_id)
                rejected_tampered += 1
                continue

            has_stage_error = False
            for stage in stage_artifacts:
                st = stage.get("status")
                err = stage.get("error")
                if st not in ("SUCCEEDED", "SUCCESS") or err:
                    has_stage_error = True
                    break

            if has_stage_error:
                logger.info("Investigation %s has failed/errored stage — rejecting", inv_id)
                rejected_tampered += 1
                continue

            # 4. Resolve executive report markdown
            report_markdown = self._resolve_report_markdown(store, task_ids, receipt_obj)
            if not report_markdown or len(report_markdown.strip()) < 50:
                logger.info("Investigation %s missing or incomplete report markdown — rejecting", inv_id)
                rejected_tampered += 1
                continue

            # 5. Build components
            dataset_name = (
                spec.get("dataset_name")
                or (receipt_obj.inputs[0].dataset_name if receipt_obj.inputs else "dataset")
            )
            schema_summary = self._build_schema_summary(dataset_name, receipt_obj, stage_artifacts)
            user_message = self._build_user_message(query, schema_summary)
            assistant_response = self._build_assistant_response(stage_artifacts, report_markdown)

            formatted_trace = self.format_trace(
                system_instruction=self.system_persona,
                user_message=user_message,
                assistant_response=assistant_response,
                format=normalized_format,
            )
            exported_traces.append(formatted_trace)

        # Write lines to output file
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as f:
            for trace in exported_traces:
                f.write(json.dumps(trace, ensure_ascii=False) + "\n")

        summary = {
            "total_investigations": total_investigations,
            "exported_traces": len(exported_traces),
            "rejected_tampered": rejected_tampered,
            "output_file": str(out_file.resolve()),
        }
        logger.info("Trace export completed: %s", summary)
        return summary

    def format_trace(
        self,
        system_instruction: str,
        user_message: str,
        assistant_response: str,
        format: str = "chatml",
    ) -> Dict[str, Any]:
        """Formats the 3-part conversation tuple into the specified fine-tuning schema."""
        fmt = format.strip().lower()
        if fmt == "chatml":
            return {
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_message},
                    {"role": "assistant", "content": assistant_response},
                ]
            }
        elif fmt == "sharegpt":
            return {
                "conversations": [
                    {"from": "system", "value": system_instruction},
                    {"from": "human", "value": user_message},
                    {"from": "gpt", "value": assistant_response},
                ]
            }
        elif fmt == "alpaca":
            return {
                "instruction": system_instruction,
                "input": user_message,
                "output": assistant_response,
            }
        else:
            raise ValueError(f"Unknown format: {format}")

    def _resolve_receipt(self, store: InvestigationStore, task_ids: List[str]) -> Optional[ExecutionReceipt]:
        """Discovers and parses ExecutionReceipt from receipts table, artifact metadata, or receipt_repo."""
        placeholders = ",".join("?" for _ in task_ids)

        # 1. Check store receipts table
        try:
            with store._transaction() as conn:
                rows = conn.execute(
                    f"SELECT receipt_json FROM receipts WHERE task_id IN ({placeholders}) ORDER BY created_at DESC",
                    task_ids,
                ).fetchall()
                if rows:
                    for r in rows:
                        receipt_data = self._safe_json_decode(r["receipt_json"])
                        if receipt_data:
                            try:
                                return ExecutionReceipt(**receipt_data)
                            except Exception:
                                # Malformed or tampered schema
                                return None
                    return None
        except Exception as exc:
            logger.debug("Querying receipts table encountered: %s", exc)

        # 2. Check artifacts table (kind = 'executive_investigation_report' or 'execution_receipt')
        try:
            with store._transaction() as conn:
                rows = conn.execute(
                    f"SELECT kind, metadata_json FROM artifacts WHERE task_id IN ({placeholders}) AND kind IN ('executive_investigation_report', 'execution_receipt')",
                    task_ids,
                ).fetchall()
                for r in rows:
                    meta = self._safe_json_decode(r["metadata_json"])
                    payload = meta.get("payload") if isinstance(meta, dict) else {}
                    if isinstance(payload, dict):
                        # Check if full receipt dict is attached
                        if "receipt" in payload and isinstance(payload["receipt"], dict):
                            try:
                                return ExecutionReceipt(**payload["receipt"])
                            except Exception:
                                return None
                        # Check receipt_id lookup in receipt_repo
                        receipt_id = payload.get("receipt_id")
                        if receipt_id:
                            cached = receipt_repo.get_receipt(receipt_id)
                            if cached:
                                return cached
        except Exception as exc:
            logger.debug("Querying artifacts table for receipt encountered: %s", exc)

        # 3. Direct lookup in global receipt_repo
        for tid in task_ids:
            for r in receipt_repo.list_receipts(limit=50):
                if tid in r.task_name:
                    return r

        return None

    def _resolve_stage_artifacts(
        self, store: InvestigationStore, task_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """Retrieves and parses ordered stage execution summaries."""
        placeholders = ",".join("?" for _ in task_ids)
        stages: List[Dict[str, Any]] = []

        try:
            with store._transaction() as conn:
                rows = conn.execute(
                    f"SELECT kind, metadata_json FROM artifacts WHERE task_id IN ({placeholders}) AND kind LIKE 'investigation_step_%' ORDER BY created_at ASC",
                    task_ids,
                ).fetchall()
                for r in rows:
                    meta = self._safe_json_decode(r["metadata_json"])
                    payload = meta.get("payload") if isinstance(meta, dict) else {}
                    if isinstance(payload, dict) and payload:
                        stages.append(payload)
        except Exception as exc:
            logger.warning("Failed to retrieve stage artifacts: %s", exc)

        return stages

    def _resolve_report_markdown(
        self,
        store: InvestigationStore,
        task_ids: List[str],
        receipt: ExecutionReceipt,
    ) -> Optional[str]:
        """Resolves executive report markdown from store artifacts or disk."""
        placeholders = ",".join("?" for _ in task_ids)
        try:
            with store._transaction() as conn:
                rows = conn.execute(
                    f"SELECT metadata_json FROM artifacts WHERE task_id IN ({placeholders}) AND kind = 'executive_investigation_report'",
                    task_ids,
                ).fetchall()
                for r in rows:
                    meta = self._safe_json_decode(r["metadata_json"])
                    payload = meta.get("payload") if isinstance(meta, dict) else {}
                    if isinstance(payload, dict):
                        if payload.get("report_markdown"):
                            return payload["report_markdown"]
                        report_path = payload.get("report_path")
                        if report_path and Path(report_path).exists():
                            return Path(report_path).read_text(encoding="utf-8")
        except Exception as exc:
            logger.debug("Failed to resolve report markdown from artifacts: %s", exc)

        # Fallback to output fingerprints in receipt
        for out in receipt.outputs:
            if out.artifact_type == "REPORT" and out.artifact_name:
                for candidate in [
                    Path("workspace/output") / out.artifact_name,
                    Path(out.artifact_name),
                ]:
                    if candidate.exists():
                        return candidate.read_text(encoding="utf-8")

        return None

    def _build_schema_summary(
        self,
        dataset_name: str,
        receipt: Optional[ExecutionReceipt],
        stages: List[Dict[str, Any]],
    ) -> str:
        """Constructs schema summary with column types and sample values."""
        lines = [f"Target Dataset: {dataset_name}"]

        # Try dataset registry first
        df = dataset_registry.get(dataset_name)
        if df is not None and not df.empty:
            lines.append(f"Dimensions: {len(df)} rows x {len(df.columns)} columns")
            lines.append("Columns & Data Types:")
            for col in df.columns:
                dtype = str(df[col].dtype)
                non_null = int(df[col].count())
                samples = df[col].dropna().head(3).tolist()
                lines.append(f"  - `{col}` ({dtype}, non-null: {non_null}/{len(df)}): samples={samples}")
            return "\n".join(lines)

        # Extract from eda stage if available
        for st in stages:
            if st.get("tool") == "eda_data":
                data = st.get("data") or {}
                cols = data.get("columns") or data.get("column_profiles") or {}
                if cols and isinstance(cols, dict):
                    lines.append(f"Columns & Statistical Profiles (from exploratory data analysis):")
                    for col_name, prof in cols.items():
                        dtype = prof.get("dtype") if isinstance(prof, dict) else "unknown"
                        samples = prof.get("sample_values") if isinstance(prof, dict) else []
                        lines.append(f"  - `{col_name}` ({dtype}): samples={samples}")
                    return "\n".join(lines)

        # Fallback to schema snapshot in receipt
        if receipt and receipt.schema_snapshot and receipt.schema_snapshot.columns:
            total_rows = receipt.inputs[0].row_count if receipt.inputs else "N/A"
            total_cols = len(receipt.schema_snapshot.columns)
            lines.append(f"Dimensions: {total_rows} rows x {total_cols} columns")
            lines.append("Columns:")
            for col, dtype in receipt.schema_snapshot.columns.items():
                nc = (receipt.schema_snapshot.null_counts or {}).get(col, 0)
                lines.append(f"  - `{col}` ({dtype}, nulls={nc})")
            return "\n".join(lines)

        lines.append("Columns: [Schema dynamically discovered during investigation execution]")
        return "\n".join(lines)

    def _build_user_message(self, query: str, schema_summary: str) -> str:
        """Assembles natural language user query and schema context."""
        return (
            f"### Dataset Schema & Context\n"
            f"{schema_summary}\n\n"
            f"### Investigation Query\n"
            f"{query.strip()}"
        )

    def _build_assistant_response(
        self,
        dag_stages: List[Dict[str, Any]],
        report_markdown: str,
    ) -> str:
        """Assembles complete multi-stage DAG, tool arguments, statistical interpretations, and report."""
        lines = ["### 1. Multi-Stage Investigation DAG & Tool Arguments\n"]
        for i, stage in enumerate(dag_stages, 1):
            tool = stage.get("tool") or stage.get("tool_name") or "unknown_tool"
            args = stage.get("arguments") or {}
            lines.append(f"{i}. **Tool**: `{tool}`\n   - Arguments: `{json.dumps(args, ensure_ascii=False)}`")

        lines.append("\n### 2. Intermediate Statistical Interpretations & Findings\n")
        for i, stage in enumerate(dag_stages, 1):
            tool = stage.get("tool") or stage.get("tool_name") or "unknown_tool"
            status = stage.get("status") or "SUCCEEDED"
            summary = stage.get("summary") or "Stage completed successfully."
            lines.append(f"- **Step {i} (`{tool}`)** [{status}]: {summary}")

        lines.append("\n### 3. Executive Decision Report\n")
        lines.append(report_markdown.strip())
        return "\n".join(lines)

    @staticmethod
    def _safe_json_decode(value: Any) -> Dict[str, Any]:
        """Safely decode JSON string or return dictionary."""
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            try:
                decoded = json.loads(value)
                return decoded if isinstance(decoded, dict) else {}
            except Exception:
                return {}
        return {}
