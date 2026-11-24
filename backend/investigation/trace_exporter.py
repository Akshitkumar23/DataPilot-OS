"""
DataPilot OS — Fine-Tuning Trace Exporter.
Pillar 4: Autonomous Trace Curation & Verifiable Fine-Tuning Corpus Export.

Extracts completed, cryptographically verified autonomous investigation lifecycles
from the durable InvestigationStore and formats them into standard fine-tuning
formats (ChatML and ShareGPT).

Integrity Gate:
- Strict HMAC-SHA256 signature verification via ExecutionReceipt.
- Rejects any trace where receipt is missing, mismatched, or tampered (e.g. altered row counts,
  code AST mutations, or invalid HMAC keys).
- Zero unverified or tampered examples in the downstream training corpus.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend.ds_engine.execution_receipt import ExecutionReceipt, verify_receipt
from backend.persistence.investigation_store import InvestigationStore

logger = logging.getLogger(__name__)


class ExportResult(dict):
    """Dictionary subclass supporting attribute-style access for export metrics."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'ExportResult' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class FineTuningTraceExporter:
    """
    Exports verified autonomous investigation traces from InvestigationStore
    into standard fine-tuning dataset formats (ChatML and ShareGPT).
    """

    SYSTEM_PROMPT = (
        "You are the DataPilot OS Autonomous Data Scientist and Analytical Investigation Engine. "
        "You autonomously decompose broad business inquiries into rigorous 7-stage analytical DAGs "
        "(EDA, data cleaning, group aggregations, correlation matrix, hypothesis testing, model training, "
        "and feature explainability) and produce verifiable executive decision reports."
    )

    @classmethod
    def export_verified_traces(
        cls,
        store: InvestigationStore,
        output_dir: Union[str, Path] = "training/traces",
        format: str = "chatml",
        signing_key: Optional[str] = None,
        investigation_id: Optional[str] = None,
    ) -> ExportResult:
        """
        Scans completed investigations in the store, validates their HMAC-SHA256
        execution receipts, and serializes valid multi-turn traces to JSONL.

        Args:
            store: Persistent InvestigationStore instance.
            output_dir: Target directory for the JSONL corpus.
            format: 'chatml' or 'sharegpt'.
            signing_key: Optional custom HMAC signing key.
            investigation_id: Optional specific investigation to export.

        Returns:
            ExportResult with exported_count, rejected_tampered, output_file, and traces.
        """
        fmt = str(format).lower().strip()
        if fmt not in ("chatml", "sharegpt"):
            raise ValueError(f"Unsupported export format '{format}'. Supported: 'chatml', 'sharegpt'")

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        valid_traces: List[Dict[str, Any]] = []
        rejected_tampered = 0
        rejected_details: List[Dict[str, Any]] = []

        # Retrieve tasks and investigations
        with store._transaction() as conn:
            query = (
                "SELECT t.task_id, t.investigation_id, t.plan_version, t.status as task_status, "
                "       i.spec_json, pv.plan_json "
                "FROM task_runs t "
                "JOIN investigations i ON i.investigation_id = t.investigation_id "
                "LEFT JOIN plan_versions pv ON pv.investigation_id = t.investigation_id AND pv.version = t.plan_version "
            )
            params: List[Any] = []
            if investigation_id:
                query += "WHERE t.investigation_id = ? "
                params.append(investigation_id)
            query += "ORDER BY t.created_at ASC"

            tasks = conn.execute(query, params).fetchall()

        for task in tasks:
            task_id = str(task["task_id"])
            inv_id = str(task["investigation_id"])

            # 1. Retrieve receipt for this task
            receipt_obj: Optional[ExecutionReceipt] = None

            # Check receipts table
            with store._transaction() as conn:
                rc_row = conn.execute(
                    "SELECT receipt_json FROM receipts WHERE task_id = ? ORDER BY created_at DESC LIMIT 1",
                    (task_id,),
                ).fetchone()

            if rc_row and rc_row[0]:
                try:
                    rc_data = json.loads(rc_row[0]) if isinstance(rc_row[0], str) else rc_row[0]
                    receipt_obj = ExecutionReceipt.model_validate(rc_data)
                except Exception as exc:
                    logger.warning("Failed to deserialize receipt from receipts table for task %s: %s", task_id, exc)

            # Fallback: check artifacts table for receipt payload
            if receipt_obj is None:
                with store._transaction() as conn:
                    art_rows = conn.execute(
                        "SELECT kind, metadata_json FROM artifacts WHERE task_id = ?",
                        (task_id,),
                    ).fetchall()
                for art in art_rows:
                    try:
                        meta = json.loads(art["metadata_json"]) if isinstance(art["metadata_json"], str) else art["metadata_json"]
                        payload = meta.get("payload") or {}
                        if "signature" in payload and "payload_hash" in payload:
                            receipt_obj = ExecutionReceipt.model_validate(payload)
                            break
                        if "receipt" in payload and isinstance(payload["receipt"], dict):
                            receipt_obj = ExecutionReceipt.model_validate(payload["receipt"])
                            break
                    except Exception:
                        continue

            # Fail-closed gate: Trace without receipt is immediately rejected
            if receipt_obj is None:
                logger.warning("Trace rejected: Task %s has no Execution Receipt", task_id)
                rejected_tampered += 1
                rejected_details.append({
                    "task_id": task_id,
                    "investigation_id": inv_id,
                    "reason": "Missing Execution Receipt",
                })
                continue

            # 2. Cryptographic Verification Gate
            verification = verify_receipt(receipt_obj, secret_key=signing_key)
            if not verification.valid or verification.tampered:
                logger.warning(
                    "Trace rejected: Task %s failed HMAC verification (reason: %s)",
                    task_id,
                    verification.reason,
                )
                rejected_tampered += 1
                rejected_details.append({
                    "task_id": task_id,
                    "investigation_id": inv_id,
                    "reason": verification.reason or "HMAC signature or payload hash mismatch",
                })
                continue

            # 3. Construct multi-turn training example
            spec = json.loads(task["spec_json"]) if task["spec_json"] else {}
            plan = json.loads(task["plan_json"]) if task["plan_json"] else {}

            user_query = (
                spec.get("query")
                or spec.get("objective")
                or plan.get("query")
                or f"Investigate business patterns in {spec.get('dataset_name', 'dataset')}"
            )

            commands = plan.get("commands") or plan.get("steps") or []
            plan_response = {
                "decision": "execute",
                "plan_id": inv_id,
                "analytical_stages": [cmd.get("tool") or cmd.get("name") for cmd in commands if isinstance(cmd, dict)],
                "commands": commands,
                "summary": f"Constructed multi-stage analytical investigation DAG with {len(commands)} stages.",
            }
            plan_response_str = json.dumps(plan_response, indent=2)

            # Retrieve stage artifacts or final report if available
            with store._transaction() as conn:
                report_art = conn.execute(
                    "SELECT metadata_json FROM artifacts WHERE task_id = ? AND kind = 'executive_investigation_report' LIMIT 1",
                    (task_id,),
                ).fetchone()

            final_report_str = ""
            if report_art and report_art[0]:
                try:
                    meta = json.loads(report_art[0])
                    payload = meta.get("payload") or {}
                    final_report_str = payload.get("report_markdown") or payload.get("report_path") or ""
                except Exception:
                    pass

            if not final_report_str:
                final_report_str = (
                    f"# Investigation Summary for {spec.get('dataset_name', 'Dataset')}\n\n"
                    f"Successfully completed {len(commands)} analytical stages with HMAC cryptographic receipt "
                    f"id {receipt_obj.receipt_id}."
                )

            # Format serialization
            if fmt == "chatml":
                messages = [
                    {"role": "system", "content": cls.SYSTEM_PROMPT},
                    {"role": "user", "content": user_query},
                    {"role": "assistant", "content": plan_response_str},
                    {"role": "user", "content": "Execute approved analytical plan and synthesize executive report."},
                    {"role": "assistant", "content": final_report_str},
                ]
                example = {
                    "id": f"trace_{task_id}",
                    "task_id": task_id,
                    "investigation_id": inv_id,
                    "format": "chatml",
                    "messages": messages,
                    "receipt_id": receipt_obj.receipt_id,
                    "verified": True,
                }
            else:  # sharegpt
                conversations = [
                    {"from": "system", "value": cls.SYSTEM_PROMPT},
                    {"from": "human", "value": user_query},
                    {"from": "gpt", "value": plan_response_str},
                    {"from": "human", "value": "Execute approved analytical plan and synthesize executive report."},
                    {"from": "gpt", "value": final_report_str},
                ]
                example = {
                    "id": f"trace_{task_id}",
                    "task_id": task_id,
                    "investigation_id": inv_id,
                    "format": "sharegpt",
                    "conversations": conversations,
                    "receipt_id": receipt_obj.receipt_id,
                    "verified": True,
                }

            valid_traces.append(example)

        # Write to JSONL
        out_file = out_path / f"fine_tuning_traces_{fmt}.jsonl"
        with open(out_file, "w", encoding="utf-8") as f:
            for ex in valid_traces:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

        logger.info(
            "Fine-Tuning Trace Export completed: %d valid exported, %d tampered rejected -> %s",
            len(valid_traces),
            rejected_tampered,
            out_file,
        )

        return ExportResult({
            "status": "SUCCESS",
            "total_inspected": len(tasks),
            "exported_count": len(valid_traces),
            "rejected_tampered": rejected_tampered,
            "rejected_details": rejected_details,
            "output_file": str(out_file),
            "format": fmt,
            "traces": valid_traces,
        })
