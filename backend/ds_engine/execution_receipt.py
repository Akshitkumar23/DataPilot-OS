"""
DataPilot OS — Immutable Cryptographic Execution Receipt Engine.
Pillar 1: Verifiable Execution Receipts & Provenance.

Generates signed, tamper-evident cryptographic execution receipts (.receipt.json)
and standalone offline-compliant HTML audit badges for every data operation.
Captures SHA-256 fingerprints of datasets, schema snapshots, exact AST/code records,
Bessel-corrected statistical verification metrics, leak guard validations, model parameters,
and output artifact digests. Secures every receipt with HMAC-SHA256.
"""

import ast
import hashlib
import hmac
import html
import json
import logging
import os
import secrets
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from backend.ds_engine.dataset_profiler import DatasetProfiler

logger = logging.getLogger(__name__)

# Persistent machine-local fallback secret key for air-gapped node environments
_SIGNING_KEY_LOCK = threading.Lock()
_RUNTIME_SECRET_KEY: Optional[str] = None


def get_default_signing_key() -> str:
    """Retrieve configured signing key or persist a machine-local key in .datapilot/.signing_key."""
    env_key = os.getenv("DATAPILOT_SIGNING_KEY", "").strip()
    if env_key:
        return env_key

    global _RUNTIME_SECRET_KEY
    with _SIGNING_KEY_LOCK:
        key_path = os.path.join(os.getcwd(), ".datapilot", ".signing_key")
        if os.path.isfile(key_path):
            try:
                with open(key_path, "r", encoding="utf-8") as f:
                    stored_key = f.read().strip()
                if stored_key:
                    _RUNTIME_SECRET_KEY = stored_key
                    return stored_key
            except OSError as exc:
                logger.warning("Failed to read persisted signing key at %s: %s", key_path, exc)

        generated = _RUNTIME_SECRET_KEY or secrets.token_hex(32)
        try:
            os.makedirs(os.path.dirname(key_path), exist_ok=True)
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(fd, generated.encode("utf-8"))
            finally:
                os.close(fd)
            _RUNTIME_SECRET_KEY = generated
            return generated
        except FileExistsError:
            with open(key_path, "r", encoding="utf-8") as f:
                stored_key = f.read().strip()
            if stored_key:
                _RUNTIME_SECRET_KEY = stored_key
                return stored_key
        except OSError as exc:
            logger.warning("Failed to persist signing key at %s: %s", key_path, exc)

        _RUNTIME_SECRET_KEY = generated
        return generated


def compute_ast_hash(code: str, execution_type: str = "PYTHON") -> str:
    """
    Computes a deterministic SHA-256 hash of normalized code.
    For Python code, normalizes AST nodes. For SQL/Pipeline, normalizes whitespace.
    """
    if not code:
        return hashlib.sha256(b"").hexdigest()

    if execution_type.upper() == "PYTHON":
        try:
            parsed = ast.parse(code)
            normalized = ast.dump(parsed, annotate_fields=True, include_attributes=False)
            return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        except SyntaxError:
            pass

    # Normalized whitespace fallback
    normalized = " ".join(code.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class DatasetFingerprint(BaseModel):
    """Cryptographic fingerprint and dimension summary of a dataset."""
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    dataset_name: str
    sha256_hash: str
    row_count: int
    column_count: int

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        dataset_id: str = "dataset_primary",
        dataset_name: str = "dataset"
    ) -> "DatasetFingerprint":
        """Compute fingerprint dynamically from a pandas DataFrame."""
        h = DatasetProfiler.compute_hash(df, dataset_name=dataset_name)
        return cls(
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            sha256_hash=h,
            row_count=len(df),
            column_count=len(df.columns),
        )


class SchemaSnapshot(BaseModel):
    """Schema snapshot mapping column names to dtypes and null counts."""
    model_config = ConfigDict(extra="forbid")

    columns: Dict[str, str] = Field(default_factory=dict)
    null_counts: Dict[str, int] = Field(default_factory=dict)
    schema_hash: str = ""

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "SchemaSnapshot":
        """Build schema snapshot dynamically from DataFrame columns and dtypes."""
        columns = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
        null_counts = {str(col): int(df[col].isnull().sum()) for col in df.columns}
        canonical_schema = json.dumps(
            {"columns": columns, "null_counts": null_counts},
            sort_keys=True,
            separators=(",", ":")
        )
        schema_hash = hashlib.sha256(canonical_schema.encode("utf-8")).hexdigest()
        return cls(
            columns=columns,
            null_counts=null_counts,
            schema_hash=schema_hash,
        )


class CodeExecutionRecord(BaseModel):
    """Record of executed code, its AST hash, execution type, and runtime parameters."""
    model_config = ConfigDict(extra="forbid")

    execution_type: str = "PYTHON"  # "PYTHON" | "SQL" | "PIPELINE"
    raw_code: str
    ast_hash: str
    parameters: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_code(
        cls,
        raw_code: str,
        execution_type: str = "PYTHON",
        parameters: Optional[Dict[str, Any]] = None
    ) -> "CodeExecutionRecord":
        ast_hash = compute_ast_hash(raw_code, execution_type)
        return cls(
            execution_type=execution_type,
            raw_code=raw_code,
            ast_hash=ast_hash,
            parameters=parameters or {},
        )


class VerificationChecks(BaseModel):
    """
    Mathematical and pipeline integrity checks performed during execution.
    Documents Bessel correction (ddof=1), Leak Guard isolation, and Tukey fences.
    """
    model_config = ConfigDict(extra="forbid")

    bessel_ddof_checked: bool = False
    leak_guard_validated: bool = False
    tukey_fences_applied: bool = False
    custom_checks: Dict[str, Any] = Field(default_factory=dict)


class ModelTrackingRecord(BaseModel):
    """Audit record of model, prompt template, prompt hash, and parameters."""
    model_config = ConfigDict(extra="forbid")

    model_id: str = "embedded_engine"
    provider: str = "local"
    prompt_hash: Optional[str] = None
    prompt_template: Optional[str] = None
    temperature: Optional[float] = None


class ArtifactFingerprint(BaseModel):
    """Cryptographic digest of generated output artifacts."""
    model_config = ConfigDict(extra="forbid")

    artifact_name: str
    artifact_type: str  # "DATAFRAME" | "MODEL" | "CHART" | "REPORT" | "METRIC_TABLE"
    sha256_hash: str
    shape_or_size: Optional[str] = None

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        artifact_name: str = "output_df",
        artifact_type: str = "DATAFRAME"
    ) -> "ArtifactFingerprint":
        h = DatasetProfiler.compute_hash(df, dataset_name=artifact_name)
        shape_str = f"({len(df)} rows, {len(df.columns)} cols)"
        return cls(
            artifact_name=artifact_name,
            artifact_type=artifact_type,
            sha256_hash=h,
            shape_or_size=shape_str,
        )


class ReceiptVerificationResult(BaseModel):
    """Result of HMAC signature and payload integrity verification."""
    model_config = ConfigDict(extra="forbid")

    valid: bool
    tampered: bool
    reason: Optional[str] = None
    checks_passed: Dict[str, bool] = Field(default_factory=dict)


class ExecutionReceipt(BaseModel):
    """
    Immutable signed cryptographic execution receipt.
    Guarantees deterministic auditability for DataPilot OS.
    """
    model_config = ConfigDict(extra="forbid")

    receipt_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    task_name: str
    capability: str  # "CLEAN" | "TRANSFORM" | "EDA" | "ML" | "TIMESERIES" | "SQL" | "REPORTS"
    status: str = "SUCCESS"  # "SUCCESS" | "FAILED"
    inputs: List[DatasetFingerprint] = Field(default_factory=list)
    schema_snapshot: SchemaSnapshot
    code_record: CodeExecutionRecord
    verification_checks: VerificationChecks = Field(default_factory=VerificationChecks)
    model_tracking: ModelTrackingRecord = Field(default_factory=ModelTrackingRecord)
    outputs: List[ArtifactFingerprint] = Field(default_factory=list)
    payload_hash: str = ""
    signature: str = ""
    signing_key_id: str = "datapilot-hmac-v1"

    def to_receipt_json(self, indent: int = 2) -> str:
        """Serializes receipt into human-auditable canonical JSON format."""
        return json.dumps(self.model_dump(), indent=indent, default=str)

    @classmethod
    def from_receipt_json(cls, json_str: str) -> "ExecutionReceipt":
        """Deserializes and validates JSON string into an ExecutionReceipt instance."""
        data = json.loads(json_str)
        return cls(**data)


class ReceiptSigner:
    """Cryptographic signing and verification engine for Execution Receipts."""

    @staticmethod
    def compute_payload_hash(receipt_dict: Dict[str, Any]) -> str:
        """
        Computes SHA-256 digest of canonical serialized receipt content,
        strictly omitting signature and payload_hash.
        """
        payload_copy = {k: v for k, v in receipt_dict.items() if k not in ("signature", "payload_hash")}
        canonical_json = json.dumps(
            payload_copy,
            sort_keys=True,
            separators=(",", ":"),
            default=str
        )
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    @classmethod
    def sign_receipt(
        cls,
        receipt: ExecutionReceipt,
        secret_key: Optional[str] = None,
        signing_key_id: Optional[str] = None
    ) -> ExecutionReceipt:
        """Signs receipt with HMAC-SHA256 and populates payload_hash and signature."""
        key = secret_key or get_default_signing_key()
        receipt_dict = receipt.model_dump()
        payload_hash = cls.compute_payload_hash(receipt_dict)

        sig = hmac.new(
            key.encode("utf-8"),
            payload_hash.encode("utf-8"),
            hashlib.sha256
        ).hexdigest()

        # Update receipt in-place / copy with signature
        receipt.payload_hash = payload_hash
        receipt.signature = sig
        if signing_key_id:
            receipt.signing_key_id = signing_key_id
        return receipt

    @classmethod
    def verify_signature(
        cls,
        receipt: ExecutionReceipt,
        secret_key: Optional[str] = None
    ) -> ReceiptVerificationResult:
        """
        Verifies cryptographic integrity and HMAC signature of receipt.
        Detects any tampering in inputs, schema, code, verification checks, or outputs.
        """
        key = secret_key or get_default_signing_key()
        checks: Dict[str, bool] = {}

        if not receipt.signature or not receipt.payload_hash:
            return ReceiptVerificationResult(
                valid=False,
                tampered=True,
                reason="Missing signature or payload hash",
                checks_passed={"has_signature": False}
            )

        checks["has_signature"] = True

        # Check 1: Recompute payload hash from receipt contents
        receipt_dict = receipt.model_dump()
        expected_payload_hash = cls.compute_payload_hash(receipt_dict)
        payload_match = hmac.compare_digest(expected_payload_hash, receipt.payload_hash)
        checks["payload_hash_match"] = payload_match

        if not payload_match:
            return ReceiptVerificationResult(
                valid=False,
                tampered=True,
                reason=f"Payload hash mismatch (expected {expected_payload_hash[:12]}..., got {receipt.payload_hash[:12]}...)",
                checks_passed=checks
            )

        # Check 2: Verify HMAC-SHA256 signature
        expected_signature = hmac.new(
            key.encode("utf-8"),
            receipt.payload_hash.encode("utf-8"),
            hashlib.sha256
        ).hexdigest()
        signature_match = hmac.compare_digest(expected_signature, receipt.signature)
        checks["signature_match"] = signature_match

        if not signature_match:
            return ReceiptVerificationResult(
                valid=False,
                tampered=True,
                reason="HMAC-SHA256 signature verification failed (invalid key or tampered signature)",
                checks_passed=checks
            )

        # Check 3: Check status validity
        status_valid = receipt.status in ("SUCCESS", "FAILED")
        checks["status_valid"] = status_valid

        return ReceiptVerificationResult(
            valid=status_valid,
            tampered=False,
            reason=None if status_valid else "Invalid receipt status",
            checks_passed=checks
        )


def verify_receipt(
    receipt: ExecutionReceipt,
    secret_key: Optional[str] = None
) -> ReceiptVerificationResult:
    """Convenience functional wrapper around ReceiptSigner.verify_signature."""
    return ReceiptSigner.verify_signature(receipt, secret_key=secret_key)


def create_execution_receipt(
    task_name: str,
    capability: str,
    input_df: Optional[pd.DataFrame] = None,
    inputs: Optional[List[DatasetFingerprint]] = None,
    dataset_id: str = "dataset_primary",
    dataset_name: str = "dataset",
    schema_snapshot: Optional[SchemaSnapshot] = None,
    code: str = "",
    code_record: Optional[CodeExecutionRecord] = None,
    execution_type: str = "PYTHON",
    parameters: Optional[Dict[str, Any]] = None,
    verification_checks: Optional[VerificationChecks] = None,
    model_tracking: Optional[ModelTrackingRecord] = None,
    output_df: Optional[pd.DataFrame] = None,
    outputs: Optional[List[ArtifactFingerprint]] = None,
    status: str = "SUCCESS",
    secret_key: Optional[str] = None,
    signing_key_id: Optional[str] = None,
) -> ExecutionReceipt:
    """
    Factory helper that constructs a fully signed ExecutionReceipt
    from runtime data execution context.
    """
    # 1. Inputs
    resolved_inputs: List[DatasetFingerprint] = []
    if inputs is not None:
        resolved_inputs = list(inputs)
    elif input_df is not None:
        resolved_inputs = [DatasetFingerprint.from_dataframe(input_df, dataset_id, dataset_name)]

    # 2. Schema Snapshot
    if schema_snapshot is not None:
        resolved_schema = schema_snapshot
    elif input_df is not None:
        resolved_schema = SchemaSnapshot.from_dataframe(input_df)
    elif output_df is not None:
        resolved_schema = SchemaSnapshot.from_dataframe(output_df)
    else:
        resolved_schema = SchemaSnapshot(columns={}, null_counts={}, schema_hash=hashlib.sha256(b"{}").hexdigest())

    # 3. Code Record
    if code_record is not None:
        resolved_code = code_record
    else:
        resolved_code = CodeExecutionRecord.from_code(
            raw_code=code,
            execution_type=execution_type,
            parameters=parameters or {}
        )

    # 4. Verification checks & Model tracking
    resolved_checks = verification_checks or VerificationChecks()
    resolved_model = model_tracking or ModelTrackingRecord()

    # 5. Outputs
    resolved_outputs: List[ArtifactFingerprint] = []
    if outputs is not None:
        resolved_outputs = list(outputs)
    elif output_df is not None:
        resolved_outputs = [ArtifactFingerprint.from_dataframe(output_df, "output_dataframe", "DATAFRAME")]

    # 6. Instantiate receipt
    receipt = ExecutionReceipt(
        task_name=task_name,
        capability=capability,
        status=status,
        inputs=resolved_inputs,
        schema_snapshot=resolved_schema,
        code_record=resolved_code,
        verification_checks=resolved_checks,
        model_tracking=resolved_model,
        outputs=resolved_outputs,
        signing_key_id=signing_key_id or "datapilot-hmac-v1",
    )

    # 7. Sign and return
    return ReceiptSigner.sign_receipt(receipt, secret_key=secret_key, signing_key_id=signing_key_id)


class ReceiptHTMLExporter:
    """
    Renders standalone, 100% offline-compliant HTML audit badges
    with embedded CSS, SVG cryptographic seals, and high-contrast dark workstation styling.
    """

    @classmethod
    def render_badge(cls, receipt: ExecutionReceipt, verified: bool = True) -> str:
        """
        Generates a self-contained, air-gapped HTML document representing
        the verified execution receipt. Zero external dependencies.
        """
        task_name = html.escape(receipt.task_name)
        capability = html.escape(receipt.capability)
        receipt_id = html.escape(receipt.receipt_id)
        timestamp = html.escape(receipt.timestamp)
        payload_hash = html.escape(receipt.payload_hash)
        signature = html.escape(receipt.signature)
        signing_key_id = html.escape(receipt.signing_key_id)
        raw_code = html.escape(receipt.code_record.raw_code)
        exec_type = html.escape(receipt.code_record.execution_type)
        ast_hash = html.escape(receipt.code_record.ast_hash)
        schema_hash = html.escape(receipt.schema_snapshot.schema_hash)
        provider = html.escape(receipt.model_tracking.provider)
        model_id = html.escape(receipt.model_tracking.model_id)
        prompt_hash = html.escape(receipt.model_tracking.prompt_hash or "N/A (Deterministic Native Execution)")

        # Inputs rows
        inputs_html = ""
        for inp in receipt.inputs:
            inputs_html += f"""
            <div class="row-item">
              <div class="row-label">{html.escape(inp.dataset_name)} <span class="dim">({html.escape(inp.dataset_id)})</span></div>
              <div class="row-dim">{inp.row_count:,} rows &times; {inp.column_count} cols</div>
              <div class="mono hash">{html.escape(inp.sha256_hash)}</div>
            </div>
            """
        if not inputs_html:
            inputs_html = '<div class="row-item dim">No input datasets recorded</div>'

        cols_summary = f"{len(receipt.schema_snapshot.columns)} columns tracked"
        cols_tags_html = "".join(
            f'<span class="tag">{html.escape(c)}: {html.escape(str(dtype))}</span>'
            for c, dtype in receipt.schema_snapshot.columns.items()
        )

        # Outputs rows
        outputs_html = ""
        for out in receipt.outputs:
            outputs_html += f"""
            <div class="row-item">
              <div class="row-label">{html.escape(out.artifact_name)} <span class="tag">{html.escape(out.artifact_type)}</span></div>
              <div class="row-dim">{html.escape(out.shape_or_size or "")}</div>
              <div class="mono hash">{html.escape(out.sha256_hash)}</div>
            </div>
            """
        if not outputs_html:
            outputs_html = '<div class="row-item dim">No output artifacts recorded</div>'

        # Math checks
        bessel_status = "VERIFIED (ddof=1)" if receipt.verification_checks.bessel_ddof_checked else "UNVERIFIED"
        leak_status = "VALIDATED (ISOLATED)" if receipt.verification_checks.leak_guard_validated else "NOT VALIDATED"
        tukey_status = "APPLIED [Q1-1.5*IQR, Q3+1.5*IQR]" if receipt.verification_checks.tukey_fences_applied else "NOT APPLIED"

        verification_badge_class = "badge-verified" if verified and receipt.status == "SUCCESS" else "badge-tampered"
        verification_text = "CRYPTOGRAPHICALLY VERIFIED" if verified and receipt.status == "SUCCESS" else "VERIFICATION FAILED / TAMPERED"

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DataPilot OS — Verified Execution Receipt {receipt_id[:8]}</title>
<style>
  :root {{
    --bg-canvas: #090d16;
    --bg-card: #0f172a;
    --bg-card-alt: #162032;
    --border: #1e293b;
    --border-highlight: #334155;
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
    --text-dim: #64748b;
    --accent-emerald: #22c55e;
    --accent-cyan: #06b6d4;
    --accent-red: #ef4444;
    --accent-amber: #f59e0b;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    --font-sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background-color: var(--bg-canvas);
    color: var(--text-primary);
    font-family: var(--font-sans);
    line-height: 1.5;
    padding: 32px 16px;
    display: flex;
    justify-content: center;
  }}

  .receipt-container {{
    max-width: 900px;
    width: 100%;
    background-color: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
  }}

  /* Top Header */
  .receipt-header {{
    background: linear-gradient(180deg, #131d31 0%, var(--bg-card) 100%);
    border-bottom: 1px solid var(--border);
    padding: 24px 28px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
  }}

  .brand-group {{
    display: flex;
    align-items: center;
    gap: 14px;
  }}

  .shield-icon {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 44px;
    height: 44px;
    border-radius: 10px;
    background: rgba(34, 197, 94, 0.1);
    border: 1px solid rgba(34, 197, 94, 0.3);
    color: var(--accent-emerald);
  }}

  .brand-text h1 {{
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.01em;
  }}

  .brand-text .subtitle {{
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin-top: 2px;
  }}

  .status-badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 14px;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }}

  .badge-verified {{
    background: rgba(34, 197, 94, 0.15);
    color: var(--accent-emerald);
    border: 1px solid rgba(34, 197, 94, 0.4);
  }}

  .badge-tampered {{
    background: rgba(239, 68, 68, 0.15);
    color: var(--accent-red);
    border: 1px solid rgba(239, 68, 68, 0.4);
  }}

  /* Meta Subheader */
  .meta-bar {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 16px;
    padding: 18px 28px;
    background-color: var(--bg-card-alt);
    border-bottom: 1px solid var(--border);
    font-size: 0.82rem;
  }}

  .meta-item .meta-label {{
    color: var(--text-dim);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 2px;
  }}

  .meta-item .meta-val {{
    font-weight: 600;
    color: var(--text-primary);
  }}

  /* Content Grid */
  .audit-grid {{
    padding: 24px 28px;
    display: grid;
    grid-template-columns: 1fr;
    gap: 20px;
  }}

  .audit-section {{
    background: var(--bg-canvas);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 20px;
  }}

  .section-title {{
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}

  .row-item {{
    padding: 8px 0;
    border-bottom: 1px solid var(--border);
    font-size: 0.85rem;
  }}
  .row-item:last-child {{ border-bottom: none; }}

  .row-label {{
    font-weight: 600;
    color: var(--text-primary);
  }}

  .row-dim {{
    font-size: 0.78rem;
    color: var(--text-dim);
    margin-top: 2px;
  }}

  .mono {{
    font-family: var(--font-mono);
  }}

  .hash {{
    font-size: 0.75rem;
    color: var(--accent-cyan);
    word-break: break-all;
    background: rgba(6, 182, 212, 0.06);
    padding: 2px 6px;
    border-radius: 4px;
    display: inline-block;
    margin-top: 4px;
  }}

  .sig {{
    font-size: 0.75rem;
    color: var(--accent-emerald);
    word-break: break-all;
    background: rgba(34, 197, 94, 0.08);
    padding: 4px 8px;
    border-radius: 4px;
    display: block;
    margin-top: 6px;
  }}

  /* Math matrix */
  .matrix-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
  }}

  .matrix-box {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 14px;
  }}

  .matrix-label {{
    font-size: 0.75rem;
    color: var(--text-dim);
    margin-bottom: 4px;
  }}

  .matrix-val {{
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--accent-emerald);
    display: flex;
    align-items: center;
    gap: 6px;
  }}

  /* Collapsible code */
  details summary {{
    cursor: pointer;
    font-size: 0.82rem;
    color: var(--accent-cyan);
    user-select: none;
    padding: 4px 0;
  }}

  pre {{
    background: #05080e;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px;
    overflow-x: auto;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: #e2e8f0;
    margin-top: 8px;
    line-height: 1.4;
  }}

  .tag {{
    font-size: 0.65rem;
    font-weight: 700;
    background: #1e293b;
    color: #94a3b8;
    padding: 2px 6px;
    border-radius: 4px;
    margin-left: 6px;
    text-transform: uppercase;
  }}

  .dim {{
    color: var(--text-dim);
  }}

  /* Cryptographic Seal */
  .seal-footer {{
    background: var(--bg-card-alt);
    border-top: 1px solid var(--border);
    padding: 20px 28px;
    font-size: 0.82rem;
  }}

  .seal-title {{
    font-weight: 700;
    font-size: 0.85rem;
    color: var(--text-primary);
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
  }}

  .seal-desc {{
    font-size: 0.75rem;
    color: var(--text-dim);
    line-height: 1.4;
    margin-top: 8px;
  }}

  /* Print Optimization */
  @media print {{
    body {{
      background: #ffffff !important;
      color: #000000 !important;
      padding: 0;
    }}
    .receipt-container {{
      max-width: 100% !important;
      border: 1px solid #94a3b8 !important;
      box-shadow: none !important;
      background: #ffffff !important;
    }}
    .receipt-header, .meta-bar, .seal-footer {{
      background: #f8fafc !important;
      color: #000000 !important;
      border-color: #cbd5e1 !important;
    }}
    .brand-text h1, .brand-text .subtitle, .meta-val, .row-label {{
      color: #000000 !important;
    }}
    .audit-section, .matrix-box, pre {{
      background: #f8fafc !important;
      border-color: #cbd5e1 !important;
      color: #000000 !important;
    }}
    .hash, .sig {{
      background: #e2e8f0 !important;
      color: #0f172a !important;
    }}
    .badge-verified {{
      background: #dcfce7 !important;
      color: #15803d !important;
      border-color: #86efac !important;
    }}
  }}
</style>
</head>
<body>
<div class="receipt-container">
  <!-- Header -->
  <header class="receipt-header">
    <div class="brand-group">
      <div class="shield-icon">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
          <path d="m9 12 2 2 4-4"/>
        </svg>
      </div>
      <div class="brand-text">
        <h1>DataPilot OS — Verified Execution Receipt</h1>
        <div class="subtitle">Deterministic Mathematical &amp; Cryptographic Provenance Audit</div>
      </div>
    </div>
    <div class="status-badge {verification_badge_class}">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="20 6 9 17 4 12"/>
      </svg>
      {verification_text}
    </div>
  </header>

  <!-- Meta Bar -->
  <div class="meta-bar">
    <div class="meta-item">
      <div class="meta-label">Receipt ID</div>
      <div class="meta-val mono">{receipt_id[:13]}...</div>
    </div>
    <div class="meta-item">
      <div class="meta-label">Task &amp; Capability</div>
      <div class="meta-val">{task_name} <span class="tag">{capability}</span></div>
    </div>
    <div class="meta-item">
      <div class="meta-label">Timestamp (UTC)</div>
      <div class="meta-val mono">{timestamp}</div>
    </div>
    <div class="meta-item">
      <div class="meta-label">Key Authority</div>
      <div class="meta-val mono">{signing_key_id}</div>
    </div>
  </div>

  <!-- Audit Grid -->
  <main class="audit-grid">
    <!-- Input Datasets -->
    <section class="audit-section">
      <div class="section-title">
        <span>1. Input Dataset Provenance</span>
        <span class="dim">{len(receipt.inputs)} datasets</span>
      </div>
      {inputs_html}
    </section>

    <!-- Schema Snapshot -->
    <section class="audit-section">
      <div class="section-title">
        <span>2. Schema Snapshot &amp; Null Ledger</span>
        <span class="dim">{cols_summary}</span>
      </div>
      <div class="row-item">
        <div class="row-label">Schema Digest</div>
        <div class="mono hash">{schema_hash}</div>
      </div>
      <div class="row-item">
        <div class="row-label">Tracked Columns &amp; Data Types</div>
        <div style="margin-top: 6px; display: flex; flex-wrap: wrap; gap: 4px;">{cols_tags_html}</div>
      </div>
    </section>

    <!-- Executed Code & AST -->
    <section class="audit-section">
      <div class="section-title">
        <span>3. Deterministic Code &amp; AST Digest</span>
        <span class="tag">{exec_type}</span>
      </div>
      <div class="row-item">
        <div class="row-label">AST SHA-256 Digest</div>
        <div class="mono hash">{ast_hash}</div>
      </div>
      <details>
        <summary>View Executed Code Record</summary>
        <pre><code>{raw_code}</code></pre>
      </details>
    </section>

    <!-- Mathematical Verification Matrix -->
    <section class="audit-section">
      <div class="section-title">
        <span>4. Mathematical Verification Matrix</span>
        <span class="tag">Zero-Hallucination</span>
      </div>
      <div class="matrix-grid">
        <div class="matrix-box">
          <div class="matrix-label">Bessel Sample Correction</div>
          <div class="matrix-val">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
            {bessel_status}
          </div>
        </div>
        <div class="matrix-box">
          <div class="matrix-label">Leak Guard Isolation</div>
          <div class="matrix-val">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
            {leak_status}
          </div>
        </div>
        <div class="matrix-box">
          <div class="matrix-label">Tukey Fence Outlier Bounds</div>
          <div class="matrix-val">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
            {tukey_status}
          </div>
        </div>
      </div>
    </section>

    <!-- Model & Semantic Tracking -->
    <section class="audit-section">
      <div class="section-title">
        <span>5. Model &amp; Prompt Governance</span>
        <span class="dim">{provider} / {model_id}</span>
      </div>
      <div class="row-item">
        <div class="row-label">Prompt SHA-256 Digest</div>
        <div class="mono hash">{prompt_hash}</div>
      </div>
    </section>

    <!-- Output Artifacts -->
    <section class="audit-section">
      <div class="section-title">
        <span>6. Output Artifacts &amp; Generated Digests</span>
        <span class="dim">{len(receipt.outputs)} artifacts</span>
      </div>
      {outputs_html}
    </section>
  </main>

  <!-- Cryptographic Seal Footer -->
  <footer class="seal-footer">
    <div class="seal-title">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--accent-emerald)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <rect x="3" y="11" width="18" height="11" rx="2" ry="2"/>
        <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
      </svg>
      Air-Gapped HMAC-SHA256 Cryptographic Seal
    </div>
    <div class="row-item">
      <div class="row-label">Canonical Payload Digest:</div>
      <div class="mono hash">{payload_hash}</div>
    </div>
    <div class="row-item">
      <div class="row-label">HMAC-SHA256 Digital Signature:</div>
      <div class="mono sig">{signature}</div>
    </div>
    <p class="seal-desc">
      This execution receipt provides an offline-verifiable, mathematically deterministic audit trail.
      Any modification to the input datasets, runtime schema, executed code, parameters, or output digests
      invalidates the HMAC signature. Fully air-gapped; requires zero phone-home network verification.
    </p>
  </footer>
</div>
</body>
</html>"""

    @classmethod
    def render_badge_demo(cls) -> str:
        """Constructs a demo receipt and returns rendered verified HTML badge."""
        sample_df = pd.DataFrame({
            "record_id": [101, 102, 103, 104, 105],
            "metric_value": [12.4, 15.8, 14.2, 18.9, 13.5],
            "category": ["Alpha", "Beta", "Alpha", "Gamma", "Beta"]
        })
        receipt = create_execution_receipt(
            task_name="Demo Statistical Normalization & Outlier Audit",
            capability="TRANSFORM",
            input_df=sample_df,
            dataset_name="enterprise_telemetry_sample",
            code="df['z_score'] = (df['metric_value'] - df['metric_value'].mean()) / df['metric_value'].std(ddof=1)\ndf_clean = df[abs(df['z_score']) <= 3.0]",
            execution_type="PYTHON",
            parameters={"threshold": 3.0, "ddof": 1},
            verification_checks=VerificationChecks(
                bessel_ddof_checked=True,
                leak_guard_validated=True,
                tukey_fences_applied=True,
                custom_checks={"iqr_multiplier": 1.5}
            ),
            output_df=sample_df,
            status="SUCCESS"
        )
        return cls.render_badge(receipt, verified=True)


class ReceiptRepository:
    """Thread-safe in-memory and local disk storage for ExecutionReceipt instances."""

    def __init__(self, storage_dir: Optional[str] = None):
        self._lock = threading.Lock()
        self._receipts: Dict[str, ExecutionReceipt] = {}
        self._ordered_ids: List[str] = []
        self._storage_dir = storage_dir or os.path.join(os.getcwd(), ".datapilot", "receipts")
        self._init_storage()

    def _init_storage(self) -> None:
        try:
            os.makedirs(self._storage_dir, exist_ok=True)
        except Exception as e:
            logger.debug(f"Could not initialize disk storage dir {self._storage_dir}: {e}")

    def save_receipt(self, receipt: ExecutionReceipt) -> None:
        """Stores a receipt in memory and persists to disk cache."""
        with self._lock:
            self._receipts[receipt.receipt_id] = receipt
            if receipt.receipt_id in self._ordered_ids:
                self._ordered_ids.remove(receipt.receipt_id)
            self._ordered_ids.insert(0, receipt.receipt_id)

            # Persist to disk cache
            try:
                os.makedirs(self._storage_dir, exist_ok=True)
                file_path = os.path.join(self._storage_dir, f"{receipt.receipt_id}.receipt.json")
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(receipt.to_receipt_json())
            except Exception as e:
                logger.debug(f"Failed to persist receipt {receipt.receipt_id} to disk: {e}")

    def get_receipt(self, receipt_id: str) -> Optional[ExecutionReceipt]:
        """Retrieves receipt by ID from memory or disk cache."""
        with self._lock:
            if receipt_id in self._receipts:
                return self._receipts[receipt_id]
            # Try loading from disk
            try:
                file_path = os.path.join(self._storage_dir, f"{receipt_id}.receipt.json")
                if os.path.exists(file_path):
                    with open(file_path, "r", encoding="utf-8") as f:
                        receipt = ExecutionReceipt.from_receipt_json(f.read())
                        self._receipts[receipt.receipt_id] = receipt
                        if receipt.receipt_id not in self._ordered_ids:
                            self._ordered_ids.append(receipt.receipt_id)
                        return receipt
            except Exception as e:
                logger.debug(f"Failed to read receipt {receipt_id} from disk: {e}")
            return None

    # Canonical alias for dict-like or repository retrieval
    get = get_receipt

    def get_latest(self, dataset_id: Optional[str] = None) -> Optional[ExecutionReceipt]:
        """Retrieves latest receipt, optionally filtered by dataset ID."""
        with self._lock:
            for rid in self._ordered_ids:
                r = self._receipts.get(rid)
                if not r:
                    continue
                if not dataset_id:
                    return r
                if any(inp.dataset_id == dataset_id for inp in r.inputs):
                    return r
            return None

    # Canonical alias for dict-like or repository retrieval
    get = get_receipt

    def list_receipts(self, dataset_id: Optional[str] = None, limit: int = 50) -> List[ExecutionReceipt]:
        """Returns list of recent receipts, newest first, optionally filtered by dataset ID."""
        with self._lock:
            results: List[ExecutionReceipt] = []
            for rid in self._ordered_ids:
                r = self._receipts.get(rid)
                if not r:
                    continue
                if dataset_id and not any(inp.dataset_id == dataset_id for inp in r.inputs):
                    continue
                results.append(r)
                if len(results) >= limit:
                    break
            return results

    def clear(self) -> None:
        """Clears memory state for clean test fixtures."""
        with self._lock:
            self._receipts.clear()
            self._ordered_ids.clear()


# Global singleton repository
receipt_repo = ReceiptRepository()


def emit_studio_receipt(
    task_name: str,
    capability: str,
    dataset_id: str = "dataset_primary",
    dataset_name: str = "dataset",
    df_before: Optional[pd.DataFrame] = None,
    df_after: Optional[pd.DataFrame] = None,
    code: str = "",
    execution_type: str = "PYTHON",
    parameters: Optional[Dict[str, Any]] = None,
    verification_checks: Optional[Union[VerificationChecks, Dict[str, Any]]] = None,
    model_info: Optional[Union[ModelTrackingRecord, Dict[str, Any]]] = None,
    artifacts: Optional[List[ArtifactFingerprint]] = None,
    status: str = "SUCCESS",
    secret_key: Optional[str] = None,
    signing_key_id: Optional[str] = None,
) -> ExecutionReceipt:
    """
    Constructs, HMAC-signs, and stores an immutable ExecutionReceipt
    into the global receipt_repo for studio operations.
    Safely captures dataset fingerprints, schema snapshots, code, verification checks, and outputs.
    """
    try:
        # Resolve verification checks
        resolved_checks: VerificationChecks
        if isinstance(verification_checks, VerificationChecks):
            resolved_checks = verification_checks
        elif isinstance(verification_checks, dict):
            bessel = verification_checks.get("bessel_ddof_checked", False)
            leak = verification_checks.get("leak_guard_validated", False)
            tukey = verification_checks.get("tukey_fences_applied", False)
            custom = {
                k: v for k, v in verification_checks.items()
                if k not in ("bessel_ddof_checked", "leak_guard_validated", "tukey_fences_applied")
            }
            resolved_checks = VerificationChecks(
                bessel_ddof_checked=bool(bessel),
                leak_guard_validated=bool(leak),
                tukey_fences_applied=bool(tukey),
                custom_checks=custom,
            )
        else:
            resolved_checks = VerificationChecks()

        # Resolve model tracking
        resolved_model: ModelTrackingRecord
        if isinstance(model_info, ModelTrackingRecord):
            resolved_model = model_info
        elif isinstance(model_info, dict):
            resolved_model = ModelTrackingRecord(
                model_id=str(model_info.get("model_id", "embedded_engine")),
                provider=str(model_info.get("provider", "local")),
                prompt_hash=model_info.get("prompt_hash"),
                prompt_template=model_info.get("prompt_template"),
                temperature=model_info.get("temperature"),
            )
        else:
            resolved_model = ModelTrackingRecord()

        # Resolve artifacts
        resolved_outputs: List[ArtifactFingerprint] = []
        if artifacts:
            resolved_outputs.extend(artifacts)
        if df_after is not None and not any(a.artifact_type == "DATAFRAME" for a in resolved_outputs):
            resolved_outputs.append(
                ArtifactFingerprint.from_dataframe(df_after, artifact_name=f"{task_name}_output", artifact_type="DATAFRAME")
            )

        # Create and sign receipt
        receipt = create_execution_receipt(
            task_name=task_name,
            capability=capability,
            input_df=df_before,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            code=code,
            execution_type=execution_type,
            parameters=parameters,
            verification_checks=resolved_checks,
            model_tracking=resolved_model,
            output_df=df_after if not resolved_outputs else None,
            outputs=resolved_outputs if resolved_outputs else None,
            status=status,
            secret_key=secret_key,
            signing_key_id=signing_key_id,
        )

        # Store in repository
        receipt_repo.save_receipt(receipt)
        logger.info(f"Emitted and saved ExecutionReceipt: id={receipt.receipt_id}, task='{task_name}', capability='{capability}'")
        return receipt

    except Exception as exc:
        logger.error(f"Failed to emit studio receipt for task '{task_name}': {exc}", exc_info=True)
        failure_parameters = dict(parameters or {})
        failure_parameters["receipt_error"] = str(exc)
        minimal_receipt = create_execution_receipt(
            task_name=task_name,
            capability=capability,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            code=code or "# Execution receipt generation failed",
            execution_type=execution_type,
            parameters=failure_parameters,
            verification_checks=VerificationChecks(),
            status="FAILED",
            secret_key=secret_key,
            signing_key_id=signing_key_id,
        )
        receipt_repo.save_receipt(minimal_receipt)
        return minimal_receipt

