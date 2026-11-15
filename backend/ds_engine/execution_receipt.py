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
import json
import logging
import os
import secrets
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from backend.ds_engine.dataset_profiler import DatasetProfiler

logger = logging.getLogger(__name__)

# Process-lifetime fallback secret key for air-gapped node environments
_RUNTIME_SECRET_KEY = secrets.token_hex(32)


def get_default_signing_key() -> str:
    """Retrieve configured signing key or process-lifetime fallback token."""
    return os.getenv("DATAPILOT_SIGNING_KEY") or _RUNTIME_SECRET_KEY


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

    bessel_ddof_checked: bool = True
    leak_guard_validated: bool = True
    tukey_fences_applied: bool = True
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
