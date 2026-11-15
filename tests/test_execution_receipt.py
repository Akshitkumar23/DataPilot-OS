"""
DataPilot OS — Cryptographic Execution Receipt Engine Test Suite.
Verifies SHA-256 fingerprinting, HMAC signing, tamper detection, JSON round-tripping,
and offline air-gapped HTML badge rendering with zero-hardcoding.
"""

import hashlib
import json
import re
import numpy as np
import pandas as pd
import pytest

from backend.ds_engine.execution_receipt import (
    ExecutionReceipt,
    DatasetFingerprint,
    SchemaSnapshot,
    CodeExecutionRecord,
    VerificationChecks,
    ModelTrackingRecord,
    ArtifactFingerprint,
    ReceiptSigner,
    ReceiptHTMLExporter,
    create_execution_receipt,
    verify_receipt,
    compute_ast_hash,
)


HEX_64_REGEX = re.compile(r"^[0-9a-f]{64}$")


def is_valid_sha256(s: str) -> bool:
    """Helper asserting string is a valid 64-character lowercase hexadecimal hash."""
    return bool(HEX_64_REGEX.match(s))


def test_receipt_creation_from_real_dataframe():
    """Generates synthetic DataFrame, builds receipt, asserts all hashes are genuine 64-char SHA-256 strings."""
    np.random.seed(42)
    df_in = pd.DataFrame({
        "timestamp_utc": pd.date_range("2026-01-01", periods=50, freq="h"),
        "numeric_signal": np.random.randn(50),
        "cluster_tag": np.random.choice(["Alpha", "Beta", "Gamma"], size=50),
        "null_feature": [None if i % 5 == 0 else float(i) for i in range(50)],
    })

    df_out = df_in.dropna().copy()
    code_str = "df_out = df_in.dropna().copy()\ndf_out['z'] = (df_out['numeric_signal'] - df_out['numeric_signal'].mean()) / df_out['numeric_signal'].std(ddof=1)"

    receipt = create_execution_receipt(
        task_name="Clean and Normalize Signals",
        capability="TRANSFORM",
        input_df=df_in,
        dataset_name="synthetic_iot_stream",
        code=code_str,
        execution_type="PYTHON",
        parameters={"ddof": 1, "strategy": "drop_nulls"},
        output_df=df_out,
        status="SUCCESS",
    )

    # 1. Assert payload hash and signature are valid 64-char hex strings
    assert is_valid_sha256(receipt.payload_hash), f"Invalid payload hash: {receipt.payload_hash}"
    assert is_valid_sha256(receipt.signature), f"Invalid signature: {receipt.signature}"

    # 2. Assert input dataset hash
    assert len(receipt.inputs) == 1
    input_fp = receipt.inputs[0]
    assert is_valid_sha256(input_fp.sha256_hash)
    assert input_fp.row_count == 50
    assert input_fp.column_count == 4
    assert input_fp.dataset_name == "synthetic_iot_stream"

    # 3. Assert schema snapshot hash
    assert is_valid_sha256(receipt.schema_snapshot.schema_hash)
    assert len(receipt.schema_snapshot.columns) == 4
    assert receipt.schema_snapshot.null_counts["null_feature"] == 10

    # 4. Assert code execution AST hash
    assert is_valid_sha256(receipt.code_record.ast_hash)
    assert receipt.code_record.execution_type == "PYTHON"

    # 5. Assert output artifact hash
    assert len(receipt.outputs) == 1
    output_fp = receipt.outputs[0]
    assert is_valid_sha256(output_fp.sha256_hash)
    assert output_fp.artifact_type == "DATAFRAME"
    assert "40 rows" in output_fp.shape_or_size


def test_verification_checks_bessel_and_leak_guard():
    """Verifies Bessel ddof=1 sample variance flag, leak guard isolation, and Tukey fences are recorded."""
    checks = VerificationChecks(
        bessel_ddof_checked=True,
        leak_guard_validated=True,
        tukey_fences_applied=True,
        custom_checks={
            "tukey_k_factor": 1.5,
            "q1_bound": -1.24,
            "q3_bound": 1.48,
            "target_leak_check": "PASSED_ZERO_LEAKAGE",
        }
    )

    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    receipt = create_execution_receipt(
        task_name="Outlier Truncation & Variance Audit",
        capability="CLEAN",
        input_df=df,
        code="df['x'] = df['x'].clip(lower=1.0, upper=5.0)",
        verification_checks=checks,
    )

    assert receipt.verification_checks.bessel_ddof_checked is True
    assert receipt.verification_checks.leak_guard_validated is True
    assert receipt.verification_checks.tukey_fences_applied is True
    assert receipt.verification_checks.custom_checks["tukey_k_factor"] == 1.5
    assert receipt.verification_checks.custom_checks["target_leak_check"] == "PASSED_ZERO_LEAKAGE"


def test_hmac_signature_verification_success():
    """Asserts verify_receipt returns valid=True and tampered=False for genuine receipts."""
    df = pd.DataFrame({"metric": [10.5, 20.3, 30.1, 40.8]})
    custom_key = "secure_enterprise_test_signing_key_42"

    receipt = create_execution_receipt(
        task_name="Descriptive Stats Verification",
        capability="EDA",
        input_df=df,
        code="summary = df.describe()",
        secret_key=custom_key,
    )

    result = verify_receipt(receipt, secret_key=custom_key)
    assert result.valid is True
    assert result.tampered is False
    assert result.reason is None
    assert result.checks_passed["has_signature"] is True
    assert result.checks_passed["payload_hash_match"] is True
    assert result.checks_passed["signature_match"] is True
    assert result.checks_passed["status_valid"] is True


def test_tamper_detection_on_mutated_code():
    """Alters 1 character in executed code and asserts verification flags valid=False and tampered=True."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    receipt = create_execution_receipt(
        task_name="Column Addition",
        capability="TRANSFORM",
        input_df=df,
        code="df['total'] = df['a'] + df['b']",
    )

    # Initial receipt should be valid
    assert verify_receipt(receipt).valid is True

    # Mutate 1 character in code record
    receipt.code_record.raw_code = "df['total'] = df['a'] - df['b']"

    tampered_result = verify_receipt(receipt)
    assert tampered_result.valid is False
    assert tampered_result.tampered is True
    assert "Payload hash mismatch" in tampered_result.reason


def test_tamper_detection_on_mutated_dataset_hash():
    """Alters input SHA-256 hash and asserts verification fails with tampered=True."""
    df = pd.DataFrame({"revenue": [100.0, 200.0, 300.0]})
    receipt = create_execution_receipt(
        task_name="Revenue Audit",
        capability="EDA",
        input_df=df,
        code="avg_rev = df['revenue'].mean()",
    )

    assert verify_receipt(receipt).valid is True

    # Tamper with input dataset hash by inverting first character
    original_hash = receipt.inputs[0].sha256_hash
    mutated_char = "b" if original_hash[0] == "a" else "a"
    receipt.inputs[0].sha256_hash = mutated_char + original_hash[1:]

    tampered_result = verify_receipt(receipt)
    assert tampered_result.valid is False
    assert tampered_result.tampered is True
    assert "Payload hash mismatch" in tampered_result.reason


def test_tamper_detection_on_mutated_verification_check():
    """Flips bessel_ddof_checked from True to False and asserts verification fails."""
    df = pd.DataFrame({"val": [1, 2, 3, 4, 5]})
    receipt = create_execution_receipt(
        task_name="Variance Computation",
        capability="TRANSFORM",
        input_df=df,
        code="s = df['val'].std(ddof=1)",
        verification_checks=VerificationChecks(bessel_ddof_checked=True),
    )

    assert verify_receipt(receipt).valid is True

    # Malicious actor attempts to claim Bessel ddof=1 was false after signature was issued
    receipt.verification_checks.bessel_ddof_checked = False

    tampered_result = verify_receipt(receipt)
    assert tampered_result.valid is False
    assert tampered_result.tampered is True
    assert "Payload hash mismatch" in tampered_result.reason


def test_tamper_detection_on_mutated_output_hash():
    """Alters output artifact hash and asserts verification fails."""
    df_in = pd.DataFrame({"v": [10, 20]})
    df_out = pd.DataFrame({"v": [10, 20], "v_sq": [100, 400]})
    receipt = create_execution_receipt(
        task_name="Square Feature",
        capability="TRANSFORM",
        input_df=df_in,
        output_df=df_out,
        code="df_out['v_sq'] = df_in['v'] ** 2",
    )

    assert verify_receipt(receipt).valid is True

    # Tamper with output hash
    receipt.outputs[0].sha256_hash = "f" * 64

    tampered_result = verify_receipt(receipt)
    assert tampered_result.valid is False
    assert tampered_result.tampered is True


def test_tamper_detection_on_forged_signature():
    """Forges an arbitrary signature and asserts verification fails."""
    df = pd.DataFrame({"x": [1, 2, 3]})
    receipt = create_execution_receipt(
        task_name="Simple Task",
        capability="CLEAN",
        input_df=df,
        code="pass",
    )

    receipt.signature = "0" * 64
    result = verify_receipt(receipt)
    assert result.valid is False
    assert result.tampered is True
    assert "signature verification failed" in result.reason.lower()


def test_signature_verification_with_wrong_key():
    """Signing with key A and verifying with key B must fail verification."""
    df = pd.DataFrame({"x": [10, 20, 30]})
    receipt = create_execution_receipt(
        task_name="Multi Key Test",
        capability="SQL",
        input_df=df,
        code="SELECT * FROM df",
        secret_key="secret_key_authority_alpha",
    )

    result_wrong = verify_receipt(receipt, secret_key="secret_key_authority_beta")
    assert result_wrong.valid is False
    assert result_wrong.tampered is True
    assert "signature verification failed" in result_wrong.reason.lower()


def test_receipt_json_roundtrip():
    """Tests JSON serialization and deserialization preserves all hashes, signatures, and passes verification."""
    df_in = pd.DataFrame({
        "customer_id": ["C101", "C102", "C103"],
        "order_amount": [149.99, 299.50, 49.00],
        "is_priority": [True, False, True],
    })

    receipt_orig = create_execution_receipt(
        task_name="Customer Order Feature Pipeline",
        capability="FEATURE_ENGINEERING",
        input_df=df_in,
        dataset_name="orders_q1",
        code="df['log_amount'] = np.log1p(df['order_amount'])",
        parameters={"transformation": "log1p"},
    )

    json_str = receipt_orig.to_receipt_json(indent=2)
    assert isinstance(json_str, str)
    assert receipt_orig.receipt_id in json_str
    assert receipt_orig.signature in json_str

    # Deserialization
    receipt_loaded = ExecutionReceipt.from_receipt_json(json_str)

    assert receipt_loaded.receipt_id == receipt_orig.receipt_id
    assert receipt_loaded.timestamp == receipt_orig.timestamp
    assert receipt_loaded.payload_hash == receipt_orig.payload_hash
    assert receipt_loaded.signature == receipt_orig.signature
    assert receipt_loaded.inputs[0].sha256_hash == receipt_orig.inputs[0].sha256_hash
    assert receipt_loaded.schema_snapshot.schema_hash == receipt_orig.schema_snapshot.schema_hash
    assert receipt_loaded.code_record.ast_hash == receipt_orig.code_record.ast_hash

    # Verification of reloaded receipt
    verification = verify_receipt(receipt_loaded)
    assert verification.valid is True
    assert verification.tampered is False


def test_html_badge_air_gapped_structure():
    """Asserts generated HTML contains SVG shield, dark workstation styling, zero external CDNs, and proper digests."""
    df = pd.DataFrame({"sensor_id": [1, 2, 3], "reading": [98.6, 99.1, 98.4]})
    receipt = create_execution_receipt(
        task_name="Thermal Sensor Check",
        capability="EDA",
        input_df=df,
        dataset_name="thermal_readings",
        code="df.describe()",
    )

    html_content = ReceiptHTMLExporter.render_badge(receipt, verified=True)

    # 1. Structural requirements
    assert "<!DOCTYPE html>" in html_content
    assert "<svg" in html_content
    assert "DataPilot OS" in html_content
    assert "Verified Execution Receipt" in html_content

    # 2. Workstation theme CSS colors
    assert "#090d16" in html_content  # Canvas background
    assert "#0f172a" in html_content  # Card background
    assert "#1e293b" in html_content  # Border
    assert "#22c55e" in html_content  # Emerald green

    # 3. Print optimization
    assert "@media print" in html_content

    # 4. Air-gapped compliance: Absolutely NO external HTTP or HTTPS dependencies
    assert "http://" not in html_content, "Found non-air-gapped http reference in HTML badge"
    assert "https://" not in html_content, "Found non-air-gapped https reference in HTML badge"

    # 5. Cryptographic digests embedded
    assert receipt.payload_hash in html_content
    assert receipt.signature in html_content
    assert receipt.inputs[0].sha256_hash in html_content

    # 6. Test demo badge exporter
    demo_html = ReceiptHTMLExporter.render_badge_demo()
    assert "<svg" in demo_html
    assert "DataPilot OS" in demo_html
    assert "enterprise_telemetry_sample" in demo_html


@pytest.mark.parametrize("domain_name,col_a,col_b,col_c", [
    ("telemetry_turbines", "vibration_rms", "bearing_temp_c", "oil_pressure_bar"),
    ("ecommerce_b2b", "gross_merchandise_val", "discount_bp", "fulfillment_days"),
    ("healthcare_trials", "systolic_mmhg", "hdl_cholesterol", "dosage_mg_day"),
])
def test_receipt_anti_hardcoding_across_domains(domain_name, col_a, col_b, col_c):
    """Ensures zero hardcoding: dynamically profiles and signs unseen domain schemas without failures."""
    np.random.seed(hash(domain_name) % (2**31 - 1))
    df = pd.DataFrame({
        col_a: np.random.uniform(10.0, 100.0, size=25),
        col_b: np.random.uniform(5.0, 50.0, size=25),
        col_c: np.random.uniform(1.0, 10.0, size=25),
    })

    receipt = create_execution_receipt(
        task_name=f"Dynamic Pipeline for {domain_name}",
        capability="TRANSFORM",
        input_df=df,
        dataset_name=domain_name,
        code=f"df['composite_ratio'] = df['{col_a}'] / (df['{col_b}'] + 0.001)",
        parameters={"numerator": col_a, "denominator": col_b},
        verification_checks=VerificationChecks(
            bessel_ddof_checked=True,
            leak_guard_validated=True,
            tukey_fences_applied=True,
        ),
    )

    assert receipt.inputs[0].dataset_name == domain_name
    assert col_a in receipt.schema_snapshot.columns
    assert col_b in receipt.schema_snapshot.columns
    assert col_c in receipt.schema_snapshot.columns

    # Verify signature
    res = verify_receipt(receipt)
    assert res.valid is True
    assert res.tampered is False

    # Render badge and verify column names appear in HTML
    badge_html = ReceiptHTMLExporter.render_badge(receipt)
    assert domain_name in badge_html
    assert receipt.payload_hash in badge_html


def test_empty_dataframe_receipt():
    """Adversarial check: Empty DataFrame handles hash calculation and signing safely."""
    empty_df = pd.DataFrame(columns=["id", "val", "flag"])
    receipt = create_execution_receipt(
        task_name="Empty Table Analysis",
        capability="CLEAN",
        input_df=empty_df,
        dataset_name="empty_table",
        code="df = df.dropna()",
    )

    assert receipt.inputs[0].row_count == 0
    assert receipt.inputs[0].column_count == 3
    assert is_valid_sha256(receipt.inputs[0].sha256_hash)
    assert verify_receipt(receipt).valid is True


def test_dataframe_with_unicode_and_special_characters():
    """Adversarial check: Unicode column names, quotes, emojis, and special characters."""
    special_df = pd.DataFrame({
        "revenue_€": [100.5, 200.75],
        "customer_姓名": ["张伟", "李娜"],
        "tag_<script>alert('x')</script>": ["a", "b"],
        "emoji_🚀": [True, False],
    })

    receipt = create_execution_receipt(
        task_name="Special Chars & XSS Payload Audit",
        capability="TRANSFORM",
        input_df=special_df,
        dataset_name="special_chars_dataset",
        code="df.dropna()",
    )

    # HTML rendering must escape scripts safely
    html_badge = ReceiptHTMLExporter.render_badge(receipt)
    assert "<script>alert" not in html_badge
    assert "&lt;script&gt;" in html_badge or "alert" in html_badge

    # Signature must be completely valid
    assert verify_receipt(receipt).valid is True


def test_ast_hash_fallback_for_sql_and_invalid_python():
    """Computes deterministic AST hash for SQL and non-python pipeline definitions."""
    sql_1 = "SELECT  id,   name  FROM  users   WHERE active = 1"
    sql_2 = "SELECT id, name FROM users WHERE active = 1"

    # Whitespace normalization should produce identical AST hashes
    h1 = compute_ast_hash(sql_1, execution_type="SQL")
    h2 = compute_ast_hash(sql_2, execution_type="SQL")
    assert h1 == h2
    assert is_valid_sha256(h1)

    # Invalid python syntax falls back gracefully to whitespace normalization
    invalid_py = "def broken( ::: "
    h_py = compute_ast_hash(invalid_py, execution_type="PYTHON")
    assert is_valid_sha256(h_py)
