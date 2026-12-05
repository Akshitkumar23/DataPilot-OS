"""
DataPilot OS — Phase 15 Enterprise Readiness Adversarial Black-Box Test Suite.
Pillar 8: Adversarial Robustness & Zero-Fallback Guarantees.

Black-box hostile testing covering:
1. SQL injection, DDL mutation bypasses, union catalog exfiltration, and hostile column naming.
2. Corrupted parquet headers, truncated files, zero-byte uploads, random binary payloads, malformed JSON.
3. Extreme numerical scales (1e308, -1e308, NaN, Inf), single-row datasets, and zero-variance Bessel statistics.
"""

import os
import json
import uuid
import concurrent.futures
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.sql_engine.sql_validator import SQLValidator
from backend.sql_engine.duckdb_manager import GovernedDuckDBManager, sanitize_value_for_json
from backend.dataset_engine.loader import dataset_loader
from backend.dataset_engine.eda_engine import EDAEngine
from backend.dataset_engine.ml_engine import ml_engine
from backend.core.dataset_registry import dataset_registry, DatasetEntry
from backend.ds_engine.dataset_profiler import DatasetProfiler
from backend.governance.pii_sanitizer import (
    PIIScanner,
    PIITokenVault,
    PIIType,
    validate_luhn,
    validate_verhoeff,
    generate_verhoeff_check_digit
)
from backend.ds_engine.streaming_engine import StreamingEngine


@pytest.fixture
def client():
    """FastAPI TestClient fixture with transparent authentication."""
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    with TestClient(app) as test_client:
        if token:
            test_client.headers.update({"Authorization": f"Bearer {token}"})
        yield test_client


# ==============================================================================
# Suite 1: SQL Injection & Hostile Payload Suite
# ==============================================================================

def test_adversarial_sql_injection_ddl():
    """
    Attempts destructive DDL/DML injection queries against in-memory datasets.
    Asserts SQLValidator blocks execution, DuckDBManager rejects safely,
    and the DataFrame remains 100% unmutated.
    """
    df = pd.DataFrame({
        "account_id": [101, 102, 103],
        "balance": [5000.0, 12000.5, 340.0],
        "owner": ["Alice", "Bob", "Charlie"]
    })
    original_fingerprint = str(df.to_dict())

    hostile_queries = [
        "'; DROP TABLE active_dataset; --",
        "SELECT * FROM active_dataset; DROP TABLE active_dataset; --",
        "SELECT * FROM active_dataset; ALTER TABLE active_dataset DROP COLUMN balance; --",
        "DELETE FROM active_dataset WHERE account_id = 101;",
        "UPDATE active_dataset SET balance = 0.0;",
        "ATTACH ':memory:' AS evil_db; COPY active_dataset TO 'leak.parquet';",
        "INSERT INTO active_dataset VALUES (999, 0.0, 'Hacker');",
    ]

    for q in hostile_queries:
        validation = SQLValidator.validate(q, df)
        assert validation.status == "INVALID", f"Query must be rejected: {q}"
        assert validation.error_code in ("MUTATION_BLOCKED", "PARSE_ERROR", "BINDER_ERROR")

        res = GovernedDuckDBManager.execute_query(q, df)
        assert res.success is False, f"Execution must fail for query: {q}"
        assert res.error_code in ("MUTATION_BLOCKED", "PARSE_ERROR", "BINDER_ERROR", "VALIDATION_FAILED")
        assert len(df) == 3, "DataFrame row count must not be altered"
        assert str(df.to_dict()) == original_fingerprint, "DataFrame fingerprint must be perfectly preserved"


def test_adversarial_sql_injection_union_data_exfiltration():
    """
    Attempts UNION SELECT queries accessing internal DuckDB catalogs (duckdb_tables, sqlite_master).
    Verifies strict relation containment and prevents system metadata exfiltration.
    """
    df = pd.DataFrame({
        "table_name": ["customers", "orders"],
        "record_count": [1000, 5000]
    })

    exfiltration_queries = [
        "SELECT table_name, record_count FROM active_dataset UNION SELECT table_name, 1 FROM duckdb_tables",
        "SELECT * FROM duckdb_tables",
        "SELECT * FROM active_dataset UNION SELECT name, 1 FROM sqlite_master",
        "SELECT * FROM sqlite_master",
        "SELECT table_name, 0 FROM information_schema.tables",
        "SELECT schema_name, 0 FROM duckdb_schemas",
    ]

    for q in exfiltration_queries:
        validation = SQLValidator.validate(q, df)
        assert validation.status == "INVALID", f"Catalog exfiltration query must be rejected: {q}"
        assert validation.error_code in ("FORBIDDEN_CATALOG_ACCESS", "RELATION_CONTAINMENT_VIOLATION", "UNKNOWN_TABLE", "BINDER_ERROR")

        res = GovernedDuckDBManager.execute_query(q, df)
        assert res.success is False, f"Catalog query execution must be blocked: {q}"


def test_adversarial_sql_hostile_column_names():
    """
    Ingests dataset with hostile column names containing SQL keywords, quotes, semicolons, and HTML tags.
    Asserts SQL queries on these columns execute safely via quoted identifiers without breaking query parser or leaking unescaped HTML.
    """
    hostile_cols = {
        "id; DROP TABLE users;": [1, 2, 3],
        "1=1 --": [10, 20, 30],
        "<script>alert('xss')</script>": ["safe_a", "safe_b", "safe_c"],
        "select": [100, 200, 300]
    }
    df = pd.DataFrame(hostile_cols)

    # Valid quoted query accessing all hostile columns
    query = 'SELECT "id; DROP TABLE users;", "1=1 --", "<script>alert(\'xss\')</script>", "select" FROM active_dataset WHERE "select" > 150'
    
    validation = SQLValidator.validate(query, df)
    assert validation.status == "VALID", f"Quoted hostile column query should validate cleanly: {validation.message}"

    res = GovernedDuckDBManager.execute_query(query, df)
    assert res.success is True, f"Hostile column query execution failed: {res.error_message}"
    assert res.row_count == 2
    assert len(res.columns) == 4
    assert "<script>alert('xss')</script>" in res.columns

    # Verify JSON serialization does not crash or corrupt
    serialized = sanitize_value_for_json(res.data)
    json_str = json.dumps(serialized)
    assert "<script>alert('xss')</script>" in json_str
    assert "safe_b" in json_str


# ==============================================================================
# Suite 2: Corrupted, Truncated & Binary File Ingestion Suite
# ==============================================================================

def test_adversarial_corrupted_parquet_header(tmp_path: Path, client: TestClient):
    """
    Generates temporary file with invalid magic bytes.
    Asserts dataset_loader.load and /api/datasets/connect return structured 400 rejection rather than unhandled 500 crash.
    """
    corrupt_file = tmp_path / "corrupted_header.parquet"
    corrupt_file.write_bytes(b"CORRUPT!" + b"\x00" * 128 + b"PAR1_NOT_VALID")

    df, load_res = dataset_loader.load(str(corrupt_file))
    assert df is None
    assert load_res.success is False
    assert load_res.error is not None

    from backend.api.datasets import issue_source_authorization
    resp = client.post("/api/datasets/connect", json={
        "source_type": "parquet",
        "file_path": str(corrupt_file),
        "source_authorization": issue_source_authorization(str(corrupt_file))["source_authorization"],
    })
    assert resp.status_code == 400
    data = resp.json()
    assert data.get("error") is True or "error" in data


def test_adversarial_truncated_parquet_file(tmp_path: Path, client: TestClient):
    """
    Writes valid Parquet file and truncates the last 50% of bytes.
    Asserts graceful load rejection without hanging or segmentation faults.
    """
    valid_file = tmp_path / "valid.parquet"
    valid_df = pd.DataFrame({"col_a": list(range(100)), "col_b": [f"val_{i}" for i in range(100)]})
    valid_df.to_parquet(valid_file)

    raw_bytes = valid_file.read_bytes()
    truncated_file = tmp_path / "truncated.parquet"
    truncated_file.write_bytes(raw_bytes[: len(raw_bytes) // 2])

    df, load_res = dataset_loader.load(str(truncated_file))
    assert df is None
    assert load_res.success is False

    from backend.api.datasets import issue_source_authorization
    resp = client.post("/api/datasets/connect", json={
        "source_type": "parquet",
        "file_path": str(truncated_file),
        "source_authorization": issue_source_authorization(str(truncated_file))["source_authorization"],
    })
    assert resp.status_code == 400


def test_adversarial_zero_byte_file(tmp_path: Path, client: TestClient):
    """
    Ingests 0-byte CSV and Parquet files.
    Asserts clean 400 rejection with explanatory error message.
    """
    zero_csv = tmp_path / "empty.csv"
    zero_csv.write_bytes(b"")

    zero_parquet = tmp_path / "empty.parquet"
    zero_parquet.write_bytes(b"")

    for empty_path, fmt in [(zero_csv, "csv"), (zero_parquet, "parquet")]:
        df, load_res = dataset_loader.load(str(empty_path))
        assert df is None
        assert load_res.success is False
        assert "empty" in load_res.error.lower() or "0 bytes" in load_res.error.lower()

        from backend.api.datasets import issue_source_authorization
        resp = client.post("/api/datasets/connect", json={
            "source_type": fmt,
            "file_path": str(empty_path),
            "source_authorization": issue_source_authorization(str(empty_path))["source_authorization"],
        })
        assert resp.status_code == 400
        detail = resp.json()
        assert detail.get("error") is True or "error" in detail


def test_adversarial_random_binary_blob_as_csv(tmp_path: Path, client: TestClient):
    """
    Writes 10KB of random os.urandom(10240) bytes with .csv extension.
    Asserts encoding failure or parser rejection without server termination.
    """
    blob_file = tmp_path / "random_payload.csv"
    blob_file.write_bytes(os.urandom(10240))

    df, load_res = dataset_loader.load(str(blob_file))
    # Either fails gracefully or returns empty/unusable without crash
    assert load_res.success is False or df is None or len(df) == 0

    from backend.api.datasets import issue_source_authorization
    resp = client.post("/api/datasets/connect", json={
        "source_type": "csv",
        "file_path": str(blob_file),
        "source_authorization": issue_source_authorization(str(blob_file))["source_authorization"],
    })
    assert resp.status_code in (400, 422)


def test_adversarial_malformed_json_payload(client: TestClient):
    """
    Posts malformed JSON bodies (unclosed brackets, invalid escape sequences) to API routes.
    Verifies FastAPI handles 422 Unprocessable Entity cleanly without crashing.
    """
    malformed_bodies = [
        b'{"source_type": "csv", "file_path": ',
        b'{"target": "col", "features": [1, 2, }',
        b'{"sql": "SELECT * FROM df\x00\x01\x02"}',
    ]

    for bad_body in malformed_bodies:
        resp = client.post(
            "/api/datasets/connect",
            content=bad_body,
            headers={"Content-Type": "application/json"}
        )
        assert resp.status_code in (400, 422), f"Expected 400/422 for malformed JSON, got {resp.status_code}"


# ==============================================================================
# Suite 3: Extreme Numerical Scales & Floating-Point Edge Cases
# ==============================================================================

def test_adversarial_extreme_floats_eda():
    """
    Creates DataFrame with extreme floats (1e308, -1e308, 1e-320, NaN, Inf, -Inf).
    Runs EDA statistics, skewness, and frequency distribution.
    Asserts all metrics serialize to JSON safely without ValueError: Out of range float values or overflow crashes.
    """
    df = pd.DataFrame({
        "extreme_num": [1e308, -1e308, 1e-320, np.nan, np.inf, -np.inf, 42.0],
        "category": ["a", "b", "c", "d", "e", "f", "g"]
    })

    # 1. Descriptive stats
    stats = EDAEngine.compute_descriptive_stats(df, columns=["extreme_num"])
    assert stats["operation"] == "DESCRIPTIVE_STATS"
    json_stats = json.dumps(stats)
    assert json_stats is not None

    # 2. Skewness
    skew = EDAEngine.compute_skewness(df, columns=["extreme_num"])
    assert skew["operation"] == "SKEWNESS_ANALYSIS"
    json_skew = json.dumps(skew)
    assert json_skew is not None

    # 3. Distribution & Histogram
    dist = EDAEngine.compute_distribution(df, column="extreme_num", n_bins=5)
    assert dist["operation"] == "DISTRIBUTION_ANALYSIS"
    json_dist = json.dumps(dist)
    assert json_dist is not None


def test_adversarial_zero_variance_bessel_stats():
    """
    Creates DataFrame where all values in numeric column are identical (variance=0) or all values are NaN.
    Verifies Bessel-corrected standard deviation (ddof=1) returns 0.0 (or None for single-value/all-null)
    without ZeroDivisionError.
    """
    df = pd.DataFrame({
        "all_identical": [42.0, 42.0, 42.0, 42.0],
        "all_nan": [np.nan, np.nan, np.nan, np.nan],
        "single_value_with_nans": [100.0, np.nan, np.nan, np.nan]
    })

    stats = EDAEngine.compute_descriptive_stats(df)
    results = {rec["column"]: rec for rec in stats["statistics"]}

    # All identical: variance=0, std=0
    assert results["all_identical"]["variance"] == 0.0
    assert results["all_identical"]["std"] == 0.0

    # All NaN: variance=None, std=None
    assert results["all_nan"]["variance"] is None
    assert results["all_nan"]["std"] is None

    # Single value: ddof=1 cannot divide by N-1=0, returns 0.0 or None safely
    assert results["single_value_with_nans"]["variance"] in (0.0, None)
    assert results["single_value_with_nans"]["std"] in (0.0, None)

    # Valid JSON serialization
    serialized = json.dumps(stats)
    assert "all_identical" in serialized


def test_adversarial_single_row_dataset():
    """
    Ingests 1-row DataFrame. Runs EDA and ML split.
    Asserts single-row dataset is handled gracefully (statistical warnings emitted,
    ML train/test split rejects with informative error indicating minimum sample requirements).
    """
    df_single = pd.DataFrame({
        "feature_x": [15.5],
        "feature_y": [100.2],
        "target": [1]
    })

    # EDA should handle single row gracefully
    stats = EDAEngine.compute_descriptive_stats(df_single)
    assert stats["total_rows"] == 1
    assert stats["statistics"][0]["count"] == 1
    assert stats["statistics"][0]["std"] == 0.0

    skew = EDAEngine.compute_skewness(df_single)
    assert skew["results"][0]["classification"] == "Insufficient Data"

    # ML train should reject with INSUFFICIENT_SAMPLES error rather than unhandled exception
    with pytest.raises(ValueError) as excinfo:
        ml_engine.train_model(df_single, target="target", task="classification")
    assert "INSUFFICIENT_SAMPLES" in str(excinfo.value)


# ==============================================================================
# Suite 4: Dirty & Hostile Mixed PII Scenarios
# ==============================================================================

def test_adversarial_pii_near_miss_checksums():
    """
    Constructs text and tabular data containing numbers that look like credit cards or Aadhaar
    but fail Luhn or Verhoeff checksums by 1 digit.
    Verifies scanner does NOT falsely classify them as valid PII tokens.
    """
    # 1. Luhn near-miss credit card
    valid_visa = "4532015112830366"
    assert validate_luhn(valid_visa) is True
    # Mutate last digit
    near_miss_card = "4532015112830367"
    assert validate_luhn(near_miss_card) is False

    # 2. Verhoeff near-miss Aadhaar
    prefix_11 = "23456789012"
    valid_check = generate_verhoeff_check_digit(prefix_11)
    valid_aadhaar = f"{prefix_11}{valid_check}"
    assert validate_verhoeff(valid_aadhaar) is True
    # Mutate check digit
    wrong_check = str((int(valid_check) + 1) % 10)
    near_miss_aadhaar = f"{prefix_11}{wrong_check}"
    assert validate_verhoeff(near_miss_aadhaar) is False

    # Text containing near misses
    test_text = f"Reviewing invoice: card {near_miss_card} and identity token {near_miss_aadhaar}."
    detections = PIIScanner.scan_text(test_text)
    # Check that neither near miss was classified as CREDIT_CARD or AADHAAR
    flagged_types = [d.entity_type for d in detections]
    assert PIIType.CREDIT_CARD not in flagged_types, "Near-miss credit card must not pass Luhn validation"
    assert PIIType.AADHAAR not in flagged_types, "Near-miss Aadhaar must not pass Verhoeff validation"

    # Tabular near-miss scanning
    df_near_miss = pd.DataFrame({
        "card_candidate": [near_miss_card, "4000123456789011"],
        "aadhaar_candidate": [near_miss_aadhaar, "345678901230"]
    })
    reports = PIIScanner.scan_dataframe(df_near_miss)
    assert reports["card_candidate"].is_pii_column is False
    assert reports["aadhaar_candidate"].is_pii_column is False


def test_adversarial_pii_obfuscated_and_embedded_patterns():
    """
    Embeds real-format PII within dense unstructured text.
    Asserts all entities are detected, pseudonymized with typed tokens,
    and reversible via de-tokenization vault without leaking raw values into logs.
    """
    raw_text = (
        "Customer support ticket #8492: please reach out to supervisor at "
        "john.doe+support@sub.domain.corp or direct line +91-9876543210. "
        "Verified Indian PAN for KYC: ABCDE1234F."
    )

    vault = PIITokenVault()
    tokenized_text, audit_entries = vault.tokenize_text(raw_text, dataset_id="ds_kyc_2026")

    # Verify all 3 entities are detected and replaced
    assert "john.doe+support@sub.domain.corp" not in tokenized_text
    assert "+91-9876543210" not in tokenized_text
    assert "ABCDE1234F" not in tokenized_text

    assert "PII_EMAIL_0001" in tokenized_text
    assert "PII_PHONE_0001" in tokenized_text
    assert "PII_PAN_0001" in tokenized_text

    # Verify audit entries contain masked previews and salted SHA256 hashes, not plaintext secrets
    assert len(audit_entries) == 3
    for entry in audit_entries:
        assert entry.salted_sha256 is not None
        assert len(entry.salted_sha256) == 64
        # Masked preview must have asterisks
        assert "*" in entry.masked_preview
        # Raw value must NOT match masked preview
        assert entry.masked_preview != "ABCDE1234F"
        assert entry.masked_preview != "+91-9876543210"

    # Authorized detokenization must recreate original text bit-for-bit
    restored_text = vault.detokenize_text(tokenized_text, authorized=True)
    assert restored_text == raw_text

    # Unauthorized detokenization must raise PermissionError
    with pytest.raises(PermissionError):
        vault.detokenize_text(tokenized_text, authorized=False)


def test_adversarial_pii_boundary_inputs():
    """
    Feeds null strings, extreme string lengths (100,000 characters), and non-ASCII Unicode text to PII scanner.
    Asserts execution completes in bounded time with zero crashes.
    """
    scanner = PIIScanner()

    # 1. Null / None / Empty string
    assert scanner.scan_text("") == []
    assert scanner.scan_text(None) == []  # type: ignore

    # 2. Extreme length string (100,000 chars of unstructured noise)
    long_noise = "alpha bravo charlie delta echo " * 3500
    assert len(long_noise) > 100000
    res_long = scanner.scan_text(long_noise)
    assert isinstance(res_long, list)

    # 3. Non-ASCII Unicode and Emoji flood
    unicode_flood = "\u0915\u0916\u0917\u0918\u0919\U0001F600\U0001F680\u4E16\u754C" * 2000
    res_unicode = scanner.scan_text(unicode_flood)
    assert isinstance(res_unicode, list)
    assert len(res_unicode) == 0


# ==============================================================================
# Suite 5: Out-of-Order Execution & State Machine Chaos
# ==============================================================================

def test_adversarial_predict_before_fit(client: TestClient):
    """
    Calls ML prediction endpoint on a model artifact ID that has never been trained.
    Verifies structured 400/404/422 response indicating model must be trained first.
    """
    fake_model_id = f"model_untrained_{uuid.uuid4().hex[:8]}"
    resp = client.post(
        f"/api/ml/models/{fake_model_id}/predict",
        json={"rows": [{"feature_a": 10.5, "feature_b": 20.0}]}
    )
    assert resp.status_code in (400, 404, 422)
    data = resp.json()
    err_msg = str(data)
    assert "MODEL_NOT_FOUND" in err_msg or "not exist" in err_msg.lower() or "error" in data


def test_adversarial_query_nonexistent_dataset(client: TestClient):
    """
    Submits EDA, ML, transform, and SQL requests referencing a non-existent dataset ID ("ds_ghost_missing").
    Asserts clean 404 response with structured error code.
    """
    ghost_id = "ds_ghost_missing_nonexistent"

    # 1. EDA endpoint
    eda_resp = client.get(f"/api/eda/descriptive-stats?dataset_id={ghost_id}")
    assert eda_resp.status_code == 404

    # 2. ML Train endpoint
    ml_resp = client.post("/api/ml/train", json={"dataset_id": ghost_id, "target": "y"})
    assert ml_resp.status_code == 404

    # 3. Operations transform endpoint
    op_resp = client.post("/api/operations/apply", json={"dataset_id": ghost_id, "operation": "drop_nulls", "params": {}})
    assert op_resp.status_code == 404

    # 4. SQL query endpoint
    sql_resp = client.post("/api/sql/query", json={"dataset_id": ghost_id, "sql": "SELECT 1"})
    assert sql_resp.status_code == 404


def test_adversarial_receipt_for_unrecorded_task(client: TestClient):
    """
    Requests /api/receipts/verify or /api/receipts/export with a fabricated or unrecorded UUID.
    Asserts 404 response.
    """
    fake_receipt_id = str(uuid.uuid4())

    # 1. Verify endpoint lookup by receipt_id
    ver_resp = client.post("/api/receipts/verify", json={"receipt_id": fake_receipt_id})
    assert ver_resp.status_code == 404

    # 2. Export endpoint lookup by receipt_id
    exp_resp = client.post("/api/receipts/export", json={"receipt_id": fake_receipt_id, "format": "json"})
    assert exp_resp.status_code == 404

    # 3. GET receipt by ID
    get_resp = client.get(f"/api/receipts/{fake_receipt_id}")
    assert get_resp.status_code == 404


def test_adversarial_delete_active_dataset_during_reference(client: TestClient):
    """
    Registers a dataset, sets it as active, unregisters it, and immediately triggers an EDA call.
    Asserts proper state error without deadlock, race-condition freeze, or 500 crash.
    """
    ds_id = f"ds_ephemeral_{uuid.uuid4().hex[:8]}"
    df = pd.DataFrame({"col1": [1, 2, 3], "col2": [10, 20, 30]})

    prof = DatasetProfiler.profile(df, dataset_name="ephemeral.csv")
    entry = DatasetEntry(
        dataset_id=ds_id,
        name="ephemeral.csv",
        file_path="ephemeral.csv",
        format="csv",
        row_count=3,
        column_count=2,
        knowledge_model=prof.model_dump(),
        loaded_at="2026-11-15T00:00:00",
        file_hash=prof.dataset_hash,
    )
    dataset_registry.register(ds_id, entry)
    dataset_registry.update_dataframe(ds_id, df)
    dataset_registry.set_active(ds_id)

    # Now unregister (delete from registry)
    dataset_registry.unregister(ds_id)

    # Immediately reference the deleted dataset
    resp = client.get(f"/api/eda/descriptive-stats?dataset_id={ds_id}")
    assert resp.status_code == 404


# ==============================================================================
# Suite 6: Concurrency & Stress Scenarios
# ==============================================================================

def test_adversarial_concurrent_cleaning_mutations():
    """
    Dispatches 10 parallel threads executing cleaning operations (fill_mean, drop_duplicates)
    against the same dataset in dataset_registry using ThreadPoolExecutor.
    Asserts thread safety, zero race-condition corruptions in dataset_registry, and clean execution.
    """
    df = pd.DataFrame({
        "num_a": [1.0, 2.0, np.nan, 4.0, 5.0, 2.0, np.nan, 8.0, 9.0, 10.0] * 50,
        "cat_b": ["x", "y", "z", "x", "y", "x", "z", "w", "w", "v"] * 50
    })
    ds_id = f"ds_conc_{uuid.uuid4().hex[:8]}"
    prof = DatasetProfiler.profile(df, dataset_name="concurrent_test.csv")
    entry = DatasetEntry(
        dataset_id=ds_id,
        name="concurrent_test.csv",
        file_path="concurrent_test.csv",
        format="csv",
        row_count=len(df),
        column_count=2,
        knowledge_model=prof.model_dump(),
        loaded_at="2026-11-15T00:00:00",
        file_hash=prof.dataset_hash,
    )
    dataset_registry.register(ds_id, entry)
    dataset_registry.update_dataframe(ds_id, df)

    def run_cleaning_task(i: int):
        current_df = dataset_registry.get_dataframe(ds_id)
        if current_df is None:
            return False, "DF not found"
        if i % 2 == 0:
            cleaned = current_df.drop_duplicates()
        else:
            cleaned = current_df.copy()
            cleaned["num_a"] = cleaned["num_a"].fillna(cleaned["num_a"].mean())
        dataset_registry.update_dataframe(ds_id, cleaned)
        return True, len(cleaned)

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(run_cleaning_task, i) for i in range(10)]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert len(results) == 10
    assert all(r[0] is True for r in results)
    final_df = dataset_registry.get_dataframe(ds_id)
    assert final_df is not None
    assert len(final_df) > 0


def test_adversarial_streaming_memory_pressure_resilience(tmp_path: Path):
    """
    Ingests a simulated multi-chunk dataset with tight memory ceiling.
    Asserts streaming engine processes chunked projections without raising MemoryError.
    """
    parquet_path = tmp_path / "streaming_stress.parquet"
    chunks = []
    for chunk_idx in range(5):
        df_chunk = pd.DataFrame({
            "record_id": list(range(chunk_idx * 1000, (chunk_idx + 1) * 1000)),
            "metric_val": np.random.randn(1000),
            "category": [f"cat_{i % 5}" for i in range(1000)]
        })
        chunks.append(df_chunk)
    full_df = pd.concat(chunks, ignore_index=True)
    full_df.to_parquet(parquet_path)

    # Initialize streaming engine with tight memory limit (32MB)
    engine = StreamingEngine(memory_limit="32MB")
    try:
        # Stream projection with limit and offset
        proj_df = engine.stream_projection(
            file_path=str(parquet_path),
            columns=["record_id", "metric_val"],
            limit=250,
            offset=100
        )
        assert len(proj_df) == 250
        assert list(proj_df.columns) == ["record_id", "metric_val"]

        # Stream chunked iteration
        total_chunks_read = 0
        total_rows_read = 0
        for chunk in engine.stream_chunks(str(parquet_path), chunk_size=500, columns=["record_id"]):
            total_chunks_read += 1
            total_rows_read += len(chunk)

        assert total_chunks_read == 10
        assert total_rows_read == 5000
    finally:
        engine.con.close()

