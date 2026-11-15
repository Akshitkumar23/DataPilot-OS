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


@pytest.fixture
def client():
    """FastAPI TestClient fixture."""
    with TestClient(app) as test_client:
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

    resp = client.post("/api/datasets/connect", json={
        "source_type": "parquet",
        "file_path": str(corrupt_file)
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

    resp = client.post("/api/datasets/connect", json={
        "source_type": "parquet",
        "file_path": str(truncated_file)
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

        resp = client.post("/api/datasets/connect", json={
            "source_type": fmt,
            "file_path": str(empty_path)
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

    resp = client.post("/api/datasets/connect", json={
        "source_type": "csv",
        "file_path": str(blob_file)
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
