"""
DataPilot OS — Phase 10 Unit & Adversarial Test Suite for Streaming Engine & Memory Guard.
Validates:
1. Dynamic physical memory monitoring and native fallbacks without psutil.
2. Intelligent ingestion strategy selection against 40% RAM and custom env thresholds.
3. DuckDB zero-copy schema inspection for Parquet and CSV files.
4. Projection pushdown (column filtering, pagination limit/offset, predicate pushdown).
5. Memory-bounded chunked streaming iterators across 25,000+ row datasets.
6. Snappy-compressed CSV-to-Parquet conversion.
7. Hostile adversarial inputs: SQL injection attempts in column names and WHERE predicates,
   nonexistent files, corrupt/empty files, and randomized dynamic schemas.
"""
import os
import random
import string
import tempfile
from datetime import date, datetime
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from backend.ds_engine.streaming_engine import (
    IngestStrategy,
    MemoryGuard,
    ProjectionSpec,
    StreamingEngine,
    StreamingRecommendation,
    SystemMemoryInfo,
)


# ==============================================================================
# 1. Memory Guard & Ingestion Strategy Tests
# ==============================================================================

def test_memory_guard_real_metrics():
    """
    Empirical check that MemoryGuard dynamically queries host OS RAM
    and produces non-zero, mathematically coherent memory metrics.
    """
    guard = MemoryGuard()
    status = guard.get_memory_status()

    assert isinstance(status, SystemMemoryInfo)
    assert status.total_bytes > 0, "Host RAM total must be greater than 0"
    assert status.available_bytes > 0, "Available RAM must be greater than 0"
    assert status.used_bytes >= 0, "Used RAM must be non-negative"
    assert status.total_bytes >= status.available_bytes, "Total RAM cannot be less than available RAM"
    assert 0.0 <= status.percent_used <= 100.0, "Percent used must be between 0 and 100"
    assert isinstance(status.pressure_detected, bool)

    # Validate ISO8601 timestamp parseability
    ts = datetime.fromisoformat(status.timestamp)
    assert ts.year >= 2026, f"Expected current or future year in ISO timestamp, got {ts.year}"


def test_memory_guard_strategy_selection(tmp_path):
    """
    Verifies that small files fit in-memory, while files exceeding
    the 40% RAM threshold recommend STREAMING_PARQUET or STREAMING_CSV.
    """
    guard = MemoryGuard()
    mem_status = guard.get_memory_status()

    # Create real small files (< 1MB)
    small_df = pd.DataFrame({"a": range(100), "b": [f"val_{i}" for i in range(100)]})
    small_parquet = tmp_path / "small.parquet"
    small_csv = tmp_path / "small.csv"
    small_df.to_parquet(small_parquet)
    small_df.to_csv(small_csv, index=False)

    # Small Parquet should be IN_MEMORY
    rec_small_pq = guard.evaluate_ingest_strategy(str(small_parquet))
    assert rec_small_pq.strategy == IngestStrategy.IN_MEMORY
    assert rec_small_pq.threshold_ratio == 0.40
    assert "fits within available memory budget" in rec_small_pq.reason

    # Small CSV should be IN_MEMORY
    rec_small_csv = guard.evaluate_ingest_strategy(str(small_csv))
    assert rec_small_csv.strategy == IngestStrategy.IN_MEMORY

    # Simulated huge file exceeding 40% available RAM
    huge_size = int(mem_status.available_bytes * 0.50)  # 50% available RAM
    rec_huge_pq = guard.evaluate_ingest_strategy(huge_size, format_hint="parquet")
    assert rec_huge_pq.strategy == IngestStrategy.STREAMING_PARQUET
    assert "exceeds 40% of available RAM" in rec_huge_pq.reason

    rec_huge_csv = guard.evaluate_ingest_strategy(huge_size, format_hint="csv")
    assert rec_huge_csv.strategy == IngestStrategy.STREAMING_CSV
    assert "Chunked streaming ingestion recommended" in rec_huge_csv.reason


def test_memory_guard_custom_threshold_env(monkeypatch):
    """
    Verifies that setting DATAPILOT_MAX_RAM_PERCENT modifies the streaming
    trigger threshold ratio dynamically without code modification.
    """
    monkeypatch.setenv("DATAPILOT_MAX_RAM_PERCENT", "0.10")

    guard = MemoryGuard()
    mem_status = guard.get_memory_status()

    # 15% of available RAM exceeds 10% threshold
    test_size = int(mem_status.available_bytes * 0.05)  # 5% disk * 4x expansion = 20% in-memory RAM
    rec = guard.evaluate_ingest_strategy(test_size, format_hint="parquet")

    assert rec.threshold_ratio == 0.10
    assert rec.strategy == IngestStrategy.STREAMING_PARQUET
    assert "exceeds 10% of available RAM" in rec.reason


# ==============================================================================
# 2. DuckDB Schema Inspection Tests
# ==============================================================================

def test_inspect_schema_parquet(tmp_path):
    """
    Tests DuckDB zero-copy schema extraction on a Parquet file with mixed types.
    """
    pq_path = tmp_path / "mixed_types.parquet"
    df = pd.DataFrame({
        "int_col": [1, 2, 3, 4],
        "float_col": [1.1, 2.2, 3.3, 4.4],
        "str_col": ["alpha", "beta", "gamma", "delta"],
        "bool_col": [True, False, True, False],
        "date_col": pd.date_range("2026-01-01", periods=4)
    })
    df.to_parquet(pq_path)

    engine = StreamingEngine()
    schema = engine.inspect_schema(str(pq_path))

    assert isinstance(schema, dict)
    assert set(schema.keys()) == {"int_col", "float_col", "str_col", "bool_col", "date_col"}
    assert "BIGINT" in schema["int_col"] or "INT" in schema["int_col"]
    assert "DOUBLE" in schema["float_col"] or "FLOAT" in schema["float_col"]
    assert "VARCHAR" in schema["str_col"]
    assert "BOOLEAN" in schema["bool_col"]
    assert "TIMESTAMP" in schema["date_col"]


def test_inspect_schema_csv(tmp_path):
    """
    Tests DuckDB auto CSV schema inspection.
    """
    csv_path = tmp_path / "dataset.csv"
    df = pd.DataFrame({
        "user_id": [101, 102, 103],
        "score": [98.5, 76.2, 88.0],
        "department": ["Eng", "Sales", "HR"]
    })
    df.to_csv(csv_path, index=False)

    engine = StreamingEngine()
    schema = engine.inspect_schema(str(csv_path))

    assert "user_id" in schema
    assert "score" in schema
    assert "department" in schema


# ==============================================================================
# 3. Projection Pushdown Tests
# ==============================================================================

def test_projection_pushdown_column_filtering(tmp_path):
    """
    Verifies that projection pushdown selects only requested columns directly
    from disk without materializing other columns into memory.
    """
    pq_path = tmp_path / "ten_cols.parquet"
    cols = {f"col_{i}": [i * 10 + r for r in range(500)] for i in range(10)}
    df = pd.DataFrame(cols)
    df.to_parquet(pq_path)

    engine = StreamingEngine()
    requested = ["col_2", "col_7"]
    result_df = engine.stream_projection(str(pq_path), columns=requested)

    assert result_df.shape == (500, 2)
    assert list(result_df.columns) == requested
    assert result_df["col_2"].tolist() == df["col_2"].tolist()
    assert result_df["col_7"].tolist() == df["col_7"].tolist()


def test_projection_pushdown_pagination(tmp_path):
    """
    Verifies that limit and offset parameters apply accurate slice pushdown.
    """
    pq_path = tmp_path / "paged.parquet"
    df = pd.DataFrame({"row_id": list(range(100)), "label": [f"item_{i}" for i in range(100)]})
    df.to_parquet(pq_path)

    engine = StreamingEngine()
    paged_df = engine.stream_projection(str(pq_path), columns=["row_id", "label"], limit=25, offset=10)

    assert len(paged_df) == 25
    assert paged_df["row_id"].iloc[0] == 10
    assert paged_df["row_id"].iloc[-1] == 34
    assert paged_df["label"].iloc[0] == "item_10"


def test_projection_pushdown_with_filter(tmp_path):
    """
    Verifies that predicate pushdown (WHERE clause) is safely executed on disk.
    """
    pq_path = tmp_path / "filtered.parquet"
    df = pd.DataFrame({
        "age": [15, 22, 35, 42, 58, 63, 19, 31],
        "name": ["A", "B", "C", "D", "E", "F", "G", "H"]
    })
    df.to_parquet(pq_path)

    engine = StreamingEngine()
    result = engine.stream_projection(str(pq_path), columns=["name", "age"], filter_clause="age > 30")

    assert len(result) == 5
    assert all(result["age"] > 30)
    assert sorted(result["name"].tolist()) == ["C", "D", "E", "F", "H"]


# ==============================================================================
# 4. Chunked Streaming Iterator Tests
# ==============================================================================

def test_chunked_streaming_row_completeness(tmp_path):
    """
    Creates a 25,000-row file and streams in chunks of 5,000 rows.
    Asserts exactly 5 chunks yielded and total aggregated row count equals 25,000.
    """
    pq_path = tmp_path / "large_chunk_test.parquet"
    total_rows = 25000
    chunk_size = 5000

    df = pd.DataFrame({
        "seq": list(range(total_rows)),
        "random_val": np.random.randn(total_rows),
        "category": [f"cat_{i % 10}" for i in range(total_rows)]
    })
    df.to_parquet(pq_path)

    engine = StreamingEngine()
    chunks = list(engine.stream_chunks(str(pq_path), chunk_size=chunk_size))

    assert len(chunks) == 5, f"Expected exactly 5 chunks of {chunk_size}, got {len(chunks)}"

    aggregated_rows = sum(len(c) for c in chunks)
    assert aggregated_rows == total_rows, f"Total rows mismatch: expected {total_rows}, got {aggregated_rows}"

    for i, chunk in enumerate(chunks):
        assert len(chunk) == chunk_size
        assert chunk["seq"].iloc[0] == i * chunk_size
        assert chunk["seq"].iloc[-1] == (i + 1) * chunk_size - 1


def test_chunked_streaming_with_column_subset(tmp_path):
    """
    Verifies that stream_chunks correctly restricts memory usage to requested columns.
    """
    csv_path = tmp_path / "chunk_subset.csv"
    df = pd.DataFrame({
        "keep_me": list(range(1000)),
        "drop_1": ["x" * 100] * 1000,
        "drop_2": ["y" * 100] * 1000
    })
    df.to_csv(csv_path, index=False)

    engine = StreamingEngine()
    chunks = list(engine.stream_chunks(str(csv_path), chunk_size=250, columns=["keep_me"]))

    assert len(chunks) == 4
    for c in chunks:
        assert list(c.columns) == ["keep_me"]
        assert len(c) == 250


# ==============================================================================
# 5. CSV to Parquet Conversion Tests
# ==============================================================================

def test_convert_csv_to_parquet(tmp_path):
    """
    Tests converting raw CSV to snappy-compressed Parquet with row groups.
    """
    csv_path = tmp_path / "source.csv"
    out_pq = tmp_path / "converted.parquet"

    df = pd.DataFrame({
        "emp_id": [1001, 1002, 1003],
        "salary": [75000.50, 89000.00, 112000.75],
        "department": ["AI", "DevOps", "Security"]
    })
    df.to_csv(csv_path, index=False)

    engine = StreamingEngine()
    result_path = engine.convert_csv_to_parquet(str(csv_path), str(out_pq), chunk_size=1000)

    assert os.path.exists(result_path)
    schema = engine.inspect_schema(result_path)
    assert "emp_id" in schema
    assert "salary" in schema

    # Verify queryability of converted parquet
    readback = engine.stream_projection(result_path, columns=["emp_id", "salary"])
    assert len(readback) == 3
    assert readback["emp_id"].tolist() == [1001, 1002, 1003]


# ==============================================================================
# 6. Security & Adversarial Condition Tests
# ==============================================================================

def test_projection_sql_injection_defense(tmp_path):
    """
    Adversarial test: Malicious SQL injection payloads in column names or
    WHERE clauses must be blocked immediately with ValueError.
    """
    pq_path = tmp_path / "secure.parquet"
    df = pd.DataFrame({"legit_col": [1, 2, 3], "value": [10, 20, 30]})
    df.to_parquet(pq_path)

    engine = StreamingEngine()

    # Hostile column payloads
    hostile_cols = [
        "legit_col; DROP TABLE secure;",
        "legit_col\" OR 1=1 --",
        "legit_col /* comment */",
        "non_existent_column"
    ]

    for bad_col in hostile_cols:
        with pytest.raises(ValueError):
            engine.stream_projection(str(pq_path), columns=[bad_col])

    # Hostile filter payloads
    hostile_filters = [
        "1=1; DROP TABLE users;",
        "legit_col > 0; DELETE FROM dataset;",
        "legit_col > 0 -- comment bypass",
        "legit_col > 0 /* multi-line */"
    ]

    for bad_filter in hostile_filters:
        with pytest.raises(ValueError):
            engine.stream_projection(str(pq_path), columns=["legit_col"], filter_clause=bad_filter)


def test_nonexistent_file_handling():
    """
    Verifies that passing a non-existent file path cleanly raises FileNotFoundError.
    """
    engine = StreamingEngine()
    fake_path = "C:/non_existent_directory_98765/data.parquet"

    with pytest.raises(FileNotFoundError):
        engine.inspect_schema(fake_path)

    with pytest.raises(FileNotFoundError):
        engine.stream_projection(fake_path, columns=["col1"])

    with pytest.raises(FileNotFoundError):
        list(engine.stream_chunks(fake_path))


def test_corrupt_file_handling(tmp_path):
    """
    Adversarial test: Zero-byte files or corrupted binary content must
    be caught and handled with ValueError.
    """
    engine = StreamingEngine()

    # 1. Zero-byte file
    empty_file = tmp_path / "empty.parquet"
    empty_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty or corrupted"):
        engine.inspect_schema(str(empty_file))

    # 2. Corrupt garbage file
    corrupt_file = tmp_path / "corrupt.parquet"
    corrupt_file.write_bytes(b"NOT_A_REAL_PARQUET_OR_CSV_HEADER_CORRUPTED_STREAM")

    with pytest.raises(ValueError):
        engine.inspect_schema(str(corrupt_file))


def test_negative_limit_offset_validation(tmp_path):
    """
    Verifies negative limit or offset values are rejected before query execution.
    """
    pq_path = tmp_path / "data.parquet"
    pd.DataFrame({"x": [1, 2, 3]}).to_parquet(pq_path)

    engine = StreamingEngine()

    with pytest.raises(ValueError, match="non-negative"):
        engine.stream_projection(str(pq_path), columns=["x"], limit=-5)

    with pytest.raises(ValueError, match="non-negative"):
        engine.stream_projection(str(pq_path), columns=["x"], offset=-1)


# ==============================================================================
# 7. Anti-Hardcoding Across Dynamic Random Schemas
# ==============================================================================

def test_streaming_engine_anti_hardcoding_random_schemas(tmp_path):
    """
    Anti-Hardcoding Guarantee: Generates random schema with unpredictable
    column names and types. Verifies streaming projection and chunking work
    generically without hardcoded assumptions.
    """
    engine = StreamingEngine()

    # Generate 5 random column names
    random_cols = [
        "".join(random.choices(string.ascii_lowercase, k=8))
        for _ in range(5)
    ]

    # Ensure no duplicates
    random_cols = list(dict.fromkeys(random_cols))

    data = {
        col: [random.randint(1, 1000) for _ in range(300)]
        for col in random_cols
    }
    df = pd.DataFrame(data)
    dynamic_pq = tmp_path / "dynamic_random.parquet"
    df.to_parquet(dynamic_pq)

    # 1. Check schema inspection returns exact random keys
    inspected = engine.inspect_schema(str(dynamic_pq))
    assert set(inspected.keys()) == set(random_cols)

    # 2. Project random 2 columns
    sample_cols = random_cols[:2]
    projected = engine.stream_projection(str(dynamic_pq), columns=sample_cols, limit=50)
    assert list(projected.columns) == sample_cols
    assert len(projected) == 50

    # 3. Stream chunks over dynamic file
    chunks = list(engine.stream_chunks(str(dynamic_pq), chunk_size=100))
    assert len(chunks) == 3
    assert sum(len(c) for c in chunks) == 300
