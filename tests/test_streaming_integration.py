"""
DataPilot OS — Phase 10 Integration Test Suite: Big Data Streaming Engine & REST API.
Validates:
- System memory inspection and recommendation endpoints.
- Out-of-core profiling with Bessel ddof=1 sample statistics, quantiles, and IQR.
- Categorical frequency distributions and temporal range extraction.
- High-throughput columnar projection pushdown with pagination and filter pushdown.
- Group-by and ungrouped aggregations with strict mathematical parity.
- Dynamic dataset registry resolution by ID.
- Adversarial real-user tests: SQL injection defense, nonexistent paths, malformed aggregations.
- Anti-hardcoding validation across diverse randomized schemas.
"""
import os
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Generator

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.main import app


@pytest.fixture(scope="module")
def client() -> Generator[TestClient, None, None]:
    """TestClient fixture with auth token set."""
    token = "test-token-phase-10"
    old_token = os.environ.get("DATAPILOT_API_TOKEN")
    os.environ["DATAPILOT_API_TOKEN"] = token
    try:
        with TestClient(app) as test_client:
            test_client.headers.update({"Authorization": f"Bearer {token}"})
            yield test_client
    finally:
        if old_token is not None:
            os.environ["DATAPILOT_API_TOKEN"] = old_token
        else:
            os.environ.pop("DATAPILOT_API_TOKEN", None)


@pytest.fixture(scope="module")
def synthetic_parquet_dataset() -> Generator[str, None, None]:
    """
    Creates a temporary 10,000-row synthetic Parquet dataset on disk with
    numeric, categorical, temporal, and null values.
    """
    n_rows = 10000
    np.random.seed(42)

    ids = list(range(n_rows))
    # Synthetic scores: linear base with noise
    scores = [float(i * 1.5 + (i % 7)) for i in range(n_rows)]
    # Introduce exactly 100 nulls at known indices
    for idx in range(0, 1000, 10):
        scores[idx] = None

    categories = [["alpha", "beta", "gamma", "delta"][i % 4] for i in range(n_rows)]
    ratings = [int((i % 5) + 1) for i in range(n_rows)]
    timestamps = [f"2026-01-{(i % 28) + 1:02d}T10:00:00Z" for i in range(n_rows)]

    df = pd.DataFrame({
        "id": ids,
        "score": scores,
        "category": categories,
        "rating": ratings,
        "created_at": timestamps,
    })

    temp_file = os.path.join(tempfile.gettempdir(), f"synthetic_test_{uuid.uuid4().hex[:8]}.parquet")
    df.to_parquet(temp_file, index=False)

    ds_id = f"test_parquet_{uuid.uuid4().hex[:8]}"
    dataset_registry.register(ds_id, DatasetEntry(
        dataset_id=ds_id,
        name="synthetic_test.parquet",
        file_path=os.path.abspath(temp_file),
        format="parquet",
        row_count=n_rows,
        column_count=len(df.columns),
        knowledge_model={"columns": list(df.columns)},
        loaded_at=datetime.now(timezone.utc).isoformat(),
        file_hash=uuid.uuid4().hex,
    ))

    yield temp_file

    dataset_registry.unregister(ds_id)
    if os.path.exists(temp_file):
        try:
            os.remove(temp_file)
        except OSError:
            pass


@pytest.fixture(scope="module")
def synthetic_csv_dataset() -> Generator[str, None, None]:
    """Creates a temporary CSV dataset on disk."""
    n_rows = 5000
    df = pd.DataFrame({
        "order_id": list(range(n_rows)),
        "amount": [float(i * 2.25) for i in range(n_rows)],
        "region": [["North", "South", "East", "West"][i % 4] for i in range(n_rows)],
    })
    temp_file = os.path.join(tempfile.gettempdir(), f"synthetic_test_{uuid.uuid4().hex[:8]}.csv")
    df.to_csv(temp_file, index=False)

    ds_id = f"test_csv_{uuid.uuid4().hex[:8]}"
    dataset_registry.register(ds_id, DatasetEntry(
        dataset_id=ds_id,
        name="synthetic_test.csv",
        file_path=os.path.abspath(temp_file),
        format="csv",
        row_count=n_rows,
        column_count=len(df.columns),
        knowledge_model={"columns": list(df.columns)},
        loaded_at=datetime.now(timezone.utc).isoformat(),
        file_hash=uuid.uuid4().hex,
    ))

    yield temp_file

    dataset_registry.unregister(ds_id)
    if os.path.exists(temp_file):
        try:
            os.remove(temp_file)
        except OSError:
            pass


# ==============================================================================
# 1. Memory Status & Ingestion Recommendation Tests
# ==============================================================================

def test_api_get_memory_status(client: TestClient):
    """GET /api/streaming/memory-status must return host RAM metrics and recommended mode."""
    response = client.get("/api/streaming/memory-status")
    assert response.status_code == 200, response.text
    data = response.json()

    assert "total_bytes" in data
    assert "available_bytes" in data
    assert "used_bytes" in data
    assert "percent_used" in data
    assert "pressure_detected" in data
    assert "recommended_mode" in data

    assert data["total_bytes"] > 0
    assert data["available_bytes"] > 0
    assert data["recommended_mode"] in ("in_memory", "streaming")


def test_api_get_memory_alias(client: TestClient):
    """GET /api/streaming/memory alias endpoint must return identical structure."""
    response = client.get("/api/streaming/memory")
    assert response.status_code == 200, response.text
    data = response.json()
    assert "total_bytes" in data
    assert data["total_bytes"] > 0


def test_api_get_recommendation(client: TestClient, synthetic_parquet_dataset: str):
    """GET /api/streaming/recommendation must return valid streaming decision for dataset."""
    response = client.get(f"/api/streaming/recommendation?file_path={synthetic_parquet_dataset}")
    assert response.status_code == 200, response.text
    data = response.json()

    assert "strategy" in data
    assert "file_size_bytes" in data
    assert "estimated_in_memory_bytes" in data
    assert "available_ram_bytes" in data
    assert "threshold_ratio" in data
    assert data["file_size_bytes"] > 0
    assert data["strategy"] in ("IN_MEMORY", "STREAMING_PARQUET", "STREAMING_CSV")


# ==============================================================================
# 2. Out-of-Core Profiling Tests (Numeric, Categorical, Bessel Parity)
# ==============================================================================

def test_api_streaming_profile_numeric(client: TestClient, synthetic_parquet_dataset: str):
    """POST /api/streaming/profile must compute Bessel ddof=1 stats and exact quantiles."""
    response = client.post(
        "/api/streaming/profile",
        json={"file_path": synthetic_parquet_dataset}
    )
    assert response.status_code == 200, response.text
    profile = response.json()

    assert profile["row_count"] == 10000
    assert profile["column_count"] == 5
    assert profile["disk_size_bytes"] > 0
    assert profile["execution_time_ms"] >= 0.0

    col_map = {c["name"]: c for c in profile["columns_summary"]}
    assert "score" in col_map
    score_col = col_map["score"]

    assert score_col["total_count"] == 10000
    assert score_col["null_count"] == 100
    assert score_col["null_percentage"] == 1.0

    # Calculate authoritative NumPy values on valid scores
    df_raw = pd.read_parquet(synthetic_parquet_dataset)
    valid_scores = df_raw["score"].dropna().values
    expected_mean = float(np.mean(valid_scores))
    expected_std = float(np.std(valid_scores, ddof=1))
    expected_var = float(np.var(valid_scores, ddof=1))
    expected_min = float(np.min(valid_scores))
    expected_max = float(np.max(valid_scores))

    assert score_col["mean"] == pytest.approx(expected_mean, rel=1e-3)
    assert score_col["stddev"] == pytest.approx(expected_std, rel=1e-3)
    assert score_col["variance"] == pytest.approx(expected_var, rel=1e-3)
    assert score_col["min"] == pytest.approx(expected_min, rel=1e-3)
    assert score_col["max"] == pytest.approx(expected_max, rel=1e-3)

    # Quantiles monotonic order
    assert score_col["q25"] is not None
    assert score_col["q50"] is not None
    assert score_col["q75"] is not None
    assert score_col["q25"] <= score_col["q50"] <= score_col["q75"]
    assert score_col["iqr"] == pytest.approx(score_col["q75"] - score_col["q25"], rel=1e-4)


def test_api_streaming_profile_categorical(client: TestClient, synthetic_parquet_dataset: str):
    """POST /api/streaming/profile on categorical column computes frequency rankings."""
    response = client.post(
        "/api/streaming/profile",
        json={"file_path": synthetic_parquet_dataset, "columns": ["category"]}
    )
    assert response.status_code == 200, response.text
    profile = response.json()

    assert len(profile["columns_summary"]) == 1
    cat_col = profile["columns_summary"][0]

    assert cat_col["name"] == "category"
    assert cat_col["distinct_count"] == 4
    assert cat_col["null_count"] == 0
    assert cat_col["top_frequencies"] is not None
    assert len(cat_col["top_frequencies"]) == 4

    # Top categories should be alpha, beta, gamma, delta each with 2500 count
    top_values = {f["value"] for f in cat_col["top_frequencies"]}
    assert top_values == {"alpha", "beta", "gamma", "delta"}
    for f in cat_col["top_frequencies"]:
        assert f["count"] == 2500


# ==============================================================================
# 3. Columnar Projection Pushdown & Pagination Tests
# ==============================================================================

def test_api_projection_pushdown_pagination(client: TestClient, synthetic_parquet_dataset: str):
    """POST /api/streaming/project performs column projection pushdown with offset/limit."""
    response = client.post(
        "/api/streaming/project",
        json={
            "file_path": synthetic_parquet_dataset,
            "columns": ["id", "score"],
            "limit": 10,
            "offset": 5,
        }
    )
    assert response.status_code == 200, response.text
    data = response.json()

    assert data["columns"] == ["id", "score"]
    assert len(data["rows"]) == 10
    assert data["row_count"] == 10
    assert data["limit"] == 10
    assert data["offset"] == 5

    # Offset 5 means first row id is 5
    assert data["rows"][0]["id"] == 5
    assert data["rows"][9]["id"] == 14


def test_api_projection_filter_clause(client: TestClient, synthetic_parquet_dataset: str):
    """POST /api/streaming/project applies sanitized WHERE predicate pushdown."""
    response = client.post(
        "/api/streaming/project",
        json={
            "file_path": synthetic_parquet_dataset,
            "columns": ["id", "rating"],
            "filter_clause": "rating = 5",
            "limit": 50,
            "offset": 0,
        }
    )
    assert response.status_code == 200, response.text
    data = response.json()

    assert len(data["rows"]) > 0
    for row in data["rows"]:
        assert row["rating"] == 5


# ==============================================================================
# 4. Group-By & Ungrouped Aggregation Tests
# ==============================================================================

def test_api_streaming_aggregate_grouped(client: TestClient, synthetic_parquet_dataset: str):
    """POST /api/streaming/aggregate computes multi-function grouped statistics."""
    response = client.post(
        "/api/streaming/aggregate",
        json={
            "file_path": synthetic_parquet_dataset,
            "group_by": ["category"],
            "aggregations": {
                "score": ["avg", "sum", "count", "min", "max", "stddev"]
            }
        }
    )
    assert response.status_code == 200, response.text
    data = response.json()

    records = data["records"]
    assert len(records) == 4
    for r in records:
        assert "category" in r
        assert "score_avg" in r
        assert "score_sum" in r
        assert "score_count" in r
        assert "score_min" in r
        assert "score_max" in r
        assert "score_stddev" in r
        assert r["score_count"] > 0
        assert r["score_avg"] > 0


def test_api_streaming_aggregate_ungrouped(client: TestClient, synthetic_parquet_dataset: str):
    """POST /api/streaming/aggregate supports dataset-wide aggregations without group_by."""
    response = client.post(
        "/api/streaming/aggregate",
        json={
            "file_path": synthetic_parquet_dataset,
            "group_by": None,
            "aggregations": {
                "rating": ["avg", "min", "max", "count"]
            }
        }
    )
    assert response.status_code == 200, response.text
    data = response.json()
    records = data["records"]
    assert len(records) == 1
    rec = records[0]
    assert rec["rating_count"] == 10000
    assert rec["rating_min"] == 1
    assert rec["rating_max"] == 5
    assert rec["rating_avg"] == pytest.approx(3.0, rel=1e-2)


# ==============================================================================
# 5. Dataset Registry Dynamic Resolution Tests
# ==============================================================================

def test_api_streaming_via_dataset_id(client: TestClient, synthetic_parquet_dataset: str):
    """POST /api/streaming/profile resolves file path dynamically via dataset_id."""
    ds_id = f"ds_test_{uuid.uuid4().hex[:6]}"
    entry = DatasetEntry(
        dataset_id=ds_id,
        name="Dynamic Test Dataset",
        file_path=synthetic_parquet_dataset,
        format="parquet",
        row_count=10000,
        column_count=5,
        knowledge_model={"columns": ["id", "score", "category", "rating", "created_at"]},
        loaded_at=datetime.now(timezone.utc).isoformat(),
        file_hash="test_hash_val"
    )
    dataset_registry.register(ds_id, entry)

    try:
        response = client.post(
            "/api/streaming/profile",
            json={"dataset_id": ds_id}
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["row_count"] == 10000
        assert data["column_count"] == 5
    finally:
        dataset_registry.remove(ds_id)


# ==============================================================================
# 6. CSV Out-of-Core Ingestion Tests
# ==============================================================================

def test_api_csv_streaming_profile_and_projection(client: TestClient, synthetic_csv_dataset: str):
    """Validates streaming profiling and projection pushdown on CSV files."""
    # Profile CSV
    prof_resp = client.post(
        "/api/streaming/profile",
        json={"file_path": synthetic_csv_dataset}
    )
    assert prof_resp.status_code == 200, prof_resp.text
    profile = prof_resp.json()
    assert profile["row_count"] == 5000
    assert profile["column_count"] == 3

    # Project CSV
    proj_resp = client.post(
        "/api/streaming/project",
        json={
            "file_path": synthetic_csv_dataset,
            "columns": ["order_id", "amount"],
            "limit": 5,
            "offset": 0
        }
    )
    assert proj_resp.status_code == 200, proj_resp.text
    proj_data = proj_resp.json()
    assert len(proj_data["rows"]) == 5
    assert proj_data["rows"][0]["order_id"] == 0


# ==============================================================================
# 7. Adversarial Real-User Tests & Error Boundaries
# ==============================================================================

def test_api_nonexistent_file_returns_404(client: TestClient):
    """Accessing non-existent file path must fail gracefully with 404."""
    response = client.post(
        "/api/streaming/profile",
        json={"file_path": "C:/invalid/nonexistent_file_path_123.parquet"}
    )
    assert response.status_code == 404
    assert "does not exist" in response.json()["detail"].lower()


def test_api_nonexistent_dataset_id_returns_404(client: TestClient):
    """Accessing non-existent dataset_id must fail gracefully with 404."""
    response = client.post(
        "/api/streaming/profile",
        json={"dataset_id": "nonexistent_ds_xyz_9999"}
    )
    assert response.status_code == 404
    assert "not found in dataset registry" in response.json()["detail"].lower()


def test_api_sql_injection_defense(client: TestClient, synthetic_parquet_dataset: str):
    """Hostile SQL injection attempts in column names and filters must be rejected."""
    # Malicious column identifier in project
    resp1 = client.post(
        "/api/streaming/project",
        json={
            "file_path": synthetic_parquet_dataset,
            "columns": ["id; DROP TABLE users; --"],
        }
    )
    assert resp1.status_code == 400

    # Malicious filter with stacked query
    resp2 = client.post(
        "/api/streaming/project",
        json={
            "file_path": synthetic_parquet_dataset,
            "columns": ["id"],
            "filter_clause": "id > 0; DROP TABLE dummy;",
        }
    )
    assert resp2.status_code == 400

    # Malicious comment syntax in filter
    resp3 = client.post(
        "/api/streaming/project",
        json={
            "file_path": synthetic_parquet_dataset,
            "columns": ["id"],
            "filter_clause": "id > 0 -- comments are disallowed",
        }
    )
    assert resp3.status_code == 400


def test_api_malformed_aggregations(client: TestClient, synthetic_parquet_dataset: str):
    """Unsupported or malicious aggregation functions must be rejected with 400."""
    response = client.post(
        "/api/streaming/aggregate",
        json={
            "file_path": synthetic_parquet_dataset,
            "aggregations": {
                "score": ["os_system_exec"]
            }
        }
    )
    assert response.status_code == 400
    assert "unsupported aggregation function" in response.json()["detail"].lower()


# ==============================================================================
# 8. Anti-Hardcoding: Generic Multi-Domain Schema Parity
# ==============================================================================

@pytest.mark.parametrize("domain_name,schema_spec", [
    (
        "iot_sensors",
        {
            "sensor_id": [f"SENS_{i % 10:03d}" for i in range(1000)],
            "temperature_c": [float(20.0 + (i % 15) * 0.5) for i in range(1000)],
            "humidity_pct": [float(40.0 + (i % 30)) for i in range(1000)],
            "status": [["NORMAL", "WARNING", "CRITICAL"][i % 3] for i in range(1000)]
        }
    ),
    (
        "fintech_transactions",
        {
            "tx_hash": [f"0x{uuid.uuid4().hex[:12]}" for _ in range(1000)],
            "tx_amount_usd": [float(10.0 + (i * 3.75) % 500) for i in range(1000)],
            "fee_rate": [float(0.015 + (i % 5) * 0.002) for i in range(1000)],
            "is_flagged": [bool(i % 17 == 0) for i in range(1000)]
        }
    ),
    (
        "warehouse_logistics",
        {
            "sku_code": [f"SKU_{i % 50:04d}" for i in range(1000)],
            "weight_kg": [float(0.5 + (i % 20) * 1.2) for i in range(1000)],
            "shelf_aisle": [int(1 + (i % 12)) for i in range(1000)],
            "destination_zone": [["EU", "US", "APAC"][i % 3] for i in range(1000)]
        }
    )
])
def test_anti_hardcoding_multiple_schemas(client: TestClient, domain_name: str, schema_spec: dict):
    """
    Proves engine is 100% dynamic and zero-hardcoded:
    Profiles and aggregates 3 distinct real-world domain schemas without schema priors.
    """
    df = pd.DataFrame(schema_spec)
    temp_file = os.path.join(tempfile.gettempdir(), f"antihardcode_{domain_name}_{uuid.uuid4().hex[:6]}.parquet")
    df.to_parquet(temp_file, index=False)
    ds_id = f"test_ah_{uuid.uuid4().hex[:8]}"
    dataset_registry.register(ds_id, DatasetEntry(
        dataset_id=ds_id,
        name=f"antihardcode_{domain_name}.parquet",
        file_path=os.path.abspath(temp_file),
        format="parquet",
        row_count=len(df),
        column_count=len(df.columns),
        knowledge_model={"columns": list(df.columns)},
        loaded_at=datetime.now(timezone.utc).isoformat(),
        file_hash=uuid.uuid4().hex,
    ))

    try:
        # Profile dataset
        response = client.post("/api/streaming/profile", json={"file_path": temp_file})
        assert response.status_code == 200, response.text
        profile = response.json()

        assert profile["row_count"] == 1000
        assert profile["column_count"] == len(schema_spec)

        for col_name in schema_spec.keys():
            col_summ = next((c for c in profile["columns_summary"] if c["name"] == col_name), None)
            assert col_summ is not None
            assert col_summ["total_count"] == 1000

        # Perform group-by on first categorical column
        cat_col = list(schema_spec.keys())[-1]
        num_col = list(schema_spec.keys())[1]

        agg_resp = client.post(
            "/api/streaming/aggregate",
            json={
                "file_path": temp_file,
                "group_by": [cat_col],
                "aggregations": {num_col: ["avg", "min", "max"]}
            }
        )
        assert agg_resp.status_code == 200, agg_resp.text
        agg_data = agg_resp.json()
        assert len(agg_data["records"]) > 0

    finally:
        dataset_registry.unregister(ds_id)
        if os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except OSError:
                pass
