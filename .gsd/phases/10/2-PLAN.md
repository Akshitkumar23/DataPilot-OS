---
phase: 10
plan: 2
wave: 2
depends_on: ["1"]
files_modified:
  - backend/ds_engine/streaming_engine.py
  - backend/api/streaming_routes.py
  - backend/main.py
  - tests/test_streaming_integration.py
autonomous: true
gap_closure: false

must_haves:
  truths:
    - "Streaming aggregator calculates summary statistics, Bessel-corrected sample variance/stddev (ddof=1), and quartiles directly on disk files via DuckDB without loading full datasets into Pandas RAM"
    - "Streaming profiler computes complete dataset summaries including row counts, null counts, and categorical distributions out-of-core"
    - "FastAPI streaming router exposes endpoints for memory status, out-of-core profiling, column projections, and group-by aggregations"
    - "Streaming router is registered in backend/main.py with authentication dependency"
  artifacts:
    - "backend/ds_engine/streaming_engine.py extended with StreamingAggregator and StreamingProfiler"
    - "backend/api/streaming_routes.py exists and registered in backend/main.py"
    - "tests/test_streaming_integration.py passes 100% of integration tests"
---

# Plan 10.2: Big Data Aggregations & Out-of-Core Profiler Integration

## Objective
Extend the streaming engine with high-throughput out-of-core summary statistics, quantiles, and group-by aggregations (`backend/ds_engine/streaming_engine.py`), expose these capabilities through a dedicated FastAPI router (`backend/api/streaming_routes.py` registered in `backend/main.py`), and seamlessly resolve datasets from `dataset_registry`. This allows DataPilot OS to profile and aggregate 5GB–50GB Parquet and CSV datasets in sub-second to low-second times with bounded RAM usage. Verify the end-to-end API lifecycle with an integration test suite (`tests/test_streaming_integration.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 3: Out-of-Core Big Data Engine & DuckDB Streaming Projection)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 10: Big Data Aggregations & Out-of-Core Profiler)
- [backend/ds_engine/streaming_engine.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/ds_engine/streaming_engine.py) (Phase 10.1 Streaming Engine & Memory Guard)
- [backend/main.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/main.py) (FastAPI app router configuration)
- [backend/core/dataset_registry.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/core/dataset_registry.py) (Dataset resolution by ID)
- [backend/sql_engine/duckdb_manager.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/sql_engine/duckdb_manager.py) (JSON serialization sanitizer)

## Tasks

<task type="auto">
  <name>Implement Fast Out-of-Core Summary Statistics & Streaming Profiler</name>
  <files>
    backend/ds_engine/streaming_engine.py
  </files>
  <action>
    Add out-of-core aggregation and profiling capabilities to `backend/ds_engine/streaming_engine.py` using DuckDB streaming SQL.

    Steps:
    1. Define typed Pydantic models:
       - `StreamingColumnSummary`: `name` (str), `data_type` (str), `total_count` (int), `null_count` (int), `null_percentage` (float), `distinct_count` (Optional[int]), `mean` (Optional[float]), `stddev` (Optional[float]), `variance` (Optional[float]), `min` (Optional[Any]), `max` (Optional[Any]), `q25` (Optional[float]), `q50` (Optional[float]), `q75` (Optional[float]), `iqr` (Optional[float]), `top_frequencies` (Optional[List[Dict[str, Any]]]).
       - `StreamingDatasetProfile`: `file_path` (str), `dataset_name` (str), `row_count` (int), `column_count` (int), `columns_summary` (List[StreamingColumnSummary]), `disk_size_bytes` (int), `estimated_ram_bytes` (int), `execution_time_ms` (float).
       - `AggregateRequest`: `file_path` (Optional[str]), `dataset_id` (Optional[str]), `group_by` (Optional[List[str]]), `aggregations` (Dict[str, List[str]]), `filter_clause` (Optional[str]).
    2. Implement `StreamingAggregator`:
       - `compute_column_summary(file_path: str, columns: Optional[List[str]] = None) -> StreamingDatasetProfile`:
         * Inspects schema to identify numeric, string/categorical, and temporal columns.
         * Runs out-of-core DuckDB SQL aggregations directly against file path (`read_parquet` or `read_csv_auto`):
           - Row count: `COUNT(*)`
           - For numeric columns: `COUNT(col)`, `AVG(col)`, `VAR_SAMP(col)`, `STDDEV_SAMP(col)`, `MIN(col)`, `MAX(col)`, `QUANTILE_CONT(col, [0.25, 0.5, 0.75])`.
           - Note: DuckDB's `VAR_SAMP` and `STDDEV_SAMP` natively enforce Bessel's sample correction ($ddof=1$), adhering to DataPilot OS's core deterministic mathematical standard.
           - For categorical columns: `COUNT(DISTINCT col)`, and top 10 frequencies via `SELECT col, COUNT(*) AS count GROUP BY col ORDER BY count DESC LIMIT 10`.
           - For temporal columns: `MIN(col)`, `MAX(col)`.
         * Sanitizes all metrics with `sanitize_value_for_json` (handling NaN, inf, NumPy types).
       - `compute_group_aggregations(file_path: str, group_by: Optional[List[str]], aggregations: Dict[str, List[str]], filter_clause: Optional[str] = None) -> List[Dict[str, Any]]`:
         * Builds safe grouped aggregation query (e.g. `SELECT "cat", AVG("price") AS "price_avg", SUM("price") AS "price_sum" FROM ... GROUP BY "cat"`).
         * Supports common aggregators: `avg`, `mean`, `sum`, `min`, `max`, `count`, `stddev`, `variance`.
         * Enforces identifier quoting on all column and alias names to prevent SQL injection.
         * Returns JSON-safe records.

    AVOID: Loading whole dataset into Pandas to compute `df.describe()`; compute all statistics in DuckDB out-of-core.
    USE: Bessel-corrected sample statistics (`STDDEV_SAMP` / `VAR_SAMP`) and deterministic JSON sanitization.
  </action>
  <verify>
    python -c "from backend.ds_engine.streaming_engine import StreamingAggregator; print('StreamingAggregator successfully imported')"
  </verify>
  <done>
    `StreamingAggregator` computes out-of-core column summaries, Bessel-corrected statistics ($ddof=1$), quantiles, and grouped aggregations directly on disk files with sub-second execution.
  </done>
</task>

<task type="auto">
  <name>Implement Streaming REST API Router and Register in Main Application</name>
  <files>
    backend/api/streaming_routes.py
    backend/main.py
  </files>
  <action>
    Create `backend/api/streaming_routes.py` with full REST API endpoints for memory status, streaming profiling, projection pushdown, and grouped aggregations, and register it in `backend/main.py`.

    Steps:
    1. Create `backend/api/streaming_routes.py`:
       - Define `router = APIRouter(prefix="/api/streaming", tags=["streaming"])`.
       - Helper `_resolve_target_file(file_path: Optional[str], dataset_id: Optional[str]) -> Tuple[str, str]`:
         * Resolves disk file path: if `dataset_id` is supplied, queries `dataset_registry.get(dataset_id)` and retrieves `entry.file_path`. If `file_path` is supplied directly, verifies existence on disk.
         * Raises 404 if dataset or file does not exist.
       - Endpoints:
         * `GET /api/streaming/memory-status`: Calls `MemoryGuard.get_memory_status()` and returns `SystemMemoryInfo` with `recommended_mode` (`"in_memory"` or `"streaming"`).
         * `POST /api/streaming/profile`: Body `{ "file_path": Optional[str], "dataset_id": Optional[str], "columns": Optional[List[str]] }`. Calls `StreamingAggregator.compute_column_summary(...)`. Returns `StreamingDatasetProfile`.
         * `POST /api/streaming/project`: Body `{ "file_path": Optional[str], "dataset_id": Optional[str], "columns": List[str], "limit": int = 50, "offset": int = 0, "filter_clause": Optional[str] }`. Validates column names against schema to prevent injection. Calls `StreamingEngine.stream_projection(...)`. Returns `{ "columns": [...], "rows": [...], "limit": limit, "offset": offset, "row_count": len(rows) }`.
         * `POST /api/streaming/aggregate`: Body `{ "file_path": Optional[str], "dataset_id": Optional[str], "group_by": Optional[List[str]], "aggregations": Dict[str, List[str]], "filter_clause": Optional[str] }`. Validates aggregators against whitelist (`{"avg", "mean", "sum", "min", "max", "count", "stddev", "variance"}`). Calls `StreamingAggregator.compute_group_aggregations(...)`. Returns `{ "records": [...], "count": len(records) }`.
    2. Register router in `backend/main.py`:
       - Import: `from backend.api.streaming_routes import router as streaming_router`.
       - Register: `app.include_router(streaming_router, dependencies=[Depends(verify_token)])`.

    AVOID: Unvalidated SQL interpolation; whitelist all aggregation functions and quote column identifiers.
    USE: `verify_token` dependency to maintain security parity with all other API routers.
  </action>
  <verify>
    python -c "from backend.api.streaming_routes import router as streaming_router; from backend.main import app; print('Streaming router registered successfully')"
  </verify>
  <done>
    `backend/api/streaming_routes.py` is implemented and registered in `backend/main.py`, providing secure out-of-core streaming endpoints.
  </done>
</task>

<task type="auto">
  <name>Author Comprehensive Integration Test Suite for Out-of-Core Big Data API</name>
  <files>
    tests/test_streaming_integration.py
  </files>
  <action>
    Write a comprehensive pytest integration test suite in `tests/test_streaming_integration.py` validating the complete streaming API lifecycle via FastAPI `TestClient(app)`.

    Steps:
    1. Set up clean test fixtures with `TestClient(app)` and synthetic multi-column Parquet and CSV files on disk (10,000+ rows with numeric, string, date, null, and outlier values).
    2. Test memory status endpoint:
       - `test_api_get_memory_status`: Calls `GET /api/streaming/memory-status`, asserts 200 OK, valid memory numbers (`total_bytes > 0`), and `recommended_mode` in `["in_memory", "streaming"]`.
    3. Test streaming profile endpoint:
       - `test_api_streaming_profile_numeric`: Calls `POST /api/streaming/profile`, verifies `mean`, `stddev`, `min`, `max`, and quantiles match mathematical definitions ($ddof=1$ sample variance).
       - `test_api_streaming_profile_categorical`: Calls `POST /api/streaming/profile` on categorical columns, verifies `distinct_count` and `top_frequencies` rankings.
    4. Test projection pushdown endpoint:
       - `test_api_projection_pushdown_pagination`: Calls `POST /api/streaming/project` with `columns=["id", "score"]`, `limit=10`, `offset=5`, asserts returned DataFrame has exactly 2 columns and 10 rows.
    5. Test group-by aggregation endpoint:
       - `test_api_streaming_aggregate_grouped`: Calls `POST /api/streaming/aggregate` with `group_by=["category"]` and `aggregations={"score": ["avg", "sum", "count"]}`, verifies correct group aggregates.
    6. Test dataset registry resolution:
       - `test_api_streaming_via_dataset_id`: Registers a dataset in `dataset_registry`, calls `POST /api/streaming/profile` using `dataset_id`, verifies seamless path resolution.
    7. Test adversarial conditions & error handling:
       - `test_api_nonexistent_file_returns_404`: Passes invalid file path, verifies 404 Not Found with structured error detail.
       - `test_api_sql_injection_defense`: Attempts SQL injection in column names (`"col; DROP TABLE;"`) and group_by, verifies 400 Bad Request or validation failure.
       - `test_api_malformed_aggregations`: Passes unauthorized aggregator function (e.g. `"os.system"`), verifies 400 Bad Request.
       - `test_anti_hardcoding_multiple_schemas`: Generates 3 randomized domain datasets (e.g. sensor readings, finance transactions, inventory records) and verifies streaming profile operates generically.

    AVOID: Mocking backend endpoints; test real HTTP calls through FastAPI `TestClient(app)` with real Parquet and CSV files.
    USE: Pytest assertions with numerical tolerance checks (`pytest.approx`) for floating-point calculations.
  </action>
  <verify>
    pytest tests/test_streaming_integration.py -v
  </verify>
  <done>
    `tests/test_streaming_integration.py` passes 100% of integration tests with real API calls, real DuckDB streaming queries, and adversarial testing.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `StreamingAggregator` computes out-of-core summary statistics, Bessel $ddof=1$ stddev, and quantiles directly from disk files.
- [ ] `backend/api/streaming_routes.py` is implemented with `/api/streaming/memory-status`, `/api/streaming/profile`, `/api/streaming/project`, and `/api/streaming/aggregate`.
- [ ] Router is registered in `backend/main.py` with `verify_token` authentication.
- [ ] SQL injection payloads and invalid aggregation functions are safely rejected.
- [ ] `tests/test_streaming_integration.py` passes 100% with real temporary Parquet and CSV files.

## Success Criteria
- [ ] All 3 tasks verified passing
- [ ] Must-haves confirmed
- [ ] No regressions in existing test suite
