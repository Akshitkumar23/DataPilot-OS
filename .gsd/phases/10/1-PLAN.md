---
phase: 10
plan: 1
wave: 1
depends_on: []
files_modified:
  - backend/ds_engine/streaming_engine.py
  - tests/test_streaming_engine.py
autonomous: true
gap_closure: false

must_haves:
  truths:
    - "Memory guard dynamically queries physical system RAM and detects memory pressure against a 40% RAM threshold"
    - "Streaming engine executes DuckDB zero-copy queries against Parquet and CSV files on disk without loading full datasets into Pandas RAM"
    - "Projection pushdown selectively loads only requested columns with bounded memory footprint"
    - "Chunked stream iterator yields batched DataFrames for memory-constrained dataset iteration"
  artifacts:
    - "backend/ds_engine/streaming_engine.py exists with MemoryGuard, StreamingEngine, and ProjectionPushdown"
    - "tests/test_streaming_engine.py exists and passes 100% of unit tests"
---

# Plan 10.1: Out-of-Core Streaming Ingestion & Memory Monitor

## Objective
Implement the foundational out-of-core big data streaming engine and dynamic memory pressure monitor for DataPilot OS (`backend/ds_engine/streaming_engine.py`). This engine eliminates single-RAM chokepoints (`MemoryError`) on 5GB–50GB datasets by dynamically monitoring physical system RAM, triggering streaming mode when dataset size exceeds 40% of available RAM, executing zero-copy Parquet and CSV queries directly against disk files via DuckDB, and applying projection pushdown to scan only requested columns. Verify the implementation with a comprehensive unit test suite (`tests/test_streaming_engine.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 3: Out-of-Core Big Data Engine & Memory Guard)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 10: Out-of-Core Big Data Engine)
- [backend/core/dataset_registry.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/core/dataset_registry.py) (Dataset metadata & file path contracts)
- [backend/sql_engine/duckdb_manager.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/sql_engine/duckdb_manager.py) (DuckDB query execution patterns & serialization)

## Tasks

<task type="auto">
  <name>Implement Dynamic System Memory Pressure Monitor and Ingestion Strategy Decision Engine</name>
  <files>
    backend/ds_engine/streaming_engine.py
  </files>
  <action>
    Construct the dynamic system memory monitor and streaming policy engine in `backend/ds_engine/streaming_engine.py` using Pydantic models and platform-aware memory inspection.

    Steps:
    1. Define typed Pydantic models:
       - `SystemMemoryInfo`: `total_bytes` (int), `available_bytes` (int), `used_bytes` (int), `percent_used` (float), `pressure_detected` (bool), `timestamp` (str ISO8601).
       - `IngestStrategy`: Enum with `IN_MEMORY`, `STREAMING_PARQUET`, `STREAMING_CSV`, `CHUNKED_ITERATOR`.
       - `StreamingRecommendation`: `strategy` (IngestStrategy), `file_path` (str), `file_size_bytes` (int), `estimated_in_memory_bytes` (int), `available_ram_bytes` (int), `threshold_ratio` (float), `reason` (str).
       - `ProjectionSpec`: `columns` (List[str]), `limit` (Optional[int]), `offset` (int), `filter_clause` (Optional[str]).
    2. Implement `MemoryGuard`:
       - `get_memory_status() -> SystemMemoryInfo`:
         * Attempts `psutil.virtual_memory()` if `psutil` is available.
         * Provides robust fallback without external dependencies: on Windows uses `ctypes.windll.kernel32.GlobalMemoryStatusEx` with `MEMORYSTATUSEX` struct; on Linux/POSIX reads `/proc/meminfo` or uses `os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')`.
         * Sets `pressure_detected = True` if `percent_used > 85.0` or `available_bytes < 1 * 1024 * 1024 * 1024` (1GB safety reserve).
       - `evaluate_ingest_strategy(file_path_or_size: Union[str, int], format_hint: Optional[str] = None, threshold_ratio: float = 0.40) -> StreamingRecommendation`:
         * Determines disk file size using `os.path.getsize(file_path)`.
         * Computes `estimated_in_memory_bytes` using columnar expansion factors (Parquet: 4.0x disk size due to compression; CSV: 2.0x disk size; other formats: 2.5x).
         * Respects environment variable `DATAPILOT_MAX_RAM_PERCENT` (default 0.40).
         * If `estimated_in_memory_bytes > available_bytes * threshold_ratio`, selects `STREAMING_PARQUET` (for .parquet) or `STREAMING_CSV` / `CHUNKED_ITERATOR` (for .csv).
         * If within memory budget, selects `IN_MEMORY`.

    AVOID: Blindly assuming `psutil` is always installed; provide native ctypes/sysconf fallbacks so memory checks never crash.
    USE: Conservative memory decompression multipliers (4x for Parquet) so datasets do not exhaust RAM after decompression.
  </action>
  <verify>
    python -c "from backend.ds_engine.streaming_engine import MemoryGuard; guard = MemoryGuard(); status = guard.get_memory_status(); print('RAM Total:', status.total_bytes, 'Available:', status.available_bytes, 'Used %:', status.percent_used); assert status.total_bytes > 0; print('MemoryGuard successfully verified')"
  </verify>
  <done>
    `MemoryGuard.get_memory_status()` retrieves accurate OS RAM metrics and `evaluate_ingest_strategy()` correctly recommends streaming for files exceeding 40% available RAM.
  </done>
</task>

<task type="auto">
  <name>Implement DuckDB Zero-Copy Streaming Engine and Projection Pushdown</name>
  <files>
    backend/ds_engine/streaming_engine.py
  </files>
  <action>
    Implement zero-copy Parquet/CSV streaming execution and projection pushdown in `backend/ds_engine/streaming_engine.py` using DuckDB's native file readers.

    Steps:
    1. Implement `StreamingEngine`:
       - `__init__(temp_directory: Optional[str] = None, memory_limit: Optional[str] = None)`:
         * Configures thread-safe in-process DuckDB connection.
         * Sets `SET temp_directory = '...'` to enable out-of-core disk spilling when memory threshold is reached.
         * Sets `SET max_memory = '...'` based on available RAM to prevent OS OOM kills.
       - `inspect_schema(file_path: str) -> Dict[str, str]`:
         * Uses DuckDB `DESCRIBE SELECT * FROM read_parquet('...')` or `read_csv_auto('...')` to retrieve column names and types without materializing rows.
         * Handles both Parquet and CSV files.
       - `stream_projection(file_path: str, columns: List[str], limit: Optional[int] = None, offset: int = 0, filter_clause: Optional[str] = None) -> pd.DataFrame`:
         * Implements strict column projection pushdown: constructs `SELECT "col1", "col2" FROM read_parquet('...')`.
         * Validates column names against `inspect_schema` to prevent SQL injection.
         * If `filter_clause` is provided, sanitizes and applies predicate pushdown (`WHERE ...`).
         * Appends bounded pagination (`LIMIT ... OFFSET ...`).
         * Executes query and fetches result as Pandas DataFrame via `.df()`.
       - `stream_chunks(file_path: str, chunk_size: int = 50000, columns: Optional[List[str]] = None) -> Iterator[pd.DataFrame]`:
         * Implements bounded chunk iterator using DuckDB query cursor `fetch_df_chunk()`.
         * Scans disk directly with strictly capped batch memory usage.
       - `convert_csv_to_parquet(csv_path: str, parquet_output_path: str, chunk_size: int = 100000) -> str`:
         * Converts oversized CSV into optimized, snappy-compressed Parquet with row groups via DuckDB: `COPY (SELECT * FROM read_csv_auto('...')) TO '...' (FORMAT PARQUET, COMPRESSION SNAPPY)`.

    AVOID: Using `pd.read_csv` or `pd.read_parquet` which load the entire file into memory before filtering columns.
    USE: DuckDB's zero-copy `read_parquet` and `read_csv_auto` functions with escaped identifier quotes (`"{col}"`).
  </action>
  <verify>
    python -c "from backend.ds_engine.streaming_engine import StreamingEngine; engine = StreamingEngine(); print('StreamingEngine successfully initialized')"
  </verify>
  <done>
    `StreamingEngine` inspects schemas, executes projection pushdown, and streams row chunks from Parquet/CSV files on disk without loading full datasets into memory.
  </done>
</task>

<task type="auto">
  <name>Author Comprehensive Unit Test Suite for Memory Guard and Streaming Engine</name>
  <files>
    tests/test_streaming_engine.py
  </files>
  <action>
    Write a comprehensive pytest unit test suite in `tests/test_streaming_engine.py` validating memory monitoring, ingestion strategy selection, DuckDB schema inspection, projection pushdown, and chunked streaming across synthetic datasets.

    Steps:
    1. Test memory monitoring:
       - `test_memory_guard_real_metrics`: Asserts `total_bytes > 0`, `available_bytes > 0`, `0 <= percent_used <= 100`, timestamp is ISO8601.
       - `test_memory_guard_strategy_selection`: Tests small file (<1MB) recommends `IN_MEMORY`, while simulated large file (>40% RAM) recommends `STREAMING_PARQUET` or `STREAMING_CSV`.
       - `test_memory_guard_custom_threshold_env`: Sets `DATAPILOT_MAX_RAM_PERCENT=0.10` and verifies lower threshold triggers streaming earlier.
    2. Test DuckDB schema inspection:
       - `test_inspect_schema_parquet`: Generates temporary Parquet file with mixed types (int, float, str, date, bool) and asserts correct schema dictionary returned without row materialization.
       - `test_inspect_schema_csv`: Generates temporary CSV file and verifies schema detection.
    3. Test projection pushdown:
       - `test_projection_pushdown_column_filtering`: Creates a 10-column Parquet file, projects 2 columns, and asserts the resulting DataFrame has shape `(N, 2)` containing only the requested column names.
       - `test_projection_pushdown_pagination`: Tests `limit=25` and `offset=10`, verifying exact slice matches expected row subset.
       - `test_projection_pushdown_with_filter`: Tests predicate filtering (e.g. `"age > 30"`), verifying filtered row counts.
    4. Test chunked iterator:
       - `test_chunked_streaming_row_completeness`: Creates a 25,000-row file, streams in chunks of 5,000, asserts exactly 5 chunks yielded and total aggregated row count equals 25,000.
    5. Test security & adversarial conditions:
       - `test_projection_sql_injection_defense`: Tests that malicious column names (e.g. `"col; DROP TABLE;"`, `"col\" OR 1=1"`) are rejected with `ValueError` or safely escaped.
       - `test_nonexistent_file_handling`: Asserts `FileNotFoundError` or structured engine error when file does not exist.
       - `test_corrupt_file_handling`: Creates empty or malformed file, verifies graceful error handling.
    6. Test anti-hardcoding across domains:
       - `test_streaming_engine_anti_hardcoding_random_schemas`: Verifies streaming and projection operate cleanly across dynamically generated schemas with random column names.

    AVOID: Mocking DuckDB queries; write and query real temporary Parquet/CSV files using `tmp_path`.
    USE: Pytest fixtures with temporary files cleaned up automatically.
  </action>
  <verify>
    pytest tests/test_streaming_engine.py -v
  </verify>
  <done>
    `tests/test_streaming_engine.py` passes 100% of test cases with zero skips and zero failures.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `backend/ds_engine/streaming_engine.py` exists with `MemoryGuard`, `StreamingEngine`, and `SystemMemoryInfo`.
- [ ] `MemoryGuard` dynamically inspects OS RAM and evaluates streaming thresholds against 40% RAM.
- [ ] DuckDB zero-copy schema inspection and projection pushdown execute directly on disk files.
- [ ] Malicious column names and SQL injection attempts are safely rejected.
- [ ] `tests/test_streaming_engine.py` passes 100% with real temporary Parquet and CSV files.

## Success Criteria
- [ ] All 3 tasks verified passing
- [ ] Must-haves confirmed
- [ ] No regressions in existing test suite
