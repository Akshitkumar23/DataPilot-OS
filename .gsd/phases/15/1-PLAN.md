---
phase: 15
plan: 1
wave: 1
depends_on: []
files_modified:
  - tests/test_enterprise_readiness.py
  - backend/sql_engine/duckdb_manager.py
  - backend/dataset_engine/loader.py
  - backend/dataset_engine/eda_engine.py
autonomous: true
gap_closure: false

must_haves:
  truths:
    - "SQL injection payloads, script tags, and hostile query strings are safely neutralized or rejected without database corruption"
    - "Corrupted, truncated, zero-byte, and non-UTF8 binary files are rejected with structured 400/422 responses rather than unhandled 500 crashes"
    - "Extreme numerical values (1e308, -1e308, NaN, Inf) and zero-variance columns are handled safely without ZeroDivisionError or floating overflow crashes"
    - "Dirty and mixed PII datasets are accurately classified, tokenized, and prevented from leaking into receipt logs or model inputs"
    - "Out-of-order execution requests (e.g. predicting before training, querying non-existent datasets) fail gracefully with structured error codes"
  artifacts:
    - "tests/test_enterprise_readiness.py exists and contains hostile black-box tests across all edge cases"
    - "Production engines handle all adversarial scenarios with 100% test pass rate"
---

# Plan 15.1: Adversarial Black-Box Enterprise Test Suite

## Objective
Author and execute a rigorous black-box adversarial test suite (`tests/test_enterprise_readiness.py`) that attacks DataPilot OS from a hostile, real-world perspective. The test suite subjects the system to SQL injection payloads, script tags, corrupted/truncated Parquet and CSV files, zero-byte uploads, extreme numerical scales (`1e308`, `-1e308`, `NaN`, `Inf`), single-row and zero-variance datasets, dirty mixed PII, out-of-order state transitions, and concurrency stress. Under the Red-Green-Refactor obligation, any production engine vulnerability or unhandled 500 crash is resolved by adapting production code to handle real-world conditions gracefully.

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 8: Adversarial Robustness & Zero-Fallback Guarantees)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 15: Adversarial Real-World Verification)
- [backend/sql_engine/duckdb_manager.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/sql_engine/duckdb_manager.py) (DuckDB query execution & JSON serialization)
- [backend/sql_engine/sql_validator.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/sql_engine/sql_validator.py) (SQL AST validation & read-only guard)
- [backend/dataset_engine/loader.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/dataset_engine/loader.py) (Dataset file ingestion & parsing)
- [backend/dataset_engine/eda_engine.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/dataset_engine/eda_engine.py) (Statistical calculation & Bessel corrections)
- [backend/api/datasets.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/api/datasets.py) (Datasets REST API router)

## Tasks

<task type="auto">
  <name>Author Hostile SQL Injection, Corrupted File Ingestion, and Extreme Numerical Scale Tests</name>
  <files>
    tests/test_enterprise_readiness.py
  </files>
  <action>
    Create `tests/test_enterprise_readiness.py` with decoupled black-box pytest cases testing hostile inputs against dataset ingestion, DuckDB SQL execution, and EDA/statistical calculation.

    Steps:
    1. SQL Injection & Hostile Payload Suite:
       - `test_adversarial_sql_injection_ddl`: Attempts destructive queries (`'; DROP TABLE active_dataset; --'`, `'; ALTER TABLE active_dataset DROP COLUMN col; --'`). Verifies `SQLValidator` and `GovernedDuckDBManager` block execution with structured rejection, preserving dataset integrity.
       - `test_adversarial_sql_injection_union_data_exfiltration`: Attempts `UNION SELECT` queries accessing internal DuckDB catalogs (`duckdb_tables`, `sqlite_master`). Verifies strict relation containment.
       - `test_adversarial_sql_hostile_column_names`: Ingests dataset with hostile column names containing SQL keywords, quotes, and punctuation (e.g. `"id; DROP TABLE users;"`, `"1=1 --"`, `"<script>alert('xss')</script>"`). Asserts SQL queries on these columns execute safely via quoted identifiers without breaking query parser or leaking unescaped HTML.
    2. Corrupted, Truncated & Binary File Ingestion Suite:
       - `test_adversarial_corrupted_parquet_header`: Generates temporary file with invalid magic bytes (e.g. `b"CORRUPT!" + b"\x00" * 100`). Asserts `dataset_loader.load` and `/api/datasets/connect` return structured `DATASET_INVALID` or `LOAD_FAILED` 400 error rather than unhandled 500 crash.
       - `test_adversarial_truncated_parquet_file`: Writes valid Parquet file and truncates last 50% of bytes. Asserts graceful load rejection.
       - `test_adversarial_zero_byte_file`: Ingests 0-byte CSV and Parquet files. Asserts clean 400 rejection with explanatory error message.
       - `test_adversarial_random_binary_blob_as_csv`: Writes 10KB of random `os.urandom(10240)` bytes with `.csv` extension. Asserts encoding failure or parser rejection without server termination.
       - `test_adversarial_malformed_json_payload`: Posts malformed JSON bodies (unclosed brackets, invalid escape sequences) to API routes, verifying FastAPI handles 422 Unprocessable Entity cleanly.
    3. Extreme Numerical Scales & Floating-Point Edge Cases:
       - `test_adversarial_extreme_floats_eda`: Creates DataFrame with extreme floats (`1e308`, `-1e308`, `1e-320`, `np.nan`, `np.inf`, `-np.inf`). Runs EDA statistics, skewness, and frequency histograms. Asserts all metrics serialize to JSON safely without `ValueError: Out of range float values are not JSON compliant` or overflow crashes.
       - `test_adversarial_zero_variance_bessel_stats`: Creates DataFrame where all values in numeric column are identical (variance=0) or all values are NaN. Verifies Bessel-corrected standard deviation ($ddof=1$) returns 0.0 (or None for single-value/all-null) without `ZeroDivisionError`.
       - `test_adversarial_single_row_dataset`: Ingests 1-row DataFrame. Runs EDA and ML split. Asserts single-row dataset is handled gracefully (statistical warnings emitted, ML train/test split rejects with informative error indicating minimum sample requirements).

    AVOID: Mocking the database or engine calls with dummy return values; use actual synthetic DataFrames, real temporary files, and real FastAPI `TestClient` requests.
    USE: Pytest `tmp_path` fixture for generating real on-disk files and FastAPI `TestClient(app)` for black-box HTTP simulation.
  </action>
  <verify>
    pytest tests/test_enterprise_readiness.py -k "sql or corrupted or extreme" -v
  </verify>
  <done>
    All hostile injection, file corruption, and extreme numerical test cases in `tests/test_enterprise_readiness.py` are executed and verified.
  </done>
</task>

<task type="auto">
  <name>Author Hostile Dirty PII, Out-of-Order State Chaos, and Concurrency Stress Tests</name>
  <files>
    tests/test_enterprise_readiness.py
  </files>
  <action>
    Expand `tests/test_enterprise_readiness.py` with adversarial test suites evaluating dirty PII resilience, out-of-order API state chaos, and concurrent submission stress.

    Steps:
    1. Dirty & Hostile Mixed PII Scenarios:
       - `test_adversarial_pii_near_miss_checksums`: Constructs text and tabular data containing numbers that look like credit cards or Aadhaar but fail Luhn or Verhoeff checksums by 1 digit. Verifies scanner does NOT falsely classify them as valid PII tokens.
       - `test_adversarial_pii_obfuscated_and_embedded_patterns`: Embeds real-format PII within dense unstructured text (e.g. `"User notes: contact at john.doe+support@sub.domain.corp or call +91-9876543210 (PAN: ABCDE1234F)"`). Asserts all entities are detected, pseudonymized with typed tokens, and reversible via de-tokenization vault without leaking raw values into logs.
       - `test_adversarial_pii_boundary_inputs`: Feeds null strings, extreme string lengths (100,000 characters), and non-ASCII Unicode text to PII scanner. Asserts execution completes in bounded time with zero crashes.
    2. Out-of-Order Execution & State Machine Chaos:
       - `test_adversarial_predict_before_fit`: Calls ML prediction endpoint on a dataset ID where no model has been trained. Verifies structured 400/404 response indicating model must be trained first.
       - `test_adversarial_query_nonexistent_dataset`: Submits EDA, ML, transform, and SQL requests referencing a non-existent dataset ID (`"ds_ghost_missing"`). Asserts clean 404 response with structured error code.
       - `test_adversarial_receipt_for_unrecorded_task`: Requests `/api/receipts/verify` or `/api/receipts/export` with an invalid or fabricated UUID. Asserts 404 response.
       - `test_adversarial_delete_active_dataset_during_reference`: Unregisters the active dataset and immediately triggers an EDA profiling call. Asserts proper state error without deadlock.
    3. Concurrency & Stress Scenarios:
       - `test_adversarial_concurrent_cleaning_mutations`: Dispatches 10 parallel threads executing cleaning operations (`fill_mean`, `drop_duplicates`) against the same dataset using `concurrent.futures.ThreadPoolExecutor`. Asserts thread safety, zero race-condition corruptions in `dataset_registry`, and consistent provenance logging.
       - `test_adversarial_streaming_memory_pressure_resilience`: Ingests a simulated large multi-chunk dataset with memory pressure flag active. Asserts streaming engine processes chunked projections without raising `MemoryError`.

    AVOID: Relying on sleep timers for concurrency verification; use futures and assertion of deterministic final states.
    USE: `concurrent.futures.ThreadPoolExecutor` and Python's `TestClient` to simulate realistic concurrent client traffic.
  </action>
  <verify>
    pytest tests/test_enterprise_readiness.py -k "pii or out_of_order or concurrent" -v
  </verify>
  <done>
    Hostile PII, state chaos, and concurrency test cases are fully implemented and executed.
  </done>
</task>

<task type="auto">
  <name>Red-Green-Refactor Production Guards Across Dataset Loader, SQL Engine, and EDA/ML Pipelines</name>
  <files>
    backend/sql_engine/duckdb_manager.py
    backend/dataset_engine/loader.py
    backend/dataset_engine/eda_engine.py
    tests/test_enterprise_readiness.py
  </files>
  <action>
    Execute the entire `tests/test_enterprise_readiness.py` suite. Identify all failures, unhandled 500 exceptions, and uncaught edge cases. Adapt the production engines to satisfy all adversarial invariants without weakening the tests.

    Steps:
    1. Run `pytest tests/test_enterprise_readiness.py -v` to establish test failure baseline.
    2. Refactor `backend/sql_engine/duckdb_manager.py`:
       - Harden `sanitize_value_for_json` to recursively sanitize nested tuples, dictionaries, and NumPy arrays containing `np.inf`, `-np.inf`, and `np.nan`.
       - Ensure queries with special characters or hostile column names escape identifiers using DuckDB standard double quotes `""`.
    3. Refactor `backend/dataset_engine/loader.py`:
       - Wrap Parquet/CSV loading in specific exception catches (`pyarrow.lib.ArrowInvalid`, `pyarrow.lib.ArrowIOError`, `pd.errors.EmptyDataError`).
       - Ensure 0-byte or corrupted files return `LoadResult(success=False, error_code="CORRUPT_OR_EMPTY_FILE", error="...")` rather than throwing uncaught exceptions to caller.
    4. Refactor `backend/dataset_engine/eda_engine.py`:
       - Safeguard Bessel standard deviation and variance calculations: when $N \le 1$ or sample variance is 0, return `std=0.0` or `None` without division by zero.
       - Check for infinite or out-of-bounds float values before calculating Bulmer skewness or frequency histograms, clamping or converting to JSON-compliant representations.
    5. Re-run `pytest tests/test_enterprise_readiness.py -v` to achieve 100% passing status.

    AVOID: Modifying tests to expect relaxed conditions or skipping failing tests.
    USE: Genuine defensive programming in production code: input validation, strict type conversions, and structured error responses.
  </action>
  <verify>
    pytest tests/test_enterprise_readiness.py -v
  </verify>
  <done>
    `pytest tests/test_enterprise_readiness.py -v` passes 100% of test cases with zero failures, zero errors, and zero skips.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `tests/test_enterprise_readiness.py` exists with complete coverage of SQL injection, corrupted files, extreme floats, dirty PII, out-of-order states, and concurrency.
- [ ] SQL injection payloads and script injection strings are safely neutralized without schema destruction or code execution.
- [ ] Corrupted Parquet, 0-byte files, and non-UTF8 binary blobs are rejected with structured 400/422 responses.
- [ ] Extreme numerical values (`1e308`, `nan`, `inf`) and zero-variance columns do not cause server crashes or invalid JSON serialization.
- [ ] All tests in `tests/test_enterprise_readiness.py` pass cleanly.

## Success Criteria
- [ ] All 3 tasks verified passing
- [ ] Must-haves confirmed
- [ ] No regressions in existing test suite
