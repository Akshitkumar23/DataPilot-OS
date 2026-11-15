---
phase: 13
plan: 1
wave: 1
depends_on: []
gap_closure: false
---

# Plan 13.1: Multi-File Ingestion, Schema Reconciliation, & Drift Engine

## Objective
Implement the core multi-file ingestion, schema reconciliation, and cross-file drift engine for DataPilot OS (`backend/workflows/folder_reconciler.py`). This engine acts as the foundational data processing pipeline for the 10x Customer Folder Auto-Reconciler (SPEC Pillar 6). It recursively scans mixed-format directories (CSV, TSV, Excel, Parquet), dynamically identifies and aligns column synonyms (e.g. `cust_id` vs `customer_number`), resolves type divergences across multi-period files, handles missing monthly fields, detects sequential drift and anomalies (volume spikes, metric drift, date gaps), and consolidates them into a unified master dataset with provenance tracking. The engine is verified with a comprehensive unit test suite (`tests/test_folder_reconciler.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 6: 10x Hero Workflow — Customer Folder Batch Reconciler)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 13: Customer Folder Auto-Reconciler)
- [backend/ds_engine/execution_receipt.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/ds_engine/execution_receipt.py) (Cryptographic receipt models and hashing helpers)
- [backend/ds_engine/dataset_profiler.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/ds_engine/dataset_profiler.py) (Dataset profiling and hash computation)

## Tasks

<task type="auto">
  <name>Implement Multi-Format Directory Scanner and File Ingestion Pipeline</name>
  <files>
    backend/workflows/__init__.py
    backend/workflows/folder_reconciler.py
  </files>
  <action>
    Create `backend/workflows/folder_reconciler.py` (and package `backend/workflows/__init__.py`) with robust multi-format file discovery and ingestion capabilities.

    Steps:
    1. Define core Pydantic data structures:
       - `DiscoveredFile`: `file_path: str`, `file_name: str`, `file_format: str` ("CSV" | "TSV" | "EXCEL" | "PARQUET"), `file_size_bytes: int`, `sha256_hash: str`, `inferred_period: Optional[str]`, `modified_timestamp: float`.
       - `FileIngestResult`: `discovered_file: DiscoveredFile`, `row_count: int`, `column_count: int`, `columns: List[str]`, `dtypes: Dict[str, str]`, `load_duration_ms: float`, `status: str` ("SUCCESS" | "FAILED"), `error_message: Optional[str]`.
    2. Implement `FolderScanner`:
       - `scan_directory(folder_path: str, recursive: bool = True) -> List[DiscoveredFile]`:
         * Traverses directory targeting supported extensions: `.csv`, `.tsv`, `.xlsx`, `.xls`, `.parquet`, `.pq`.
         * Skips hidden files/directories (starting with `.`) and temporary lock files (e.g. `~$*.xlsx`).
         * Computes SHA-256 fingerprint for each discovered file.
         * Extracts `inferred_period` using regex patterns over file names and parent folder paths (e.g., `2024-01`, `2024_01`, `Jan2024`, `January_2024`, `2024Q1`, `FY24_P1`).
         * Fails loudly with `FileNotFoundError` if directory does not exist, or `ValueError` if folder contains zero supported data files. Never silently succeed with empty data.
    3. Implement `MultiFormatFileLoader`:
       - `load_file(file_info: DiscoveredFile) -> Tuple[pd.DataFrame, FileIngestResult]`:
         * Delimited text: Uses `pandas.read_csv` with automatic delimiter sniffing (`,` or `\t` or `;`), falling back to standard encoding candidates (`utf-8`, `utf-8-sig`, `latin1`).
         * Excel: Uses `pandas.read_excel` (supporting `.xlsx` via `openpyxl` and `.xls` via `xlrd` or openpyxl). Supports loading sheet names.
         * Parquet: Uses `pandas.read_parquet` (or PyArrow/fastparquet).
         * Tags loaded DataFrame with provenance columns: `_datapilot_source_file` (file name) and `_datapilot_source_period` (inferred period).
         * Captures execution timing and returns both the loaded DataFrame and `FileIngestResult`.
         * On corrupted or unreadable files: records `status="FAILED"` and `error_message` rather than silently discarding error information.

    AVOID: Silently ignoring unreadable files or skipping missing directories without explicit logging.
    USE: Deterministic hashing via `hashlib.sha256` and regex-based period extraction with chronological sorting.
  </action>
  <verify>
    python -c "from backend.workflows.folder_reconciler import FolderScanner, MultiFormatFileLoader, DiscoveredFile; print('Scanner and loader modules successfully imported')"
  </verify>
  <done>
    Directory scanning recursively finds CSV, Excel, and Parquet files, computes cryptographic digests, infers chronological periods, and loads DataFrames with source provenance metadata.
  </done>
</task>

<task type="auto">
  <name>Implement Intelligent Schema Alignment Engine and Master Dataset Consolidation</name>
  <files>
    backend/workflows/folder_reconciler.py
  </files>
  <action>
    Add the schema alignment and master dataset consolidation engine to `backend/workflows/folder_reconciler.py`.

    Steps:
    1. Define data models:
       - `ColumnSynonymMapping`: `canonical_name: str`, `source_name: str`, `source_file: str`, `match_confidence: float`, `strategy: str` ("EXACT" | "NORMALIZED" | "SYNONYM_DICT" | "LEVENSHTEIN").
       - `TypeResolution`: `column: str`, `original_types: Dict[str, str]`, `resolved_type: str`, `coercion_applied: bool`, `uncoerced_nulls_created: int`.
       - `SchemaAlignmentReport`: `canonical_columns: List[str]`, `synonym_mappings: List[ColumnSynonymMapping]`, `type_resolutions: List[TypeResolution]`, `missing_fields_by_file: Dict[str, List[str]]`.
    2. Implement `SchemaAlignmentEngine`:
       - Canonical column discovery: normalizes column headers (lowercase, stripping punctuation, trimming whitespace, replacing spaces/hyphens with underscores).
       - Synonym matcher:
         * Uses built-in domain dictionary of common business synonym clusters:
           - Customer: `{"cust_id", "customer_id", "customer_number", "cust_no", "client_id", "account_id", "acct_num"}`
           - Date: `{"date", "txn_date", "transaction_date", "order_date", "invoice_date", "timestamp"}`
           - Amount: `{"amount", "txn_amt", "transaction_amount", "total", "sales", "revenue", "price"}`
           - Name: `{"cust_name", "customer_name", "client_name", "account_name", "full_name"}`
           - Email: `{"email", "cust_email", "customer_email", "email_address"}`
           - Status: `{"status", "order_status", "txn_status", "state"}`
         * Normalization matcher: strips prefixes/suffixes (`id_`, `_id`, `num_`, `_number`).
         * Similarity matching: Token set ratio / Levenshtein distance for near-matches (threshold >= 0.85).
       - Type divergence resolver:
         * Identifies columns with conflicting types across files (e.g., month A has `cust_id` as `int64`, month B has `cust_id` as `object` with `"CUST-1001"`).
         * Chooses safe common supertype (e.g., numeric + string -> string; float + int -> float; mixed dates -> parsed ISO-8601 UTC timestamp).
         * Tracks coercion metrics and any null values created due to invalid coercions.
    3. Implement `ConsolidatedDatasetBuilder`:
       - `consolidate_datasets(dataframes_by_file: Dict[str, pd.DataFrame], alignment_report: SchemaAlignmentReport) -> pd.DataFrame`:
         * Renames columns to their resolved canonical names according to `synonym_mappings`.
         * Applies type coercions according to `type_resolutions`.
         * Concatenates all aligned DataFrames into a single unified master DataFrame.
         * Preserves `_datapilot_source_file` and `_datapilot_source_period` columns.
         * Fills missing fields across periods with typed nulls (`pd.NA` / `np.nan`).
         * Generates deterministic row index and summary statistics.

    AVOID: Uncontrolled lossy type conversions that silently replace non-matching data with NaN without logging `uncoerced_nulls_created`.
    USE: Safe supertype resolution and explicit mapping ledger documenting every column rename and coercion.
  </action>
  <verify>
    python -c "from backend.workflows.folder_reconciler import SchemaAlignmentEngine, ConsolidatedDatasetBuilder; print('Schema alignment engine imported')"
  </verify>
  <done>
    `SchemaAlignmentEngine` accurately reconciles column synonyms across multi-period files, resolves type divergences into safe common formats, and produces a consolidated master DataFrame with a full alignment audit trail.
  </done>
</task>

<task type="auto">
  <name>Implement Cross-File Sequential Drift & Anomaly Detector and Unit Test Suite</name>
  <files>
    backend/workflows/folder_reconciler.py
    tests/test_folder_reconciler.py
  </files>
  <action>
    Implement cross-file sequential drift detection in `backend/workflows/folder_reconciler.py` and build a comprehensive test suite in `tests/test_folder_reconciler.py`.

    Steps:
    1. Implement `CrossFileDriftDetector`:
       - Sorts files/periods chronologically using `inferred_period` or parsed date columns.
       - Volume anomaly detection:
         * Calculates percentage record count change between sequential periods: $\Delta_{\text{vol}} = \frac{N_t - N_{t-1}}{N_{t-1}}$.
         * Flags sudden volume spikes or drops exceeding configurable threshold (default: >= 50% shift).
       - Numeric metric drift:
         * Computes mean, median, Bessel-corrected sample standard deviation ($ddof=1$), and interquartile range (IQR) for numeric columns per period.
         * Flags metric distribution shifts between periods.
       - Outlier transaction detection:
         * Identifies extreme transaction values across periods using Tukey fences: $[Q_1 - 1.5\text{IQR}, Q_3 + 1.5\text{IQR}]$.
       - Date continuity check:
         * Detects missing sequential periods (e.g. January, February, then May — missing March and April).
       - Schema evolution tracking:
         * Flags newly introduced columns or dropped columns across sequential periods.
       - Returns `DriftAnalysisResult`: `volume_anomalies: List[Dict[str, Any]]`, `metric_drifts: List[Dict[str, Any]]`, `outliers_detected: List[Dict[str, Any]]`, `missing_periods: List[str]`, `schema_evolutions: List[Dict[str, Any]]`.
    2. Build comprehensive test suite in `tests/test_folder_reconciler.py`:
       - Test mixed-format multi-directory discovery (synthetic temp directory with CSV, Excel, Parquet in nested subdirectories).
       - Test synonym reconciliation (`cust_id` vs `customer_number` vs `client_id`, `txn_amt` vs `amount`).
       - Test type divergence handling (int in month 1 vs string in month 2 coerced to safe string/object).
       - Test volume spike detection (e.g. 100 rows in month 1 -> 5,000 rows in month 2).
       - Test date gap detection (e.g. 2024-01, 2024-02, 2024-05 flags missing 2024-03 and 2024-04).
       - Test extreme outlier transaction detection via Tukey fences.
       - Adversarial tests: empty directory (raises `ValueError`), non-existent directory (raises `FileNotFoundError`), corrupted CSV file (handled gracefully with failed status), directory with only non-data files (raises `ValueError`).

    AVOID: Static thresholds without Bessel correction; do not hardcode column names.
    USE: Dynamic statistical calculations ($ddof=1$, Tukey fences) and parameterizable drift detection thresholds.
  </action>
  <verify>
    python -m pytest tests/test_folder_reconciler.py -v
  </verify>
  <done>
    `test_folder_reconciler.py` passes 100% of tests verifying multi-format ingestion, schema synonym alignment, type resolution, sequential drift detection, and adversarial error cases.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] Mixed-format scanner discovers CSV, TSV, Excel, and Parquet files recursively and extracts chronological period metadata.
- [ ] Schema alignment engine identifies column synonym variations (`cust_id` vs `customer_number`) and resolves type divergences safely.
- [ ] Master dataset consolidation creates a unified DataFrame with complete source file and period provenance.
- [ ] Sequential drift engine flags volume spikes, missing periods, and Tukey fence outlier transactions.
- [ ] `tests/test_folder_reconciler.py` passes all unit and adversarial tests with zero hardcoded stubs.

## Success Criteria
- [ ] All 3 tasks verified passing with runnable commands
- [ ] Must-haves confirmed
- [ ] No regressions in test suite
