---
phase: 13
plan: 2
wave: 2
depends_on: ["1"]
gap_closure: false
---

# Plan 13.2: One-Click Executive Report & Verified Receipt Generation

## Objective
Expose the Customer Folder Auto-Reconciler through production-ready REST API endpoints (`backend/api/workflow_routes.py` registered in `backend/main.py`) with real-time SSE progress streaming. Synthesize a standalone, executive-ready HTML audit report and emit a cryptographically signed DataPilot Execution Receipt (`.receipt.json` + HTML badge) for every completed reconciliation. Validate the entire end-to-end workflow against realistic and adversarial multi-file scenarios via an automated integration test suite (`tests/test_workflow_integration.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 1: Verifiable Execution Receipts; Pillar 6: 10x Hero Workflow)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 13: Customer Folder Auto-Reconciler)
- [backend/main.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/main.py) (FastAPI app router configuration)
- [backend/workflows/folder_reconciler.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/workflows/folder_reconciler.py) (Phase 13.1 Folder Reconciler engine)
- [backend/ds_engine/execution_receipt.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/ds_engine/execution_receipt.py) (Cryptographic receipt engine & HTML badge exporter)
- [backend/api/workflows.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/api/workflows.py) (Existing workflow history API)

## Tasks

<task type="auto">
  <name>Implement Executive HTML Report Synthesizer and Execution Receipt Emission</name>
  <files>
    backend/workflows/folder_reconciler.py
  </files>
  <action>
    Add the executive reporting and cryptographic execution receipt integration directly to `backend/workflows/folder_reconciler.py`.

    Steps:
    1. Define `FolderReconciliationResult`:
       - `workflow_id: str` (UUIDv4), `status: str` ("SUCCESS" | "PARTIAL" | "FAILED"), `folder_path: str`, `execution_timestamp: str`.
       - `discovered_files: List[DiscoveredFile]`, `ingest_results: List[FileIngestResult]`.
       - `alignment_report: SchemaAlignmentReport`, `drift_analysis: DriftAnalysisResult`.
       - `master_dataset_shape: Tuple[int, int]`, `master_dataset_path: Optional[str]`.
       - `receipt_id: Optional[str]`, `receipt_signature: Optional[str]`.
    2. Implement `ExecutiveReportSynthesizer`:
       - `generate_executive_html_report(result: FolderReconciliationResult) -> str`:
         * Outputs a standalone, self-contained HTML page using DataPilot OS workstation dark aesthetics (`#090d16` canvas, `#0f172a` container cards, `#1e293b` borders, `#f8fafc` primary text, `#94a3b8` muted text, emerald `#10b981` success accents, amber `#f59e0b` warning accents).
         * Executive KPI Header: Total Files Ingested, Consolidated Rows, Aligned Synonyms, Detected Anomalies, Time Span Covered.
         * Schema Alignment Matrix: Interactive/clean table displaying canonical column names, source column variations matched per file, match confidence percentages, and resolved types.
         * Sequential Drift & Anomaly Timeline: Visual cards highlighting period-over-period volume changes, missing chronological dates/months, metric distribution shifts, and outlier transactions flagged with Tukey fences ($[Q_1 - 1.5\text{IQR}, Q_3 + 1.5\text{IQR}]$).
         * Ingestion File Manifest: Tabular manifest listing file names, formats, row counts, and cryptographic SHA-256 hashes.
         * Cryptographic Execution Receipt Badge: Embedded verification seal containing `receipt_id`, payload hash, HMAC-SHA256 signature prefix, and validation timestamp.
    3. Implement `create_reconciliation_receipt(...)`:
       - Hooks into `backend/ds_engine/execution_receipt.py` `create_execution_receipt`:
         * Captures `DatasetFingerprint` for each ingested source file.
         * Captures `DatasetFingerprint` for the consolidated master dataset.
         * Captures `SchemaSnapshot` of the unified schema.
         * Captures `CodeExecutionRecord` with AST hash of `FolderReconciler.execute`.
         * Captures `VerificationChecks` (`tukey_fences_applied=True`, `bessel_ddof_checked=True`, `custom_checks={"synonyms_aligned": count, "files_reconciled": count}`).
         * Signs receipt with HMAC-SHA256 and attaches `receipt_id` to `FolderReconciliationResult`.

    AVOID: Unstyled or plain text reports; external CDN script dependencies (must be 100% offline air-gapped compliant).
    USE: Inline CSS with CSS variables, SVG icons, and clean responsive CSS grid cards.
  </action>
  <verify>
    python -c "from backend.workflows.folder_reconciler import ExecutiveReportSynthesizer, FolderReconciliationResult; print('Executive report synthesizer imported')"
  </verify>
  <done>
    `ExecutiveReportSynthesizer` generates a dark-themed, self-contained executive HTML report and creates a cryptographically signed `ExecutionReceipt` with SHA-256 fingerprints of all input files and outputs.
  </done>
</task>

<task type="auto">
  <name>Implement REST API Endpoints with SSE Progress Streaming and Main Application Registration</name>
  <files>
    backend/api/workflow_routes.py
    backend/main.py
  </files>
  <action>
    Create `backend/api/workflow_routes.py` exposing the folder reconciliation endpoints and register the router in `backend/main.py`.

    Steps:
    1. Create `backend/api/workflow_routes.py`:
       - Define `router = APIRouter(prefix="/api/workflows", tags=["workflows"])`.
       - Define request/response models:
         * `ReconcileFolderRequest`: `folder_path: str`, `recursive: bool = True`, `date_column: Optional[str] = None`, `id_column: Optional[str] = None`, `export_format: str = "parquet"`, `generate_receipt: bool = True`.
         * `ReconcileFolderResponse`: `workflow_id: str`, `status: str`, `summary: Dict[str, Any]`, `schema_alignment: Dict[str, Any]`, `drift_analysis: Dict[str, Any]`, `receipt_id: Optional[str]`, `report_url: str`, `master_dataset_id: str`.
       - Implement `POST /api/workflows/reconcile-folder`:
         * Validates `folder_path` exists and is a directory. If not found or empty, raises `HTTPException(status_code=400, detail="...")`.
         * Executes `FolderReconciler.run(...)`.
         * Persists results in workflow store or memory cache for fast retrieval.
         * Returns `ReconcileFolderResponse`.
       - Implement `POST /api/workflows/reconcile-folder/stream`:
         * Uses `StreamingResponse(stream_generator(), media_type="text/event-stream")`.
         * Yields JSON Server-Sent Events (SSE) formatted as `data: {"stage": "...", "progress": int, "message": "..."}\n\n`.
         * Stages emitted: `DISCOVERY` (10%), `INGESTION` (30%), `SCHEMA_ALIGNMENT` (55%), `DRIFT_DETECTION` (75%), `RECEIPT_GENERATION` (90%), `COMPLETED` (100%).
       - Implement `GET /api/workflows/reconcile-folder/{workflow_id}/report`:
         * Fetches cached or generated HTML report by `workflow_id`.
         * Returns `Response(content=html_content, media_type="text/html; charset=utf-8")`.
       - Implement `GET /api/workflows/reconcile-folder/{workflow_id}/receipt`:
         * Fetches receipt associated with `workflow_id` from receipt repository.
         * Returns receipt JSON or 404 if not found.
    2. Register in `backend/main.py`:
       - Import: `from backend.api.workflow_routes import router as workflow_routes_router`.
       - Include router with token verification dependency: `app.include_router(workflow_routes_router, dependencies=[Depends(verify_token)])`.

    AVOID: Blocking the event loop during heavy I/O; run dataset loading and consolidation in a threadpool executor (`asyncio.to_thread` or `run_in_threadpool`).
    USE: Server-Sent Events (SSE) with `StreamingResponse` for live UI progress updates.
  </action>
  <verify>
    python -c "from backend.api.workflow_routes import router; print('Workflow routes router successfully imported')"
  </verify>
  <done>
    FastAPI endpoints `/api/workflows/reconcile-folder`, `/api/workflows/reconcile-folder/stream`, and `/{workflow_id}/report` are registered in `backend/main.py` with validation and SSE streaming.
  </done>
</task>

<task type="auto">
  <name>Implement Adversarial End-to-End Integration Test Suite</name>
  <files>
    tests/test_workflow_integration.py
  </files>
  <action>
    Create `tests/test_workflow_integration.py` to test the full reconciliation lifecycle using FastAPI's `TestClient`.

    Steps:
    1. Set up test environment and fixtures:
       - Uses `pytest` with `fastapi.testclient.TestClient(app)`.
       - Configures a temporary directory containing multi-period, multi-format test data across nested subdirectories:
         * `Q1/january_sales.csv`: columns `['cust_id', 'txn_date', 'txn_amt', 'status']`, 150 rows.
         * `Q1/february_sales.xlsx`: columns `['customer_number', 'date', 'amount', 'order_status']`, 1500 rows (volume spike).
         * `Q2/march_sales.parquet`: columns `['client_id', 'transaction_date', 'total_amount', 'state']`, 200 rows with one $500,000 extreme outlier transaction.
         * Intentionally omits `april_sales` to trigger missing sequential period detection.
    2. Test complete reconciliation flow (`POST /api/workflows/reconcile-folder`):
       - Assert response status code is 200.
       - Verify `summary.total_files == 3` and `summary.total_rows == 1850`.
       - Verify `schema_alignment.synonym_mappings` maps `customer_number` and `client_id` to `cust_id`, and `amount` and `total_amount` to `txn_amt`.
       - Verify `drift_analysis.volume_anomalies` flags February volume surge.
       - Verify `drift_analysis.outliers_detected` flags the March outlier transaction.
       - Verify `receipt_id` is present and non-empty.
    3. Test Executive HTML report endpoint (`GET /api/workflows/reconcile-folder/{workflow_id}/report`):
       - Assert response status code is 200.
       - Assert `Content-Type` is `text/html; charset=utf-8`.
       - Assert HTML body contains KPI summary numbers (`1850`, `3`), schema alignment table, and cryptographic receipt ID.
    4. Test receipt verification:
       - Fetch receipt from `GET /api/workflows/reconcile-folder/{workflow_id}/receipt`.
       - Call `verify_receipt` to assert signature is valid and untampered (`valid=True, tampered=False`).
    5. Test SSE Streaming endpoint (`POST /api/workflows/reconcile-folder/stream`):
       - Consume SSE events line by line; assert stages appear in sequence (`DISCOVERY`, `INGESTION`, `SCHEMA_ALIGNMENT`, `DRIFT_DETECTION`, `COMPLETED`) with final progress `100`.
    6. Hostile/Adversarial scenarios:
       - Non-existent directory returns 400 Bad Request with descriptive message.
       - Empty directory returns 400 Bad Request.
       - Directory with only unsupported file formats (e.g. `.txt`, `.jpg`) returns 400 Bad Request.
       - Corrupted CSV file does not crash the server but reports failed status in file manifest.

    AVOID: Mocking out internal reconciliation functions; test real file reading, real math, and real receipt generation.
    USE: Pytest `tmp_path` fixture to dynamically generate genuine multi-format test files.
  </action>
  <verify>
    python -m pytest tests/test_workflow_integration.py -v
  </verify>
  <done>
    `test_workflow_integration.py` passes 100% of integration and adversarial tests verifying end-to-end multi-file reconciliation, SSE progress streaming, executive report delivery, and cryptographic receipt verification.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] Executive HTML report generates self-contained dark workstation styling with KPI cards, alignment matrix, drift timeline, and cryptographic badge.
- [ ] Cryptographic execution receipt captures input file hashes, master dataset digest, schema evolution, and HMAC-SHA256 signature.
- [ ] REST API endpoints `/api/workflows/reconcile-folder` and SSE streaming `/stream` are registered and accessible.
- [ ] End-to-end integration test suite passes verifying genuine multi-file reconciliation across CSV, Excel, and Parquet.
- [ ] Adversarial tests confirm loud failure (400 Bad Request) on non-existent or empty directories.

## Success Criteria
- [ ] All 3 tasks verified passing with runnable commands
- [ ] Must-haves confirmed
- [ ] No regressions in test suite
