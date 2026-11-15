---
phase: 8
plan: 2
wave: 2
depends_on: ["1"]
gap_closure: false
---

# Plan 8.2: API Route Integration & Studio Hooking

## Objective
Expose the cryptographic execution receipt engine via dedicated FastAPI endpoints (`backend/api/receipt_routes.py` registered in `backend/main.py`) and wire automatic receipt emission hooks into all DataPilot OS studios (Clean & Transform, EDA, ML, Time Series, SQL, Reports). This ensures every completed analytical task automatically produces an immutable, cryptographically signed receipt that can be queried, verified for tampering, and exported as `.receipt.json` or standalone verified HTML badges. Verify the complete lifecycle with an integration test suite (`tests/test_receipt_integration.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 1: Verifiable Execution Receipts)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 8: API Route Integration & Studio Hooking)
- [backend/main.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/main.py) (FastAPI app router configuration)
- [backend/ds_engine/execution_receipt.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/ds_engine/execution_receipt.py) (Phase 8.1 Cryptographic Receipt Engine)
- [backend/api/operations.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/api/operations.py) (Governed operations router)
- [backend/api/eda.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/api/eda.py) (Governed EDA router)

## Tasks

<task type="auto">
  <name>Implement Receipts REST API Router and Register in Main Application</name>
  <files>
    backend/api/receipt_routes.py
    backend/main.py
  </files>
  <action>
    Create `backend/api/receipt_routes.py` with full REST API endpoints for receipt querying, verification, and export, and register it in `backend/main.py`.

    Steps:
    1. Create `backend/api/receipt_routes.py`:
       - Define `router = APIRouter(prefix="/api/receipts", tags=["receipts"])`.
       - Implement in-memory thread-safe `ReceiptRepository` (with optional disk caching in `.datapilot/receipts/` or memory fallback):
         * `save_receipt(receipt: ExecutionReceipt) -> None`
         * `get_receipt(receipt_id: str) -> Optional[ExecutionReceipt]`
         * `get_latest(dataset_id: Optional[str] = None) -> Optional[ExecutionReceipt]`
         * `list_receipts(dataset_id: Optional[str] = None, limit: int = 50) -> List[ExecutionReceipt]`
         * `clear() -> None` (for clean test fixtures)
       - Endpoints:
         * `POST /api/receipts/verify`: Accepts either `{ "receipt": dict }` or `{ "receipt_id": str }`. Calls `verify_receipt(...)`. Returns `{ "valid": bool, "tampered": bool, "receipt_id": str, "payload_hash": str, "signature": str, "checks_passed": dict, "reason": Optional[str] }`.
         * `GET /api/receipts/latest`: Query param `dataset_id: Optional[str] = None`. Returns the latest `ExecutionReceipt` object or 404 if no receipts exist.
         * `GET /api/receipts/{receipt_id}`: Returns receipt by ID or raises 404.
         * `GET /api/receipts`: Query params `dataset_id: Optional[str] = None`, `limit: int = 50`. Returns list of receipts.
         * `POST /api/receipts/export`: Request body `{ "receipt_id": str, "format": "json" | "html" }`. Fetches receipt, generates either formatted `.receipt.json` (media_type="application/json") or standalone HTML badge (media_type="text/html; charset=utf-8"), with `Content-Disposition: attachment; filename="{receipt_id}.[receipt.json|html]"`.
    2. Register router in `backend/main.py`:
       - Import: `from backend.api.receipt_routes import router as receipts_router, receipt_repo`
       - Register: `app.include_router(receipts_router, dependencies=[Depends(verify_token)])`

    AVOID: Hardcoded mock receipt data or skipping verification checks in endpoints.
    USE: Pydantic request models with explicit validation, typed response dictionaries, and proper HTTP error codes (404 for unknown receipt IDs, 422 for malformed payloads).
  </action>
  <verify>
    python -c "from backend.main import app; routes = [r.path for r in app.routes]; assert '/api/receipts/verify' in routes and '/api/receipts/latest' in routes and '/api/receipts/export' in routes; print('Receipts API routes successfully verified in FastAPI app')"
  </verify>
  <done>
    `backend/api/receipt_routes.py` is registered in `backend/main.py`; endpoints `/api/receipts/verify`, `/api/receipts/latest`, `/api/receipts/{receipt_id}`, `/api/receipts`, and `/api/receipts/export` respond correctly.
  </done>
</task>

<task type="auto">
  <name>Hook Automatic Receipt Emission into Clean, Transform, EDA, ML, Time Series, SQL, and Reports Studios</name>
  <files>
    backend/ds_engine/execution_receipt.py
    backend/api/operations.py
    backend/api/eda.py
    backend/api/ml.py
    backend/api/timeseries.py
    backend/api/sql.py
    backend/api/reports.py
  </files>
  <action>
    Wire automatic receipt emission hooks into the completion handlers of all studio routers so that every successful analytical operation automatically emits a signed, verifiable execution receipt.

    Steps:
    1. In `backend/ds_engine/execution_receipt.py`, implement helper function `emit_studio_receipt(...)`:
       - Accepts: `task_name`, `capability`, `dataset_id`, `dataset_name`, `df_before`, `df_after`, `code`, `execution_type`, `parameters`, `verification_checks`, `model_info`, `artifacts`.
       - Computes dataset SHA-256 fingerprint, schema snapshot hash, AST/code hash, and output artifact hashes.
       - Signs the receipt via `ReceiptSigner.sign_receipt` and stores it into `receipt_repo`.
       - Returns the signed `ExecutionReceipt`.
    2. Hook into `backend/api/operations.py` (Clean & Transform):
       - In `_execute_governed_pipeline`, when `is_preview=False` and status is "SUCCEEDED":
         Call `emit_studio_receipt(capability="DATA_CLEAN" | "TRANSFORM", task_name=req.operation, df_before=df, df_after=out_df, code=code, ...)`
         Add `receipt_id: str` and `receipt: dict` to the returned JSON response.
    3. Hook into `backend/api/eda.py` (EDA & Statistics):
       - In `_execute_eda_operation`, upon successful computation:
         Call `emit_studio_receipt(capability="EDA", task_name=canonical_op, df_before=df, df_after=df, verification_checks={"bessel_ddof_checked": True, "tukey_fences_applied": True}, ...)`
         Add `receipt_id: str` and `receipt: dict` to the returned JSON response.
    4. Hook into `backend/api/ml.py` (Supervised ML Studio):
       - Upon successful model training or prediction:
         Call `emit_studio_receipt(capability="ML", task_name=model_type, verification_checks={"leak_guard_validated": True}, artifacts=[model_artifact], ...)`
         Add `receipt_id: str` and `receipt: dict` to the response.
    5. Hook into `backend/api/timeseries.py` (Time Series Studio):
       - Upon stationarity analysis or forecast completion:
         Call `emit_studio_receipt(capability="TIMESERIES", task_name=method, verification_checks={"joint_stationarity_evaluated": True, "chronological_holdout_enforced": True}, ...)`
         Add `receipt_id: str` and `receipt: dict` to the response.
    6. Hook into `backend/api/sql.py` (DuckDB SQL Studio):
       - Upon query execution:
         Call `emit_studio_receipt(capability="SQL", task_name="DUCKDB_QUERY", code=query, execution_type="SQL", ...)`
         Add `receipt_id: str` and `receipt: dict` to the response.
    7. Hook into `backend/api/reports.py` (Analytical Reports Studio):
       - When generating evidence package, harvest recent execution receipts and include receipt verification metadata in the report evidence.

    AVOID: Breaking existing API response contracts; add `receipt_id` and `receipt` as additive top-level keys without altering existing fields.
    USE: Safe exception handling around emission so analytical tasks never fail purely due to receipt storage issues while logging errors loudly.
  </action>
  <verify>
    python -c "from backend.api.operations import router as ops_r; from backend.api.eda import router as eda_r; print('Studio routers imported successfully with receipt hooks')"
  </verify>
  <done>
    Studio operations across Clean, Transform, EDA, ML, Time Series, SQL, and Reports automatically emit cryptographic execution receipts upon completion, returning `receipt_id` in response payloads.
  </done>
</task>

<task type="auto">
  <name>Author Adversarial Integration Test Suite for Receipt Lifecycle & Studio Verification</name>
  <files>
    tests/test_receipt_integration.py
  </files>
  <action>
    Write a comprehensive pytest integration test suite in `tests/test_receipt_integration.py` testing the complete receipt lifecycle via FastAPI `TestClient(app)`.

    Steps:
    1. Set up clean test fixtures with `TestClient(app)` and dynamic synthetic test datasets registered into `dataset_registry`.
    2. Test end-to-end studio receipt emission:
       - `test_clean_operation_emits_receipt`: Executes a governed clean operation (e.g. `fill_mean`), verifies HTTP 200, checks response contains `receipt_id`, queries `GET /api/receipts/latest`, and asserts receipt capability is "DATA_CLEAN" with non-empty input/output SHA-256 hashes.
       - `test_eda_operation_emits_receipt_with_bessel_check`: Executes descriptive statistics on numeric columns, asserts response contains `receipt_id`, queries receipt, and verifies `verification_checks.bessel_ddof_checked` is `True`.
       - `test_sql_operation_emits_receipt_with_query_hash`: Executes DuckDB SQL query, asserts response contains `receipt_id`, and verifies `code_record.execution_type` is "SQL" with matching AST/query hash.
    3. Test verification endpoint (`POST /api/receipts/verify`):
       - `test_verify_authentic_receipt`: Submits genuine receipt to `/api/receipts/verify`, asserts `{ "valid": true, "tampered": false }`.
       - `test_verify_tampered_receipt_fails`: Mutates payload (e.g., changes `row_count` or modifies `raw_code`), submits to `/api/receipts/verify`, and asserts `{ "valid": false, "tampered": true }`.
    4. Test export endpoint (`POST /api/receipts/export`):
       - `test_export_receipt_json`: Requests JSON format, checks 200 OK, `application/json` Content-Type, valid JSON structure with signature.
       - `test_export_receipt_html`: Requests HTML format, checks 200 OK, `text/html` Content-Type, presence of SVG shield, dark workstation CSS, and verified seal.
    5. Test adversarial error handling:
       - `test_verify_nonexistent_receipt_id`: Asserts 404 for unknown receipt IDs.
       - `test_export_nonexistent_receipt`: Asserts 404 for unknown receipt exports.
       - `test_receipt_history_filtering`: Runs multiple operations across 2 distinct datasets and verifies `GET /api/receipts?dataset_id=...` correctly filters history.

    AVOID: Mocking the API or database; use real FastAPI `TestClient` and real DataFrame operations.
    USE: Pytest assertions with explicit validation of cryptographic attributes and tamper detection.
  </action>
  <verify>
    pytest tests/test_receipt_integration.py -v
  </verify>
  <done>
    `tests/test_receipt_integration.py` passes 100% of tests with real API calls, real cryptographic verification, and adversarial tamper testing.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `backend/api/receipt_routes.py` is implemented and registered in `backend/main.py`.
- [ ] Endpoints `/api/receipts/verify`, `/api/receipts/latest`, `/api/receipts/{receipt_id}`, `/api/receipts`, and `/api/receipts/export` function properly.
- [ ] Clean, Transform, EDA, ML, Time Series, SQL, and Reports studios automatically emit signed execution receipts on task completion.
- [ ] Tampered receipt payloads are flagged with `valid=False, tampered=True`.
- [ ] `tests/test_receipt_integration.py` passes 100% with zero skips and zero failures.

## Success Criteria
- [ ] All 3 tasks verified passing
- [ ] Must-haves confirmed
- [ ] No regressions in existing test suite
