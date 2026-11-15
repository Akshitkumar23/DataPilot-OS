---
phase: 8
plan: 1
wave: 1
depends_on: []
gap_closure: false
---

# Plan 8.1: Core Cryptographic Receipt Engine

## Objective
Implement the immutable cryptographic execution receipt engine for DataPilot OS (`backend/ds_engine/execution_receipt.py`). This engine records SHA-256 fingerprints of input datasets, schema snapshots, exact AST/SQL/Python code, statistical validation check results (Bessel $ddof=1$, leak guard validation, Tukey fences), prompt and model version tracking, and output artifact hashes. It secures every execution with an HMAC-SHA256 signature for tamper-proof provenance, exports receipts to `.receipt.json` and standalone verified HTML badges, and is verified with a comprehensive unit test suite (`tests/test_execution_receipt.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 1: Verifiable Execution Receipts & Provenance)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 8: Verifiable Execution Receipts)
- [backend/ds_engine/dataset_profiler.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/ds_engine/dataset_profiler.py) (Dataset hashing & profile schema)
- [backend/persistence/provenance_store.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/persistence/provenance_store.py) (Provenance event model & snapshot tracking)

## Tasks

<task type="auto">
  <name>Implement Core Execution Receipt Data Models, Cryptographic Fingerprinting, and HMAC Signing Engine</name>
  <files>
    backend/ds_engine/execution_receipt.py
  </files>
  <action>
    Construct the cryptographic execution receipt engine in `backend/ds_engine/execution_receipt.py` using Pydantic models and Python's `hashlib` and `hmac` standard modules.

    Steps:
    1. Define typed Pydantic models:
       - `DatasetFingerprint`: `dataset_id`, `dataset_name`, `sha256_hash` (computed via `DatasetProfiler.compute_hash` or SHA-256 of data bytes), `row_count`, `column_count`.
       - `SchemaSnapshot`: `columns` (name to dtype mapping), `null_counts` (dict), `schema_hash` (SHA-256 of canonical JSON schema).
       - `CodeExecutionRecord`: `execution_type` ("PYTHON", "SQL", "PIPELINE"), `raw_code` (str), `ast_hash` (SHA-256 of normalized code/AST string), `parameters` (dict).
       - `VerificationChecks`: `bessel_ddof_checked` (bool, documenting $ddof=1$ sample variance), `leak_guard_validated` (bool, documenting train/test preprocessing isolation), `tukey_fences_applied` (bool, documenting $[Q_1 - 1.5\text{IQR}, Q_3 + 1.5\text{IQR}]$ bounds), `custom_checks` (Dict[str, Any]).
       - `ModelTrackingRecord`: `model_id` (str), `provider` (str), `prompt_hash` (Optional[str]), `prompt_template` (Optional[str]), `temperature` (Optional[float]).
       - `ArtifactFingerprint`: `artifact_name` (str), `artifact_type` (str: "DATAFRAME" | "MODEL" | "CHART" | "REPORT" | "METRIC_TABLE"), `sha256_hash` (str), `shape_or_size` (Optional[str]).
       - `ExecutionReceipt`: Complete immutable receipt containing `receipt_id` (UUIDv4 string), `timestamp` (UTC ISO8601), `task_name` (str), `capability` (str: "CLEAN" | "TRANSFORM" | "EDA" | "ML" | "TIMESERIES" | "SQL" | "REPORTS"), `status` ("SUCCESS" | "FAILED"), `inputs` (List[DatasetFingerprint]), `schema_snapshot` (SchemaSnapshot), `code_record` (CodeExecutionRecord), `verification_checks` (VerificationChecks), `model_tracking` (ModelTrackingRecord), `outputs` (List[ArtifactFingerprint]), `payload_hash` (SHA-256 hex digest of canonical serialized receipt content excluding signature), `signature` (HMAC-SHA256 hex digest), `signing_key_id` (str).
    2. Implement `ReceiptSigner`:
       - `compute_payload_hash(receipt_dict: Dict[str, Any]) -> str`: Strips `signature` and `payload_hash`, sorts keys deterministically, serializes to canonical JSON UTF-8 bytes, and returns SHA-256 hex digest.
       - `sign_receipt(receipt: ExecutionReceipt, secret_key: Optional[str] = None) -> ExecutionReceipt`: Generates HMAC-SHA256 of `payload_hash` using configured `DATAPILOT_SIGNING_KEY` (or generated runtime key) and populates `signature` and `payload_hash`.
       - `verify_signature(receipt: ExecutionReceipt, secret_key: Optional[str] = None) -> ReceiptVerificationResult`: Recomputes `payload_hash`, verifies HMAC-SHA256 signature using `hmac.compare_digest`. Returns `ReceiptVerificationResult(valid=bool, tampered=bool, reason=Optional[str], checks_passed=Dict[str, bool])`.
    3. Implement factory helper `create_execution_receipt(...)` that accepts runtime execution context (DataFrames before/after, code executed, model parameters, verification checks) and returns a signed `ExecutionReceipt`.

    AVOID: Hardcoded secret keys or static timestamps; use environment variable `DATAPILOT_SIGNING_KEY` with fallback to a securely generated process-lifetime token.
    USE: Deterministic JSON serialization (`json.dumps(..., sort_keys=True, separators=(',', ':'))`) and `hmac.compare_digest` to prevent timing attacks.
  </action>
  <verify>
    python -c "from backend.ds_engine.execution_receipt import ExecutionReceipt, create_execution_receipt, verify_receipt; print('ExecutionReceipt module successfully imported')"
  </verify>
  <done>
    All data models and `ReceiptSigner` are implemented; helper `create_execution_receipt` creates validly signed receipts and detects any tampering with `tampered=True, valid=False`.
  </done>
</task>

<task type="auto">
  <name>Implement Receipt JSON Serialization and Standalone Verified HTML Badge Exporter</name>
  <files>
    backend/ds_engine/execution_receipt.py
  </files>
  <action>
    Add serialization and standalone verified HTML badge export capabilities to `backend/ds_engine/execution_receipt.py`.

    Steps:
    1. Implement JSON export/import methods:
       - `ExecutionReceipt.to_receipt_json(indent: int = 2) -> str`: Formats receipt as canonical `.receipt.json` with indentation for human auditability.
       - `ExecutionReceipt.from_receipt_json(json_str: str) -> ExecutionReceipt`: Deserializes and validates JSON string into typed `ExecutionReceipt`.
    2. Implement HTML badge exporter `ReceiptHTMLExporter.render_badge(receipt: ExecutionReceipt, verified: bool = True) -> str`:
       - Generates self-contained, offline-first HTML document with embedded CSS.
       - Theme matches DataPilot OS dark workstation aesthetic: `#090d16` canvas background, `#0f172a` container cards, `#1e293b` borders, `#22c55e` emerald green verification badges, and high-contrast typography.
       - Top Header: DataPilot OS Cryptographic Shield SVG icon, Verified Execution Receipt title, receipt ID, execution timestamp, and status indicator.
       - Provenance Audit Grid:
         * Input Dataset SHA-256 fingerprint, row/col counts.
         * Schema snapshot hash.
         * Code/AST SHA-256 digest with collapsible executed code block.
         * Mathematical Verification Matrix: Bessel $ddof=1$ sample correction indicator, Leak Guard validation tag, Tukey fence outlier bounds.
         * Model & Prompt tracking (provider, model ID, prompt hash).
         * Output Artifacts table with SHA-256 hashes.
       - Cryptographic Seal: HMAC-SHA256 signature block, payload hash, signing key ID, and verification timestamp.
       - Print Optimization: `@media print` CSS block that adapts background to clean high-contrast white paper format for physical audit filing or PDF printing.

    AVOID: External CDN links (Google Fonts, FontAwesome, external CSS); all styles, fonts, and SVG icons must be completely self-contained for 100% offline air-gapped compliance.
    USE: Standalone CSS with SVG icons and flex/grid workstation layout.
  </action>
  <verify>
    python -c "from backend.ds_engine.execution_receipt import ReceiptHTMLExporter; html = ReceiptHTMLExporter.render_badge_demo(); assert '<svg' in html and 'DataPilot OS' in html; print('HTML badge exporter successfully verified')"
  </verify>
  <done>
    `ExecutionReceipt.to_receipt_json()` and `ReceiptHTMLExporter.render_badge()` generate valid `.receipt.json` strings and standalone air-gapped HTML badges containing cryptographic hashes and SVG seals.
  </done>
</task>

<task type="auto">
  <name>Author Comprehensive Unit Test Suite for Cryptographic Engine & Tamper Detection</name>
  <files>
    tests/test_execution_receipt.py
  </files>
  <action>
    Write a comprehensive pytest unit test suite in `tests/test_execution_receipt.py` validating the cryptographic receipt engine across real synthetic datasets and adversarial tampering attempts.

    Steps:
    1. Test genuine receipt creation:
       - `test_receipt_creation_from_real_dataframe`: Generates synthetic DataFrame, builds receipt, asserts all hashes (input, schema, AST, output) are genuine 64-character hex SHA-256 strings.
    2. Test mathematical verification checks:
       - `test_verification_checks_bessel_and_leak_guard`: Verifies that Bessel $ddof=1$ flag, Tukey fences outlier boundary values, and leak guard attributes are faithfully recorded and non-null.
    3. Test HMAC signing and verification:
       - `test_hmac_signature_verification_success`: Asserts `verify_receipt(receipt)` returns `valid=True, tampered=False` for authentic receipts.
    4. Test adversarial tamper detection:
       - `test_tamper_detection_on_mutated_code`: Alters 1 character in `raw_code` and asserts `verify_receipt(tampered)` flags `valid=False, tampered=True`.
       - `test_tamper_detection_on_mutated_dataset_hash`: Alters input SHA-256 hash and asserts verification fails.
       - `test_tamper_detection_on_mutated_verification_check`: Flips `bessel_ddof_checked` from True to False and asserts verification fails.
    5. Test JSON roundtrip:
       - `test_receipt_json_roundtrip`: Verifies that `from_receipt_json(receipt.to_receipt_json())` produces an identical object with matching signature and verification validity.
    6. Test HTML badge generation:
       - `test_html_badge_air_gapped_structure`: Asserts output HTML contains valid SVG shield, dark workstation CSS, no external http/https CDN references, and contains the truncated HMAC signature and SHA-256 digests.
    7. Test anti-hardcoding across domains:
       - `test_receipt_anti_hardcoding_across_domains`: Runs receipt generation across 3 randomized unseen domain schemas (telemetry, e-commerce, healthcare) ensuring zero hardcoded domain nouns or column names.

    AVOID: Mocking `hashlib` or `hmac`. Use real cryptographic calculations and real DataFrame operations.
    USE: Pytest parameterization and real randomized synthetic data.
  </action>
  <verify>
    pytest tests/test_execution_receipt.py -v
  </verify>
  <done>
    `tests/test_execution_receipt.py` passes 100% of test cases with zero skips and zero failures.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `backend/ds_engine/execution_receipt.py` exists with complete typed models: `ExecutionReceipt`, `DatasetFingerprint`, `SchemaSnapshot`, `CodeExecutionRecord`, `VerificationChecks`, `ArtifactFingerprint`.
- [ ] SHA-256 hashing covers input datasets, schemas, execution code, and output artifacts.
- [ ] HMAC-SHA256 signature generation and tamper verification successfully detect any payload modification.
- [ ] Standalone HTML badge is 100% offline air-gapped compliant with zero external CDN dependencies.
- [ ] `tests/test_execution_receipt.py` passes with full cryptographic and adversarial coverage.

## Success Criteria
- [ ] All 3 tasks verified passing
- [ ] Must-haves confirmed
- [ ] No regressions in existing test suite
