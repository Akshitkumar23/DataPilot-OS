---
phase: 9
plan: 2
wave: 2
depends_on: ["1"]
gap_closure: false
---

# Plan 9.2: API Integration & Governance Hooks

## Objective
Expose the enterprise data governance and PII sanitization engine via dedicated FastAPI REST endpoints (`backend/api/governance_routes.py` registered in `backend/main.py`) and wire automated governance hooks into dataset ingestion (`backend/api/datasets.py`) and LLM prompt generation (`modules/semantic_planner.py`). This guarantees that incoming datasets are automatically profiled for sensitive PII columns, user queries and table sample previews are tokenized into safe pseudonyms before touching LLM prompts, and authorized users can inspect audit ledgers or detokenize outputs for verified reports. Verify the complete integration with an end-to-end integration test suite (`tests/test_governance_integration.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 2: Enterprise Data Governance & PII Sanitizer)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 9: API Integration & Governance Hooks)
- [backend/main.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/main.py) (FastAPI app router configuration)
- [backend/governance/pii_sanitizer.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/governance/pii_sanitizer.py) (Phase 9.1 PII Scanner & Reversible Token Vault)
- [backend/api/datasets.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/api/datasets.py) (Dataset ingestion & profile pipeline)
- [modules/semantic_planner.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/modules/semantic_planner.py) (Natural language query planner & LLM prompt assembler)

## Tasks

<task type="auto">
  <name>Implement Governance & PII REST API Router and Register in Main Application</name>
  <files>
    backend/api/governance_routes.py
    backend/main.py
  </files>
  <action>
    Create `backend/api/governance_routes.py` providing REST endpoints for PII scanning, tokenization, authorized detokenization, audit logging, and status reporting, and register the router in `backend/main.py`.

    Steps:
    1. Define request and response Pydantic models in `backend/api/governance_routes.py`:
       - `PIIScanRequest`: `text: Optional[str] = None`, `dataset_id: Optional[str] = None`, `sample_size: int = 100`.
       - `PIITokenizeRequest`: `text: Optional[str] = None`, `dataset_id: Optional[str] = None`, `columns: Optional[List[str]] = None`.
       - `PIIDetokenizeRequest`: `text: Optional[str] = None`, `dataset_id: Optional[str] = None`, `authorized: bool = True`.
       - `PIIScanResponse`: `has_pii: bool`, `detected_entities: List[Dict[str, Any]]`, `entity_counts: Dict[str, int]`, `column_reports: Optional[Dict[str, Any]] = None`.
       - `PIITokenizeResponse`: `sanitized_text: Optional[str]`, `tokens_generated: List[Dict[str, Any]]`, `dataset_id: Optional[str]`.
       - `PIIDetokenizeResponse`: `detokenized_text: Optional[str]`, `authorized: bool`.
       - `GovernanceStatusResponse`: `vault_active: bool`, `total_tokens_stored: int`, `supported_detectors: List[str]`, `audit_records_count: int`.
    2. Implement REST endpoints under router `router = APIRouter(prefix="/api/governance/pii", tags=["governance-pii"])`:
       - `POST /api/governance/pii/scan`: Calls `PIIScanner.scan_text` for text input or `PIIScanner.scan_dataframe` if `dataset_id` is provided. Returns detected types, counts, and masked previews.
       - `POST /api/governance/pii/tokenize`: Calls `pii_vault.tokenize_text` or `pii_vault.tokenize_dataframe`. Returns sanitized string/dataframe confirmation and generated token metadata.
       - `POST /api/governance/pii/detokenize`: Validates caller authorization. If unauthorized, raises 403 or returns masked values; if authorized, returns recovered original text.
       - `GET /api/governance/pii/audit`: Query params `dataset_id: Optional[str] = None`, `entity_type: Optional[str] = None`, `limit: int = 50`. Returns `List[PIIAuditEntry]` from `pii_vault.get_audit_ledger()`.
       - `GET /api/governance/pii/status`: Returns `GovernanceStatusResponse` detailing vault health and supported detectors.
       - `POST /api/governance/pii/clear`: Clears in-memory vault mappings (for test fixtures or enterprise session resets).
    3. Register router in `backend/main.py`:
       - Import: `from backend.api.governance_routes import router as governance_pii_router`
       - Register: `app.include_router(governance_pii_router, dependencies=[Depends(verify_token)])`

    AVOID: Returning unmasked plaintext PII in scan responses or audit endpoints.
    USE: Proper HTTP status codes (200 OK, 400 Bad Request, 403 Forbidden, 404 Dataset Not Found) and Pydantic validation.
  </action>
  <verify>
    python -c "from backend.main import app; routes = [r.path for r in app.routes]; assert '/api/governance/pii/scan' in routes and '/api/governance/pii/audit' in routes and '/api/governance/pii/status' in routes; print('Governance PII API routes successfully verified in FastAPI app')"
  </verify>
  <done>
    `backend/api/governance_routes.py` is implemented and registered in `backend/main.py`; endpoints `/api/governance/pii/scan`, `/api/governance/pii/tokenize`, `/api/governance/pii/detokenize`, `/api/governance/pii/audit`, and `/api/governance/pii/status` respond correctly.
  </done>
</task>

<task type="auto">
  <name>Connect Automatic PII Sanitization Hooks into Dataset Ingestion and Semantic LLM Prompt Pipeline</name>
  <files>
    backend/api/datasets.py
    modules/semantic_planner.py
  </files>
  <action>
    Wire automated governance hooks into dataset profiling upon ingestion and into user query prompt generation before text reaches local or cloud LLMs.

    Steps:
    1. Hook into Dataset Ingestion (`backend/api/datasets.py`):
       - In `compute_profile_summary(df, dataset_id, name)`:
         Import `from backend.governance.pii_sanitizer import PIIScanner`.
         Execute `pii_report = PIIScanner.scan_dataframe(df, sample_size=100)`.
         Add `pii_profile` to the profile summary dictionary:
         ```python
         "pii_profile": {
             "has_pii": any(r.is_pii_column for r in pii_report.values()),
             "pii_columns": {col: [t.value for t in r.detected_types] for col, r in pii_report.items() if r.is_pii_column},
             "column_reports": {col: r.model_dump() for col, r in pii_report.items() if r.is_pii_column}
         }
         ```
       - Ensure `entry.knowledge_model["pii_profile"]` retains this metadata so frontend and downstream operators can immediately identify sensitive columns.
       - If environment variable `DATAPILOT_AUTO_MASK_PII` is enabled (or `auto_mask_pii` request flag is set), automatically call `pii_vault.tokenize_dataframe` on detected PII columns in `dataset_registry`.
    2. Hook into Semantic LLM Prompt Pipeline (`modules/semantic_planner.py`):
       - In `SemanticPlanner.plan_intent(query_raw, ...)`:
         Import `from backend.governance.pii_sanitizer import pii_vault`.
         Before assembling the prompt or calling `ollama_service.generate_response(OllamaRequest(prompt=current_prompt, ...))`:
         Sanitize the user query: `sanitized_query, query_entries = pii_vault.tokenize_text(query_raw, dataset_id=dataset_id, field="user_query")`.
         If `query_entries`:
           Log `PII_PROMPT_SANITIZED | Replaced {len(query_entries)} PII occurrences in query before LLM prompt dispatch`.
           Use `sanitized_query` for LLM prompt construction instead of raw query.
         If dataset schema previews, sample rows, or table descriptions are injected into system prompts or tool contracts:
           Sanitize sample values using `pii_vault.tokenize_text` to prevent leakage of customer identifiers into LLM prompts.
       - Ensure that any generated commands referencing `PII_*` tokens can either be passed to deterministic operators or de-tokenized when rendering final human-readable outputs.

    AVOID: Modifying numeric calculations or breaking column name resolutions.
    USE: Non-destructive tokenization where raw PII is mapped to consistent tokens (`PII_EMAIL_0001`, `PII_PAN_0001`) that preserve semantic structure for the LLM.
  </action>
  <verify>
    python -c "from backend.api.datasets import compute_profile_summary; from modules.semantic_planner import SemanticPlanner; print('PII governance hooks in datasets and semantic planner verified successfully')"
  </verify>
  <done>
    Dataset profiling automatically detects and catalogs PII columns; `SemanticPlanner` automatically intercepts and sanitizes raw PII before prompt generation.
  </done>
</task>

<task type="auto">
  <name>Author Adversarial Integration Test Suite for Governance API & LLM Sanitization Pipeline</name>
  <files>
    tests/test_governance_integration.py
  </files>
  <action>
    Create a comprehensive integration test suite in `tests/test_governance_integration.py` using FastAPI `TestClient(app)` to verify end-to-end PII protection across API endpoints, dataset ingestion, and prompt generation.

    Steps:
    1. Set up test environment:
       - Initialize `client = TestClient(app)`.
       - Clean vault state in test fixture via `POST /api/governance/pii/clear`.
    2. Test REST API endpoints:
       - `test_api_pii_scan_text`: Sends text with credit card (Luhn valid), PAN, and email to `/api/governance/pii/scan`. Verifies 200 OK, `has_pii=True`, and entity counts match.
       - `test_api_pii_tokenize_and_detokenize`: Submits text to `/api/governance/pii/tokenize`, asserts tokens are present in output, submits tokenized text to `/api/governance/pii/detokenize` with `authorized=True`, and verifies original string matches.
       - `test_api_pii_detokenize_unauthorized`: Submits tokenized text with `authorized=False` (or invalid auth header) and verifies rejection (403 Forbidden or protected placeholder).
       - `test_api_governance_audit_ledger`: Tokenizes multiple items, queries `/api/governance/pii/audit`, verifies all created entries are recorded, and verifies no raw credit card or PAN numbers appear in the audit response.
       - `test_api_governance_status`: Queries `/api/governance/pii/status` and verifies returned status contains active token counts and detector list.
    3. Test dataset ingestion governance:
       - `test_dataset_ingestion_detects_pii_columns`: Creates and registers a DataFrame containing synthetic customer records (`email`, `phone`, `pan_number`, `order_amount`), calls dataset profile, and verifies `pii_profile` in profile summary flags `email`, `phone`, and `pan_number` as PII columns while `order_amount` is not flagged.
    4. Test LLM prompt sanitization interception:
       - `test_semantic_planner_sanitizes_pii_before_llm`: Passes a raw query with sensitive customer PAN and email (e.g., "Find spending for customer ABCDE1234F with email vip.client@bank.com") to `SemanticPlanner`, captures the generated prompt, and verifies that the prompt sent to the LLM backend contains `PII_PAN_` and `PII_EMAIL_` with zero instances of the raw secrets.
    5. Test adversarial and edge cases:
       - `test_adversarial_spaced_and_masked_inputs`: Tests inputs designed to evade filters (e.g., spaced digits `4 9 9 2 ...`, mixed casing, Unicode text).
       - `test_empty_and_malformed_requests`: Verifies graceful 400/422 responses for empty or invalid bodies.

    AVOID: Mocking the API server; use real FastAPI `TestClient` and real regex/checksum algorithmic logic.
    USE: Pytest fixtures with clean vault resets before and after each test.
  </action>
  <verify>
    pytest tests/test_governance_integration.py -v
  </verify>
  <done>
    `tests/test_governance_integration.py` passes 100% of integration tests with real API calls, real DataFrame profiling, and prompt interception testing.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `backend/api/governance_routes.py` is implemented and registered in `backend/main.py`.
- [ ] Endpoints `/api/governance/pii/scan`, `/api/governance/pii/tokenize`, `/api/governance/pii/detokenize`, `/api/governance/pii/audit`, and `/api/governance/pii/status` function properly.
- [ ] Dataset profiling automatically catalogs PII columns and attaches `pii_profile` to knowledge models.
- [ ] `SemanticPlanner` automatically tokenizes PII in queries and sample data before LLM prompt dispatch.
- [ ] `tests/test_governance_integration.py` passes 100% with zero skips and zero failures.

## Success Criteria
- [ ] All 3 tasks verified passing
- [ ] Must-haves confirmed
- [ ] No regressions in existing test suite
