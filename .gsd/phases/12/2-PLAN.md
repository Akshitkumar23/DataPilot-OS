---
phase: 12
plan: 2
wave: 2
depends_on: ["1"]
files_modified:
  - backend/intelligence/intent_engine.py
  - backend/api/model_routes.py
  - backend/main.py
  - tests/test_model_integration.py
autonomous: true
gap_closure: false

must_haves:
  truths:
    - "IntentEngine uses ModelGateway for dynamic schema-constrained intent parsing across any active model provider"
    - "Model management REST API (/api/models/providers, /api/models/active, /api/models/ping, /api/models/test) allows inspecting and switching active LLM backends dynamically"
    - "Strict Zero Silent Fallback rule is enforced: attempting to switch to an offline model or querying an offline provider fails loudly with structured error contracts"
  artifacts:
    - "backend/intelligence/intent_engine.py updated to use ModelGateway"
    - "backend/api/model_routes.py exists and registered in backend/main.py"
    - "tests/test_model_integration.py exists and passes 100% of integration tests"
---

# Plan 12.2: Intelligence Engine Integration & Model Selection API

## Objective
Integrate the unified `ModelGateway` into DataPilot OS's analytical `IntentEngine` (`backend/intelligence/intent_engine.py`) and expose full model management, health probing, and dynamic provider switching capabilities via REST API endpoints (`backend/api/model_routes.py` registered in `backend/main.py`). This allows users and the workstation frontend to seamlessly discover installed Ollama models, connect to local embedded llama.cpp servers, or configure BYOK cloud endpoints (OpenAI, Anthropic) while guaranteeing that analytical intent parsing strictly adheres to the Zero Silent Fallback Rule and temperature=0.0 determinism. Complete integration is verified with an end-to-end integration test suite (`tests/test_model_integration.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 5: Multi-Model Gateway & Pluggable Providers)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 12: Unified Multi-Model Gateway & Dynamic Provider Adapters)
- [backend/intelligence/model_gateway.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/intelligence/model_gateway.py) (Phase 12.1 Model Gateway & Provider Adapters)
- [backend/intelligence/intent_engine.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/intelligence/intent_engine.py) (Existing analytical intent engine)
- [backend/main.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/main.py) (FastAPI app router configuration & health status)

## Tasks

<task type="auto">
  <name>Refactor IntentEngine to Utilize ModelGateway with Dynamic Schema Injection and Loud Failure Contracts</name>
  <files>
    backend/intelligence/intent_engine.py
  </files>
  <action>
    Refactor `IntentEngine` in `backend/intelligence/intent_engine.py` to route all intent analysis queries through `model_gateway` with strict JSON schema constraints and zero synthetic fallback.

    Steps:
    1. Update imports:
       - Import `model_gateway`, `ModelRequest`, and `ProviderType` from `backend.intelligence.model_gateway`.
       - Import `ErrorState` and `DataPilotError` from `backend.core.error_states`.
    2. Maintain `IntentSchema` Pydantic model with strict typed validation:
       - Fields: `objective`, `analysis_type`, `metrics`, `dimensions`, `time_dimension`, `operations`, `visualizations`, `filters`, `requires_clarification`, `clarification_questions`, `intent_complete`, `ambiguities`, `assumptions`, `confidence`.
    3. Update `IntentEngine.analyze(...)`:
       - Check `dataset_context`: If missing or invalid, return `DataPilotError(code=ErrorState.DATASET_NOT_CONNECTED, ...)`.
       - Build dataset context prompt via `self._build_dataset_context_prompt(dataset_context)`.
       - Build system prompt instructing model to output strictly valid JSON conforming to the requested schema, and prohibiting mathematical hallucination or calculation.
       - Construct `ModelRequest`:
         * `prompt`: Natural language user query + dataset schema context.
         * `system_prompt`: Strict analytical role instructions.
         * `response_schema`: `IntentSchema.model_json_schema()`.
         * `temperature`: 0.0 (enforcing determinism).
         * `timeout_sec`: Configurable planner timeout (default 60s).
       - Call `resp = model_gateway.generate_structured(req)`.
       - Enforce Strict Zero Silent Fallback Rule:
         * If `not resp.success`: Return `DataPilotError(code=ErrorState.INTENT_INCOMPLETE, message=f"Model provider '{resp.provider}' failed: {resp.error_message}", stage="intent_engine", recoverable=True, required_action=f"Check model provider '{resp.provider}' status or switch provider in settings")`.
         * NEVER guess column names via regex or return fabricated default intent schemas.
       - If `resp.success`: Parse `IntentSchema.model_validate(resp.parsed_json or {})`.
       - Validate intent against dataset columns via `_validate_intent_against_dataset(intent, dataset_context)`:
         * If mentioned metrics, dimensions, or time dimension do not exist in dataset context, add issues to `intent.ambiguities`, set `intent.requires_clarification = True` and `intent.intent_complete = False`.
       - Return validated `IntentSchema` (or `DataPilotError`).
    4. Maintain `is_equivalent(intent_a, intent_b)` method and `intent_engine = IntentEngine()` singleton export for backward compatibility with `/api/chat` and existing workflows.

    AVOID: Breaking existing callers (`/api/chat`, etc.) by altering `intent_engine.analyze(...)` signature or return types.
    USE: Structured `DataPilotError` envelopes consistent with `backend.core.error_states.ErrorState`.
  </action>
  <verify>
    python -c "from backend.intelligence.intent_engine import intent_engine, IntentSchema; print('IntentEngine successfully loaded with ModelGateway backend')"
  </verify>
  <done>
    `IntentEngine.analyze` routes through `model_gateway`, enforces dynamic schema validation, adheres to Zero Silent Fallback, and exports the `intent_engine` singleton.
  </done>
</task>

<task type="auto">
  <name>Implement Model Management REST API Router and Register in Main Application</name>
  <files>
    backend/api/model_routes.py
    backend/main.py
  </files>
  <action>
    Create `backend/api/model_routes.py` providing REST endpoints for dynamic provider inspection, health checks, and active model switching, and register it in `backend/main.py`.

    Steps:
    1. Create `backend/api/model_routes.py`:
       - Define `router = APIRouter(prefix="/api/models", tags=["models"])`.
       - Define Pydantic request & response schemas:
         * `SwitchProviderRequest`: `provider: str`, `model: Optional[str] = None`, `endpoint_url: Optional[str] = None`, `api_key: Optional[str] = None`.
         * `PingProviderRequest`: `provider: str`, `endpoint_url: Optional[str] = None`.
         * `ModelTestRequest`: `prompt: str = "Respond with JSON status: OK"`, `model: Optional[str] = None`.
         * `ProviderInfoResponse`: `provider: str`, `is_available: bool`, `endpoint_url: str`, `available_models: List[str]`, `latency_ms: Optional[float]`, `error_message: Optional[str]`.
         * `ActiveModelStatusResponse`: `active_provider: str`, `active_model: str`, `is_available: bool`, `endpoint_url: str`.
       - Endpoints:
         * `GET /api/models/providers`: Returns list of all supported providers (`ollama`, `llama_cpp`, `openai_compatible`, `anthropic`) with health status, endpoint URLs, and available models.
         * `GET /api/models/active`: Returns current active provider, active model, and availability status.
         * `POST /api/models/active`: Switches active provider. Validates provider exists and is online. If offline, returns HTTP 400 with structured error (Zero Silent Fallback).
         * `POST /api/models/ping`: Pings a provider endpoint on-demand to test connectivity without switching active provider.
         * `POST /api/models/test`: Sends a test request through the active provider to verify completion latency and structured parsing.
    2. Register router in `backend/main.py`:
       - Import: `from backend.api.model_routes import router as model_router`.
       - Add `app.include_router(model_router, dependencies=[Depends(verify_token)])`.
       - Update health status check in `/api/health` to reflect active model gateway provider status.

    AVOID: Silently ignoring ping failures when switching providers.
    USE: FastAPI dependency injection (`Depends(verify_token)`) and structured JSON error responses.
  </action>
  <verify>
    python -c "from backend.api.model_routes import router; print('Model routes registered with', len(router.routes), 'endpoints')"
  </verify>
  <done>
    `backend/api/model_routes.py` exposes 5 endpoints, registered in `backend/main.py`, and verified importable.
  </done>
</task>

<task type="auto">
  <name>Build End-to-End Integration and Adversarial Test Suite for Model Gateway and API</name>
  <files>
    tests/test_model_integration.py
  </files>
  <action>
    Create comprehensive integration tests in `tests/test_model_integration.py` verifying the full interaction between `model_routes.py`, `ModelGateway`, and `IntentEngine`.

    Steps:
    1. REST API Integration Tests:
       - Use FastAPI `TestClient` with authenticated token header (`X-Auth-Token`).
       - Test `GET /api/models/providers`: Returns status for all registered providers.
       - Test `GET /api/models/active`: Returns active provider and model.
       - Test `POST /api/models/ping`: Tests ping against mock-online and mock-offline endpoints.
       - Test `POST /api/models/active`:
         * Switch to a verified healthy provider returns 200 and updates active provider.
         * Attempting to switch to an unreachable provider returns HTTP 400 with explicit error message (Zero Silent Fallback) and leaves active provider unchanged.
       - Test `POST /api/models/test`: Verifies test completion execution.
    2. IntentEngine End-to-End Integration Tests:
       - Test `intent_engine.analyze(...)` with mock Ollama adapter: Verifies structured `IntentSchema` returned.
       - Test dynamic provider switch: Switch to OpenAI-compatible adapter; call `intent_engine.analyze(...)`; verify request routes to OpenAI adapter and produces valid `IntentSchema`.
       - Test provider failure & Zero Silent Fallback: Simulate offline provider; verify `intent_engine.analyze(...)` returns `DataPilotError(code=ErrorState.INTENT_INCOMPLETE, ...)` and does NOT guess or fabricate an intent.
       - Test column validation: Mention non-existent column; verify intent is returned with `requires_clarification=True` and ambiguity noted.
       - Test missing dataset context: Verifies `ErrorState.DATASET_NOT_CONNECTED`.

    AVOID: Depending on external running servers (live Ollama / external internet) in the test suite; use mock HTTP transports.
    USE: `pytest` and `TestClient` from `fastapi.testclient`.
  </action>
  <verify>
    pytest tests/test_model_integration.py -v
  </verify>
  <done>
    `tests/test_model_integration.py` passes 100% of integration tests with 0 failures and 0 warnings.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `backend/intelligence/intent_engine.py` routes all analytical planning through `ModelGateway`
- [ ] `backend/api/model_routes.py` is registered in `backend/main.py` and exposes all provider query, ping, test, and active switching endpoints
- [ ] Strict Zero Silent Fallback Rule is verified end-to-end: offline models return structured `DataPilotError` and rejected switches return HTTP 400
- [ ] `pytest tests/test_model_integration.py` passes with 100% success

## Success Criteria
- [ ] All tasks verified passing with exit code 0
- [ ] Must-haves confirmed
- [ ] Zero regressions in existing codebase
