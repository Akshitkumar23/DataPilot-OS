---
phase: 12
plan: 1
wave: 1
depends_on: []
files_modified:
  - backend/intelligence/model_gateway.py
  - tests/test_model_gateway.py
autonomous: true
gap_closure: false

must_haves:
  truths:
    - "ModelGateway provides a unified pluggable provider architecture supporting OllamaAdapter, LlamaCppAdapter, OpenAICompatibleAdapter, and AnthropicAdapter"
    - "Strict Zero Silent Fallback Rule is enforced: if a model fails, times out, or is offline, the gateway fails loudly with structured error contracts and never swaps models or fabricates outputs"
    - "Dynamic schema injection and deterministic temperature=0.0 parsing validate structured JSON outputs against Pydantic models or JSON schemas"
  artifacts:
    - "backend/intelligence/model_gateway.py exists with BaseModelAdapter, OllamaAdapter, LlamaCppAdapter, OpenAICompatibleAdapter, AnthropicAdapter, and ModelGateway"
    - "tests/test_model_gateway.py exists and passes 100% of gateway and adapter unit tests"
---

# Plan 12.1: Core Model Gateway & Dynamic Provider Adapters

## Objective
Implement DataPilot OS's unified multi-model gateway and pluggable provider adapters (`backend/intelligence/model_gateway.py`). This decouples probabilistic semantic intent parsing and LLM reasoning from hardcoded Ollama dependencies, enabling sovereign air-gapped operation with local Ollama, embedded llama.cpp / GGUF server, and BYOK cloud endpoints (OpenAI, Anthropic, OpenRouter, vLLM). It strictly enforces the **Zero Silent Fallback Rule** (failing loudly with explicit structured error envelopes whenever a model is unavailable or encounters an error, with zero silent provider switching or synthetic fallbacks), dynamic JSON schema injection, and deterministic temperature=0.0 parsing. Complete functionality is verified via a comprehensive unit test suite (`tests/test_model_gateway.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 5: Multi-Model Gateway & Pluggable Providers)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 12: Unified Multi-Model Gateway & Dynamic Provider Adapters)
- [backend/intelligence/ollama_service.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/intelligence/ollama_service.py) (Existing Ollama request handling & schema patterns)
- [backend/core/error_states.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/core/error_states.py) (Structured error definitions & error codes)

## Tasks

<task type="auto">
  <name>Implement Pluggable Provider Adapters and Base Adapter Interface with Zero Silent Fallback</name>
  <files>
    backend/intelligence/model_gateway.py
  </files>
  <action>
    Construct the unified model adapter layer in `backend/intelligence/model_gateway.py` with typed Pydantic contracts and specialized provider adapters.

    Steps:
    1. Define typed Pydantic models and Enums:
       - `ProviderType(str, Enum)`: `OLLAMA = "ollama"`, `LLAMACPP = "llama_cpp"`, `OPENAI_COMPATIBLE = "openai_compatible"`, `ANTHROPIC = "anthropic"`.
       - `ModelRequest`:
         * `prompt: str`
         * `system_prompt: Optional[str] = None`
         * `response_schema: Optional[Union[Dict[str, Any], type[BaseModel]]] = None` (dynamic schema injection)
         * `temperature: float = 0.0` (deterministic parsing default)
         * `max_tokens: int = 2048`
         * `model: Optional[str] = None`
         * `timeout_sec: float = 60.0`
         * `extra_params: Dict[str, Any] = Field(default_factory=dict)`
       - `ModelResponse`:
         * `success: bool`
         * `content: Optional[str] = None`
         * `parsed_json: Optional[Dict[str, Any]] = None`
         * `latency_ms: float = 0.0`
         * `model_used: str = ""`
         * `provider: str = ""`
         * `token_usage: Dict[str, int] = Field(default_factory=dict)`
         * `error_code: Optional[str] = None`
         * `error_message: Optional[str] = None`
       - `ProviderHealthStatus`:
         * `is_available: bool`
         * `provider_type: str`
         * `endpoint_url: str`
         * `latency_ms: Optional[float] = None`
         * `available_models: List[str] = Field(default_factory=list)`
         * `active_model: Optional[str] = None`
         * `error_message: Optional[str] = None`
    2. Implement abstract base class `BaseModelAdapter(ABC)`:
       - Abstract methods:
         * `generate_completion(self, request: ModelRequest) -> ModelResponse`
         * `check_health(self) -> ProviderHealthStatus`
         * `list_models(self) -> List[str]`
       - Helper method: `_validate_and_parse_json(self, raw_text: str, schema: Optional[Union[Dict[str, Any], type[BaseModel]]]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]` that extracts JSON, validates against the provided Pydantic model or JSON schema, and returns `(parsed_dict, error_msg)`.
    3. Implement concrete adapters:
       - `OllamaAdapter(BaseModelAdapter)`:
         * Base URL: `http://localhost:11434` (configurable via `OLLAMA_URL` env var).
         * `generate_completion`: Calls `/api/generate` with `format="json"`, `temperature=0.0`, structured prompt, and schema constraint.
         * `check_health`: Calls `/api/tags` or `/api/version` with short health timeout. Parses available models.
         * `list_models`: Returns model tag names from `/api/tags`.
       - `LlamaCppAdapter(BaseModelAdapter)`:
         * Base URL: `http://localhost:8080` (configurable via `LLAMACPP_URL` env var).
         * `generate_completion`: Calls `/completion` or `/v1/chat/completions`. Translates `response_schema` into `json_schema` or BNF grammar constraint for deterministic decoding.
         * `check_health`: Calls `/health` or `/props`.
         * `list_models`: Returns configured model name from server properties.
       - `OpenAICompatibleAdapter(BaseModelAdapter)`:
         * Base URL: `http://localhost:8000/v1` or `https://api.openai.com/v1` (configurable via `OPENAI_API_BASE` or constructor).
         * API Key: Configurable via `OPENAI_API_KEY` or constructor.
         * `generate_completion`: Calls `/chat/completions` with `response_format={"type": "json_object"}` or strict `json_schema`, passing `temperature=0.0`. Works seamlessly with vLLM, LM Studio, OpenRouter, and OpenAI BYOK.
         * `check_health`: Calls `/models` or lightweight ping completion.
         * `list_models`: Parses `/models` endpoint response.
       - `AnthropicAdapter(BaseModelAdapter)`:
         * Base URL: `https://api.anthropic.com/v1` (configurable via `ANTHROPIC_API_BASE`).
         * API Key: Configurable via `ANTHROPIC_API_KEY`.
         * `generate_completion`: Calls `/messages` using tool definition or prefilled JSON assistance for strict schema adherence.
         * `check_health`: Calls `/models` or validates API key headers.
    4. Enforce Strict Zero Silent Fallback:
       - If any adapter encounters a network timeout, connection refused, HTTP 4xx/5xx, or invalid JSON output, it MUST return `ModelResponse(success=False, error_code=..., error_message=...)`.
       - NEVER catch errors and silently switch to another adapter.
       - NEVER return dummy or hardcoded synthetic intent responses.

    AVOID: Silent catch blocks (`except: pass`), mock fallbacks, or swapping to Ollama when OpenAI/llama.cpp fails.
    USE: Standard `urllib.request` or `httpx` with explicit timeouts, robust error logging, and standard Pydantic models.
  </action>
  <verify>
    python -c "from backend.intelligence.model_gateway import OllamaAdapter, LlamaCppAdapter, OpenAICompatibleAdapter, AnthropicAdapter; print('Adapters successfully imported')"
  </verify>
  <done>
    All 4 provider adapters and base interfaces exist, compile without syntax errors, and conform to the `BaseModelAdapter` contract.
  </done>
</task>

<task type="auto">
  <name>Implement ModelGateway Manager, Adapter Registry, and Deterministic Orchestrator</name>
  <files>
    backend/intelligence/model_gateway.py
  </files>
  <action>
    Implement the central `ModelGateway` manager and registry in `backend/intelligence/model_gateway.py` to orchestrate dynamic provider switching and schema-validated structured execution.

    Steps:
    1. Define `ModelGatewayConfig(BaseModel)`:
       - `active_provider: ProviderType = ProviderType.OLLAMA`
       - `active_model: str = "qwen2.5:3b-instruct"`
       - `provider_endpoints: Dict[str, str]` initialized from environment variables (`OLLAMA_URL`, `LLAMACPP_URL`, `OPENAI_API_BASE`, `ANTHROPIC_API_BASE`).
       - `api_keys: Dict[str, str]` initialized from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).
       - `default_timeout_sec: float = 60.0`
       - `enforce_zero_temperature: bool = True`
    2. Implement `ModelGateway`:
       - `__init__(self, config: Optional[ModelGatewayConfig] = None)`:
         * Initializes adapter instances: `OllamaAdapter`, `LlamaCppAdapter`, `OpenAICompatibleAdapter`, `AnthropicAdapter`.
         * Maintains `_adapters: Dict[ProviderType, BaseModelAdapter]`.
         * Thread-safe lock for runtime provider switching.
       - `register_adapter(self, provider_type: ProviderType, adapter: BaseModelAdapter) -> None`:
         * Allows registration of custom adapters.
       - `get_active_adapter(self) -> BaseModelAdapter`:
         * Returns the adapter for current `self.config.active_provider`.
       - `set_active_provider(self, provider_type: ProviderType, model: Optional[str] = None, endpoint_url: Optional[str] = None, api_key: Optional[str] = None, verify_health: bool = True) -> ProviderHealthStatus`:
         * If `verify_health=True`: runs health check on target adapter. If health check fails, raises `ValueError` or returns error status loudly without changing active provider (Zero Silent Fallback).
         * If healthy (or `verify_health=False` for air-gapped manual override): updates active provider, model, and optional endpoint/key.
       - `generate_structured(self, request: ModelRequest) -> ModelResponse`:
         * Enforces `temperature=0.0` unless explicitly overridden.
         * Dynamically translates `response_schema`: if a Pydantic model class is provided, calls `.model_json_schema()`.
         * Resolves model name: uses `request.model` or falls back to `self.config.active_model`.
         * Dispatches to `active_adapter.generate_completion(request)`.
         * Validates response: if adapter succeeds but JSON parsing failed or schema mismatch occurs, marks `success=False` with explicit `SCHEMA_VALIDATION_FAILED` error.
         * Returns typed `ModelResponse`.
       - `ping_provider(self, provider_type: ProviderType) -> ProviderHealthStatus`:
         * Queries adapter health and latency on-demand without changing active state.
       - `list_available_providers(self) -> Dict[str, ProviderHealthStatus]`:
         * Iterates through all registered adapters and returns aggregated health status.
    3. Instantiate singleton `model_gateway = ModelGateway()` for global backend access.

    AVOID: Mutable shared state without clean reset methods; provide `model_gateway.reset()` for test isolation.
    USE: Deterministic schema serialization and clean logging with elapsed millisecond latencies.
  </action>
  <verify>
    python -c "from backend.intelligence.model_gateway import model_gateway, ModelGateway, ProviderType; print('ModelGateway initialized:', model_gateway.config.active_provider)"
  </verify>
  <done>
    `ModelGateway` registers all 4 adapters, provides `set_active_provider`, `generate_structured`, `ping_provider`, and exports the singleton `model_gateway`.
  </done>
</task>

<task type="auto">
  <name>Build Comprehensive Black-Box & Adversarial Unit Test Suite for Model Gateway and Adapters</name>
  <files>
    tests/test_model_gateway.py
  </files>
  <action>
    Create a robust unit test suite in `tests/test_model_gateway.py` verifying all adapters, gateway configuration, dynamic schema enforcement, and adversarial error scenarios.

    Steps:
    1. Adapter Unit Tests:
       - Test `OllamaAdapter`: Mock HTTP 200 response for `/api/tags` and `/api/generate`. Verify request payload contains `format="json"`, `temperature=0.0`, and correct prompt. Verify successful JSON parsing.
       - Test `LlamaCppAdapter`: Mock `/health` and `/completion`. Verify grammar/schema parameter injection and response extraction.
       - Test `OpenAICompatibleAdapter`: Mock `/v1/chat/completions` with auth header and `response_format`. Verify API key transmission.
       - Test `AnthropicAdapter`: Mock `/v1/messages` with `x-api-key`.
    2. Strict Zero Silent Fallback & Adversarial Failure Tests:
       - Test connection refusal / timeout: Mock network error on active adapter; assert `ModelResponse.success is False`, `error_code` is populated, and gateway DOES NOT silently fallback to another provider.
       - Test HTTP 401 Unauthorized (invalid API key) and HTTP 500: Assert structured error returned loudly.
       - Test malformed JSON output from model (e.g. truncated JSON, markdown code fence wrapping without valid syntax): Assert `SCHEMA_VALIDATION_FAILED` returned loudly.
       - Test schema mismatch (e.g. JSON missing required fields): Assert loud validation failure detailing missing fields.
    3. Gateway Management Tests:
       - Test default provider initialization (Ollama).
       - Test `set_active_provider`: Switching to a healthy provider succeeds; attempting to switch to an offline provider fails loudly and keeps current provider active.
       - Test dynamic schema injection: Pass both Pydantic model and raw dict schema; verify correct JSON schema generation.
       - Test `temperature=0.0` enforcement for deterministic analytical planning.

    AVOID: Testing mocks of the gateway itself; mock the network transport layer (`urllib.request.urlopen`) to verify actual request payloads and HTTP headers.
    USE: `pytest` with clean fixture setup/teardown ensuring `model_gateway` state is reset between tests.
  </action>
  <verify>
    pytest tests/test_model_gateway.py -v
  </verify>
  <done>
    `tests/test_model_gateway.py` passes 100% of unit tests with 0 failures and 0 warnings.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] `backend/intelligence/model_gateway.py` implements `BaseModelAdapter`, `OllamaAdapter`, `LlamaCppAdapter`, `OpenAICompatibleAdapter`, `AnthropicAdapter`, and `ModelGateway`
- [ ] Strict Zero Silent Fallback Rule is verified: offline or failing adapters return structured error responses and never silently switch or hallucinate
- [ ] Deterministic temperature=0.0 and dynamic schema injection are enforced across all structured completion calls
- [ ] `pytest tests/test_model_gateway.py` passes with 100% success

## Success Criteria
- [ ] All tasks verified passing with exit code 0
- [ ] Must-haves confirmed
- [ ] Zero regressions in existing codebase
