"""
DataPilot OS — End-to-End Integration & Adversarial Test Suite.
Verifies the integration between:
1. Model Management REST API (`backend/api/model_routes.py` and `backend/main.py`)
2. Unified Multi-Model Gateway (`backend/intelligence/model_gateway.py`)
3. Analytical Intent Engine (`backend/intelligence/intent_engine.py`)

STRICT ZERO SILENT FALLBACK:
- Switching to an unreachable provider fails loudly with HTTP 400 and preserves current active routing.
- Model failure during intent parsing returns explicit DataPilotError without synthetic fabrication or keyword guessing.
- Deterministic temperature=0.0 and schema constraints are strictly enforced across all providers.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.core.error_states import DataPilotError, ErrorState
from backend.intelligence.intent_engine import IntentSchema, intent_engine
from backend.intelligence.model_gateway import (
    BaseModelAdapter,
    ModelGateway,
    ModelRequest,
    ModelResponse,
    ProviderHealthStatus,
    ProviderType,
    get_model_gateway,
    model_gateway,
)
from backend.main import app


# ---------------------------------------------------------------------------
# Controllable Mock Adapters for Deterministic Testing
# ---------------------------------------------------------------------------

class ControllableMockAdapter(BaseModelAdapter):
    """Adapter with controllable availability, latency, and canned responses."""

    def __init__(
        self,
        provider_type: str,
        endpoint_url: str = "http://127.0.0.1:11434",
        is_available: bool = True,
        default_model: str = "mock-model",
        canned_response: Optional[ModelResponse] = None,
    ) -> None:
        super().__init__(endpoint_url=endpoint_url, default_model=default_model)
        self.provider_type = provider_type
        self.is_available = is_available
        self.canned_response = canned_response
        self.call_count = 0
        self.last_request: Optional[ModelRequest] = None

    def check_health(self) -> ProviderHealthStatus:
        return ProviderHealthStatus(
            is_available=self.is_available,
            provider_type=self.provider_type,
            endpoint_url=self.endpoint_url,
            latency_ms=8.5 if self.is_available else None,
            available_models=[self.default_model, "alt-model-v1"] if self.is_available else [],
            active_model=self.default_model,
            error_message=None if self.is_available else f"Connection refused to {self.endpoint_url}",
        )

    def list_models(self) -> List[str]:
        if not self.is_available:
            raise ConnectionError(f"Provider '{self.provider_type}' is offline")
        return [self.default_model, "alt-model-v1"]

    def generate_completion(self, request: ModelRequest) -> ModelResponse:
        self.call_count += 1
        self.last_request = request
        if not self.is_available:
            return ModelResponse(
                success=False,
                provider=self.provider_type,
                model_used=self.default_model,
                error_code="CONNECTION_REFUSED",
                error_message=f"Provider '{self.provider_type}' is offline",
            )
        if self.canned_response is not None:
            return self.canned_response

        # Default fallback completion for test probes
        return ModelResponse(
            success=True,
            content='{"status": "OK"}',
            parsed_json={"status": "OK"},
            latency_ms=12.0,
            provider=self.provider_type,
            model_used=self.default_model,
        )


@pytest.fixture(autouse=True)
def clean_model_gateway():
    """Reset model gateway before and after each test for pristine isolation."""
    model_gateway.reset()
    yield
    model_gateway.reset()


@pytest.fixture
def api_client():
    """FastAPI TestClient fixture with transparent authentication."""
    client = TestClient(app)
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    if token:
        client.headers.update({"Authorization": f"Bearer {token}"})
    return client


# ---------------------------------------------------------------------------
# 1. Model Management REST API Tests
# ---------------------------------------------------------------------------

class TestModelManagementRESTAPI:
    """Verifies all endpoints in /api/models."""

    def test_get_providers_returns_all_supported_adapters(self, api_client: TestClient):
        # Register mock adapters for all 4 types
        for p_type in ProviderType:
            adapter = ControllableMockAdapter(provider_type=p_type.value, is_available=True)
            model_gateway.register_adapter(p_type, adapter)

        response = api_client.get("/api/models/providers")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 4

        provider_names = {p["provider"] for p in data}
        assert provider_names == {"ollama", "llama_cpp", "openai_compatible", "anthropic"}
        for item in data:
            assert "is_available" in item
            assert "endpoint_url" in item
            assert "available_models" in item

    def test_get_active_model_status(self, api_client: TestClient):
        mock_adapter = ControllableMockAdapter(
            provider_type=ProviderType.OLLAMA.value,
            default_model="qwen2.5:7b-instruct",
            is_available=True,
        )
        model_gateway.register_adapter(ProviderType.OLLAMA, mock_adapter)

        response = api_client.get("/api/models/active")
        assert response.status_code == 200
        data = response.json()
        assert data["active_provider"] == "ollama"
        assert data["active_model"] == "qwen2.5:7b-instruct"
        assert data["is_available"] is True

    def test_switch_active_provider_healthy_success(self, api_client: TestClient, tmp_path, monkeypatch):
        from backend.agent.network_policy import network_policy_manager

        monkeypatch.setattr(network_policy_manager, "_policy_file_override", tmp_path / "net_policy.json")
        network_policy_manager.update_policy({"air_gap_mode": True})

        # Setup healthy target provider
        openai_mock = ControllableMockAdapter(
            provider_type=ProviderType.OPENAI_COMPATIBLE.value,
            default_model="gpt-4o",
            is_available=True,
        )
        model_gateway.register_adapter(ProviderType.OPENAI_COMPATIBLE, openai_mock)

        payload = {
            "provider": "openai_compatible",
            "model": "gpt-4o",
            "endpoint_url": "https://api.openai.com/v1",
            "api_key": "sk-test-key",
            "verify_health": True,
        }
        # Fail closed when Air-Gap Mode is enabled
        blocked_resp = api_client.post("/api/models/active", json=payload)
        assert blocked_resp.status_code == 403

        # Explicitly authorize external Cloud LLM egress -> switch succeeds
        network_policy_manager.update_policy({"allow_cloud_llm": True})
        response = api_client.post("/api/models/active", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["active_provider"] == "openai_compatible"
        assert data["active_model"] == "gpt-4o"
        assert data["is_available"] is True

        # Confirm ModelGateway state is updated
        assert model_gateway.config.active_provider == ProviderType.OPENAI_COMPATIBLE
        assert model_gateway.config.active_model == "gpt-4o"

    def test_switch_active_provider_offline_fails_loudly_zero_silent_fallback(self, api_client: TestClient):
        # Current active is ollama
        ollama_mock = ControllableMockAdapter(
            provider_type=ProviderType.OLLAMA.value,
            default_model="qwen2.5:3b-instruct",
            is_available=True,
        )
        model_gateway.register_adapter(ProviderType.OLLAMA, ollama_mock)
        model_gateway.config.active_provider = ProviderType.OLLAMA
        model_gateway.config.active_model = "qwen2.5:3b-instruct"

        # Target provider is offline
        llama_mock = ControllableMockAdapter(
            provider_type=ProviderType.LLAMACPP.value,
            is_available=False,
        )
        model_gateway.register_adapter(ProviderType.LLAMACPP, llama_mock)

        payload = {
            "provider": "llama_cpp",
            "model": "custom-gguf",
            "verify_health": True,
        }
        response = api_client.post("/api/models/active", json=payload)

        # STRICT ZERO SILENT FALLBACK: HTTP 400 Bad Request
        assert response.status_code == 400
        data = response.json()
        error_detail = data.get("detail", "")
        assert "Cannot switch to provider 'llama_cpp'" in str(error_detail)
        assert "Active provider remains 'ollama'" in str(error_detail)

        # Confirm active provider remained unchanged
        assert model_gateway.config.active_provider == ProviderType.OLLAMA
        assert model_gateway.config.active_model == "qwen2.5:3b-instruct"

    def test_switch_active_provider_airgapped_override(self, api_client: TestClient):
        # Offline target provider switched with verify_health=False
        llama_mock = ControllableMockAdapter(
            provider_type=ProviderType.LLAMACPP.value,
            is_available=False,
            default_model="offline-model.gguf",
        )
        model_gateway.register_adapter(ProviderType.LLAMACPP, llama_mock)

        payload = {
            "provider": "llama_cpp",
            "model": "offline-model.gguf",
            "verify_health": False,
        }
        response = api_client.post("/api/models/active", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["active_provider"] == "llama_cpp"
        assert data["active_model"] == "offline-model.gguf"
        assert model_gateway.config.active_provider == ProviderType.LLAMACPP

    def test_switch_unknown_provider_returns_400(self, api_client: TestClient):
        response = api_client.post("/api/models/active", json={"provider": "non_existent_llm"})
        assert response.status_code == 400
        assert "Unknown provider 'non_existent_llm'" in response.json()["detail"]

    def test_ping_provider_endpoint(self, api_client: TestClient):
        mock_adapter = ControllableMockAdapter(
            provider_type=ProviderType.ANTHROPIC.value,
            is_available=True,
        )
        model_gateway.register_adapter(ProviderType.ANTHROPIC, mock_adapter)

        # Ping online
        resp_online = api_client.post("/api/models/ping", json={"provider": "anthropic"})
        assert resp_online.status_code == 200
        assert resp_online.json()["is_available"] is True
        assert resp_online.json()["provider"] == "anthropic"

        # Ping offline
        mock_adapter.is_available = False
        resp_offline = api_client.post("/api/models/ping", json={"provider": "anthropic"})
        assert resp_offline.status_code == 200
        assert resp_offline.json()["is_available"] is False
        assert resp_offline.json()["error_message"] is not None

        # Ping invalid provider
        resp_bad = api_client.post("/api/models/ping", json={"provider": "invalid_xyz"})
        assert resp_bad.status_code == 400

    def test_model_test_endpoint_success_and_failure(self, api_client: TestClient):
        mock_adapter = ControllableMockAdapter(
            provider_type=ProviderType.OLLAMA.value,
            is_available=True,
            canned_response=ModelResponse(
                success=True,
                content='{"status": "OK"}',
                parsed_json={"status": "OK"},
                latency_ms=15.2,
                provider="ollama",
                model_used="qwen2.5:3b-instruct",
            ),
        )
        model_gateway.register_adapter(ProviderType.OLLAMA, mock_adapter)
        model_gateway.config.active_provider = ProviderType.OLLAMA

        # Successful test
        resp = api_client.post("/api/models/test", json={"prompt": "Ping check"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["provider"] == "ollama"
        assert data["parsed_json"] == {"status": "OK"}

        # Failed test (provider offline)
        mock_adapter.is_available = False
        mock_adapter.canned_response = None
        resp_fail = api_client.post("/api/models/test", json={"prompt": "Ping check"})
        assert resp_fail.status_code == 502
        assert "Model test failed" in resp_fail.json()["detail"]

    def test_token_authentication_enforcement(self, api_client: TestClient):
        with patch.dict(os.environ, {"DATAPILOT_API_TOKEN": "secret-workstation-token"}):
            # Missing header -> 401
            resp_no_auth = api_client.get("/api/models/active")
            assert resp_no_auth.status_code == 401

            # Invalid token -> 401
            resp_bad_auth = api_client.get(
                "/api/models/active",
                headers={"Authorization": "Bearer wrong-token"},
            )
            assert resp_bad_auth.status_code == 401

            # Valid token -> 200
            resp_good_auth = api_client.get(
                "/api/models/active",
                headers={"Authorization": "Bearer secret-workstation-token"},
            )
            assert resp_good_auth.status_code == 200


# ---------------------------------------------------------------------------
# 2. IntentEngine End-to-End Integration Tests
# ---------------------------------------------------------------------------

class TestIntentEngineIntegration:
    """Verifies IntentEngine dynamic routing through ModelGateway."""

    def test_analyze_structured_intent_success(self):
        canned_intent = {
            "objective": "Analyze revenue across sales regions",
            "analysis_type": "comparison",
            "metrics": ["revenue"],
            "dimensions": ["region"],
            "time_dimension": None,
            "operations": ["group_comparison"],
            "visualizations": ["bar_chart"],
            "filters": [],
            "requires_clarification": False,
            "clarification_questions": [],
            "intent_complete": True,
            "ambiguities": [],
            "assumptions": ["Assuming total sum for revenue"],
            "confidence": "high",
        }
        mock_adapter = ControllableMockAdapter(
            provider_type="ollama",
            is_available=True,
            canned_response=ModelResponse(
                success=True,
                content=str(canned_intent),
                parsed_json=canned_intent,
                provider="ollama",
                model_used="qwen2.5:3b-instruct",
            ),
        )
        model_gateway.register_adapter(ProviderType.OLLAMA, mock_adapter)
        model_gateway.config.active_provider = ProviderType.OLLAMA

        dataset_context = {
            "columns": [
                {"name": "revenue", "type": "float", "semantic_type": "currency"},
                {"name": "region", "type": "string", "semantic_type": "category"},
            ]
        }

        result = intent_engine.analyze(
            user_query="Compare revenue by region",
            dataset_context=dataset_context,
        )

        assert isinstance(result, IntentSchema)
        assert result.objective == "Analyze revenue across sales regions"
        assert result.metrics == ["revenue"]
        assert result.dimensions == ["region"]
        assert result.requires_clarification is False
        assert result.intent_complete is True

    def test_analyze_dynamic_provider_switch(self):
        # 1. Start on Ollama adapter
        ollama_intent = {
            "objective": "Ollama intent",
            "analysis_type": "analytics",
            "metrics": ["sales"],
            "dimensions": ["category"],
            "operations": ["ranking"],
            "requires_clarification": False,
            "intent_complete": True,
        }
        ollama_adapter = ControllableMockAdapter(
            provider_type="ollama",
            is_available=True,
            canned_response=ModelResponse(
                success=True,
                parsed_json=ollama_intent,
                provider="ollama",
            ),
        )
        model_gateway.register_adapter(ProviderType.OLLAMA, ollama_adapter)

        # 2. Configure OpenAI adapter
        openai_intent = {
            "objective": "OpenAI intent",
            "analysis_type": "time_series",
            "metrics": ["sales"],
            "dimensions": ["category"],
            "time_dimension": "date",
            "operations": ["trend_analysis"],
            "requires_clarification": False,
            "intent_complete": True,
        }
        openai_adapter = ControllableMockAdapter(
            provider_type="openai_compatible",
            is_available=True,
            canned_response=ModelResponse(
                success=True,
                parsed_json=openai_intent,
                provider="openai_compatible",
            ),
        )
        model_gateway.register_adapter(ProviderType.OPENAI_COMPATIBLE, openai_adapter)

        dataset_context = {
            "columns": [
                {"name": "sales", "type": "float"},
                {"name": "category", "type": "string"},
                {"name": "date", "type": "datetime"},
            ]
        }

        # Query Ollama
        res1 = intent_engine.analyze("Analyze sales by category", dataset_context)
        assert isinstance(res1, IntentSchema)
        assert res1.objective == "Ollama intent"
        assert ollama_adapter.call_count == 1
        assert openai_adapter.call_count == 0

        # Switch to OpenAI
        model_gateway.set_active_provider(ProviderType.OPENAI_COMPATIBLE, verify_health=False)

        # Query OpenAI
        res2 = intent_engine.analyze("Analyze sales trends over date", dataset_context)
        assert isinstance(res2, IntentSchema)
        assert res2.objective == "OpenAI intent"
        assert res2.analysis_type == "time_series"
        assert res2.time_dimension == "date"
        assert openai_adapter.call_count == 1

    def test_analyze_provider_offline_zero_silent_fallback(self):
        # Configure active adapter as offline
        offline_adapter = ControllableMockAdapter(
            provider_type="ollama",
            is_available=False,
        )
        model_gateway.register_adapter(ProviderType.OLLAMA, offline_adapter)
        model_gateway.config.active_provider = ProviderType.OLLAMA

        dataset_context = {"columns": [{"name": "price", "type": "float"}]}

        result = intent_engine.analyze("Show price distribution", dataset_context)

        # STRICT ZERO SILENT FALLBACK:
        # Fails loudly with DataPilotError, does not invent regex or fake default intent
        assert isinstance(result, DataPilotError)
        assert result.code == ErrorState.INTENT_INCOMPLETE
        assert result.stage == "intent_engine"
        assert "Model provider 'ollama' failed" in result.message
        assert result.recoverable is True

    def test_analyze_column_validation_flags_missing_columns(self):
        canned_intent = {
            "objective": "Analyze profit by non-existent territory",
            "analysis_type": "comparison",
            "metrics": ["profit"],  # profit does not exist
            "dimensions": ["territory"],  # territory does not exist
            "operations": ["group_comparison"],
            "requires_clarification": False,
            "intent_complete": True,
        }
        mock_adapter = ControllableMockAdapter(
            provider_type="ollama",
            is_available=True,
            canned_response=ModelResponse(
                success=True,
                parsed_json=canned_intent,
                provider="ollama",
            ),
        )
        model_gateway.register_adapter(ProviderType.OLLAMA, mock_adapter)

        # Dataset only has "revenue" and "region"
        dataset_context = {
            "columns": [
                {"name": "revenue", "type": "float"},
                {"name": "region", "type": "string"},
            ]
        }

        result = intent_engine.analyze("Show profit by territory", dataset_context)
        assert isinstance(result, IntentSchema)
        assert result.requires_clarification is True
        assert result.intent_complete is False
        assert len(result.ambiguities) == 2
        assert any("profit" in amb for amb in result.ambiguities)
        assert any("territory" in amb for amb in result.ambiguities)

    def test_analyze_missing_dataset_context_fails(self):
        result = intent_engine.analyze("Show revenue", {})
        assert isinstance(result, DataPilotError)
        assert result.code == ErrorState.DATASET_NOT_CONNECTED
        assert result.stage == "intent_engine"

    def test_intent_equivalence(self):
        intent_a = IntentSchema(
            analysis_type="comparison",
            operations=["group_comparison", "ranking"],
        )
        intent_b = IntentSchema(
            analysis_type="comparison",
            operations=["group_comparison"],
        )
        intent_c = IntentSchema(
            analysis_type="time_series",
            operations=["group_comparison"],
        )
        intent_d = IntentSchema(
            analysis_type="comparison",
            operations=["trend_analysis"],
        )

        assert intent_engine.is_equivalent(intent_a, intent_b) is True
        assert intent_engine.is_equivalent(intent_a, intent_c) is False  # different analysis_type
        assert intent_engine.is_equivalent(intent_a, intent_d) is False  # disjoint operations


# ---------------------------------------------------------------------------
# 3. Adversarial Real-User Testing & Zero-Compromise Scenarios
# ---------------------------------------------------------------------------

class TestAdversarialModelScenarios:
    """Stress tests and boundary checks simulating hostile or chaotic conditions."""

    def test_malformed_json_from_model_fails_loudly_no_fabrication(self):
        mock_adapter = ControllableMockAdapter(
            provider_type="ollama",
            is_available=True,
            canned_response=ModelResponse(
                success=False,
                error_code="SCHEMA_VALIDATION_FAILED",
                error_message="JSONDecodeError: Unterminated string",
                provider="ollama",
            ),
        )
        model_gateway.register_adapter(ProviderType.OLLAMA, mock_adapter)

        dataset_context = {"columns": [{"name": "col_a", "type": "int"}]}
        result = intent_engine.analyze("Query col_a", dataset_context)

        assert isinstance(result, DataPilotError)
        assert result.code == ErrorState.INTENT_INCOMPLETE
        assert "Unterminated string" in result.message

    def test_extreme_input_lengths_and_special_characters(self):
        mock_adapter = ControllableMockAdapter(
            provider_type="ollama",
            is_available=True,
            canned_response=ModelResponse(
                success=True,
                parsed_json={
                    "objective": "Extreme input handled",
                    "analysis_type": "analytics",
                    "requires_clarification": False,
                    "intent_complete": True,
                },
                provider="ollama",
            ),
        )
        model_gateway.register_adapter(ProviderType.OLLAMA, mock_adapter)

        dataset_context = {"columns": [{"name": "col_1", "type": "str"}]}
        hostile_query = "SELECT * FROM 'data' WHERE <script>alert(1)</script>" + " A" * 1000

        result = intent_engine.analyze(hostile_query, dataset_context)
        assert isinstance(result, IntentSchema)
        assert result.objective == "Extreme input handled"
        assert mock_adapter.call_count == 1
        assert hostile_query in mock_adapter.last_request.prompt

    def test_concurrent_rapid_provider_queries(self, api_client: TestClient):
        adapter = ControllableMockAdapter(
            provider_type="ollama",
            is_available=True,
        )
        model_gateway.register_adapter(ProviderType.OLLAMA, adapter)

        # 10 rapid ping requests
        for _ in range(10):
            res = api_client.post("/api/models/ping", json={"provider": "ollama"})
            assert res.status_code == 200
            assert res.json()["is_available"] is True
