"""
DataPilot OS — Comprehensive Black-Box & Adversarial Test Suite for Model Gateway and Adapters.

Verifies:
1. Adapter unit implementations (Ollama, llama.cpp, OpenAI-compatible, Anthropic).
2. Strict Zero Silent Fallback rule (unreachable models, timeouts, 401s, 500s fail loudly; zero provider swapping).
3. Dynamic schema injection and deterministic temperature=0.0 enforcement.
4. Schema validation failures (malformed JSON, field omissions, type violations).
5. Gateway lifecycle management (switching, health checks, provider listing, state reset).
"""
import io
import json
import socket
import urllib.error
import urllib.request
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, Field

from backend.intelligence.model_gateway import (
    AnthropicAdapter,
    BaseModelAdapter,
    LlamaCppAdapter,
    ModelGateway,
    ModelGatewayConfig,
    ModelRequest,
    ModelResponse,
    OllamaAdapter,
    OpenAICompatibleAdapter,
    ProviderHealthStatus,
    ProviderType,
    get_model_gateway,
    model_gateway,
)


# ---------------------------------------------------------------------------
# Test Helpers & Fixtures
# ---------------------------------------------------------------------------

class MockHTTPResponse:
    """Mock context manager for urllib.request.urlopen."""

    def __init__(self, body_data: Any, status: int = 200, headers: Optional[Dict[str, str]] = None) -> None:
        if isinstance(body_data, (dict, list)):
            self._raw = json.dumps(body_data).encode("utf-8")
        elif isinstance(body_data, str):
            self._raw = body_data.encode("utf-8")
        elif isinstance(body_data, bytes):
            self._raw = body_data
        else:
            self._raw = b""

        self._stream = io.BytesIO(self._raw)
        self.status = status
        self.code = status
        self.headers = headers or {}

    def read(self, *args: Any, **kwargs: Any) -> bytes:
        return self._stream.read(*args, **kwargs)

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> "MockHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass


class SampleIntentSchema(BaseModel):
    action: str = Field(..., description="Action name")
    target_columns: list[str] = Field(default_factory=list, description="Target column names")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")


@pytest.fixture(autouse=True)
def reset_gateway_state():
    """Ensure clean isolated ModelGateway instance for each test."""
    model_gateway.reset()
    yield
    model_gateway.reset()


# ---------------------------------------------------------------------------
# 1. Adapter Unit Tests
# ---------------------------------------------------------------------------

class TestOllamaAdapter:
    """Tests for OllamaAdapter request formatting, response parsing, and health checks."""

    def test_ollama_health_check_success(self):
        adapter = OllamaAdapter(endpoint_url="http://localhost:11434")
        mock_tags = {
            "models": [
                {"name": "qwen2.5:3b-instruct", "size": 1800000000},
                {"name": "llama3.2:3b", "size": 2000000000},
            ]
        }

        with patch("urllib.request.urlopen", return_value=MockHTTPResponse(mock_tags, status=200)):
            health = adapter.check_health()
            assert health.is_available is True
            assert health.provider_type == ProviderType.OLLAMA.value
            assert "qwen2.5:3b-instruct" in health.available_models
            assert "llama3.2:3b" in health.available_models
            assert health.latency_ms is not None

    def test_ollama_generate_completion_structured(self):
        adapter = OllamaAdapter(endpoint_url="http://localhost:11434")
        expected_output = {"action": "filter", "target_columns": ["sales"], "confidence": 0.98}
        mock_response = {
            "response": json.dumps(expected_output),
            "prompt_eval_count": 25,
            "eval_count": 40,
        }

        captured_requests = []

        def capture_urlopen(req, *args, **kwargs):
            captured_requests.append(req)
            return MockHTTPResponse(mock_response, status=200)

        with patch("urllib.request.urlopen", side_effect=capture_urlopen):
            request = ModelRequest(
                prompt="Filter sales where region == 'North'",
                system_prompt="You are an intent parser",
                response_schema=SampleIntentSchema,
                temperature=0.0,
                max_tokens=1024,
            )
            response = adapter.generate_completion(request)

            assert response.success is True
            assert response.parsed_json == expected_output
            assert response.provider == ProviderType.OLLAMA.value
            assert response.token_usage["prompt_tokens"] == 25
            assert response.token_usage["completion_tokens"] == 40

            # Verify outgoing HTTP payload
            assert len(captured_requests) == 1
            sent_req = captured_requests[0]
            assert sent_req.full_url == "http://localhost:11434/api/generate"
            sent_payload = json.loads(sent_req.data.decode("utf-8"))
            assert sent_payload["model"] == "qwen2.5:3b-instruct"
            assert sent_payload["options"]["temperature"] == 0.0
            assert "format" in sent_payload
            assert "properties" in sent_payload["format"]


class TestLlamaCppAdapter:
    """Tests for LlamaCppAdapter grammar/schema injection and completion."""

    def test_llamacpp_health_check_success(self):
        adapter = LlamaCppAdapter(endpoint_url="http://localhost:8080")
        with patch("urllib.request.urlopen", return_value=MockHTTPResponse({"status": "ok"}, status=200)):
            health = adapter.check_health()
            assert health.is_available is True
            assert health.provider_type == ProviderType.LLAMACPP.value
            assert health.active_model == "local-gguf"

    def test_llamacpp_completion_with_schema_constraint(self):
        adapter = LlamaCppAdapter(endpoint_url="http://localhost:8080")
        output = {"action": "aggregate", "target_columns": ["revenue"], "confidence": 0.91}
        mock_res = {
            "content": json.dumps(output),
            "tokens_evaluated": 18,
            "tokens_predicted": 22,
        }

        captured_requests = []

        def capture_urlopen(req, *args, **kwargs):
            captured_requests.append(req)
            return MockHTTPResponse(mock_res, status=200)

        with patch("urllib.request.urlopen", side_effect=capture_urlopen):
            request = ModelRequest(
                prompt="Sum revenue by department",
                response_schema=SampleIntentSchema,
                temperature=0.0,
            )
            response = adapter.generate_completion(request)

            assert response.success is True
            assert response.parsed_json == output
            assert response.provider == ProviderType.LLAMACPP.value
            assert response.token_usage["total_tokens"] == 40

            sent_payload = json.loads(captured_requests[0].data.decode("utf-8"))
            assert "json_schema" in sent_payload
            assert sent_payload["json_schema"]["schema"]["properties"]["action"]["type"] == "string"


class TestOpenAICompatibleAdapter:
    """Tests for OpenAICompatibleAdapter (vLLM, LM Studio, OpenAI BYOK)."""

    def test_openai_health_check_with_bearer_token(self):
        adapter = OpenAICompatibleAdapter(
            endpoint_url="https://api.openai.com/v1",
            api_key="sk-test-secret-key-123",
            default_model="gpt-4o-mini",
        )
        mock_models = {"data": [{"id": "gpt-4o-mini"}, {"id": "gpt-4o"}]}

        captured_requests = []

        def capture_urlopen(req, *args, **kwargs):
            captured_requests.append(req)
            return MockHTTPResponse(mock_models, status=200)

        with patch("urllib.request.urlopen", side_effect=capture_urlopen):
            health = adapter.check_health()
            assert health.is_available is True
            assert "gpt-4o-mini" in health.available_models
            assert captured_requests[0].get_header("Authorization") == "Bearer sk-test-secret-key-123"

    def test_openai_structured_completion(self):
        adapter = OpenAICompatibleAdapter(
            endpoint_url="https://api.openai.com/v1",
            api_key="sk-test-key",
            default_model="gpt-4o-mini",
        )
        output = {"action": "clean", "target_columns": ["age"], "confidence": 0.89}
        mock_res = {
            "choices": [{"message": {"content": json.dumps(output)}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
        }

        captured_requests = []

        def capture_urlopen(req, *args, **kwargs):
            captured_requests.append(req)
            return MockHTTPResponse(mock_res, status=200)

        with patch("urllib.request.urlopen", side_effect=capture_urlopen):
            request = ModelRequest(
                prompt="Drop nulls from age column",
                response_schema=SampleIntentSchema,
                temperature=0.0,
            )
            response = adapter.generate_completion(request)

            assert response.success is True
            assert response.parsed_json == output
            assert response.token_usage["total_tokens"] == 50

            sent_payload = json.loads(captured_requests[0].data.decode("utf-8"))
            assert sent_payload["response_format"]["type"] == "json_schema"


class TestAnthropicAdapter:
    """Tests for AnthropicAdapter BYOK messages and tool-assisted structured output."""

    def test_anthropic_health_check_headers(self):
        adapter = AnthropicAdapter(
            endpoint_url="https://api.anthropic.com/v1",
            api_key="ant-api-key-test",
            default_model="claude-3-5-sonnet-20241022",
        )
        mock_models = {"data": [{"id": "claude-3-5-sonnet-20241022"}]}

        captured_requests = []

        def capture_urlopen(req, *args, **kwargs):
            captured_requests.append(req)
            return MockHTTPResponse(mock_models, status=200)

        with patch("urllib.request.urlopen", side_effect=capture_urlopen):
            health = adapter.check_health()
            assert health.is_available is True
            assert captured_requests[0].get_header("X-api-key") == "ant-api-key-test"
            assert captured_requests[0].get_header("Anthropic-version") == "2023-06-01"

    def test_anthropic_completion_tool_use_extraction(self):
        adapter = AnthropicAdapter(
            endpoint_url="https://api.anthropic.com/v1",
            api_key="ant-test-key",
            default_model="claude-3-5-sonnet-20241022",
        )
        output = {"action": "join", "target_columns": ["user_id"], "confidence": 0.95}
        mock_res = {
            "content": [
                {
                    "type": "tool_use",
                    "name": "structured_output",
                    "input": output,
                }
            ],
            "usage": {"input_tokens": 45, "output_tokens": 30},
        }

        with patch("urllib.request.urlopen", return_value=MockHTTPResponse(mock_res, status=200)):
            request = ModelRequest(
                prompt="Join datasets on user_id",
                response_schema=SampleIntentSchema,
            )
            response = adapter.generate_completion(request)

            assert response.success is True
            assert response.parsed_json == output
            assert response.provider == ProviderType.ANTHROPIC.value
            assert response.token_usage["prompt_tokens"] == 45
            assert response.token_usage["completion_tokens"] == 30


# ---------------------------------------------------------------------------
# 2. Strict Zero Silent Fallback & Adversarial Failure Tests
# ---------------------------------------------------------------------------

class TestStrictZeroSilentFallback:
    """
    Enforces the non-negotiable Zero Silent Fallback rule:
    Network timeouts, connection failures, HTTP 4xx/5xx errors, and invalid syntax
    must fail loudly with structured contracts. Swapping providers or returning
    synthetic/dummy data is strictly prohibited.
    """

    def test_connection_refused_fails_loudly_without_fallback(self):
        gateway = ModelGateway()
        gateway.config.active_provider = ProviderType.OLLAMA

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError(ConnectionRefusedError("Connection refused"))):
            request = ModelRequest(prompt="Analyze churn rates")
            response = gateway.generate_structured(request)

            assert response.success is False
            assert response.error_code == "CONNECTION_REFUSED"
            assert "connection refused" in response.error_message.lower() or "network error" in response.error_message.lower()
            # Gateway must NOT swap to another provider
            assert gateway.config.active_provider == ProviderType.OLLAMA
            assert response.parsed_json is None

    def test_timeout_fails_loudly_without_silent_retry_loop(self):
        gateway = ModelGateway()
        gateway.config.active_provider = ProviderType.OPENAI_COMPATIBLE

        with patch("urllib.request.urlopen", side_effect=socket.timeout("Socket timed out")):
            request = ModelRequest(prompt="Summarize anomalies", timeout_sec=15.0)
            response = gateway.generate_structured(request)

            assert response.success is False
            assert response.error_code == "TIMEOUT"
            assert "timed out" in response.error_message.lower()
            assert gateway.config.active_provider == ProviderType.OPENAI_COMPATIBLE

    def test_http_401_unauthorized_fails_loudly(self):
        gateway = ModelGateway()
        gateway.config.active_provider = ProviderType.ANTHROPIC

        http_err = urllib.error.HTTPError(
            url="https://api.anthropic.com/v1/messages",
            code=401,
            msg="Unauthorized",
            hdrs={},
            fp=io.BytesIO(b'{"type": "error", "error": {"message": "Invalid API key"}}'),
        )

        with patch("urllib.request.urlopen", side_effect=http_err):
            request = ModelRequest(prompt="Build correlation matrix")
            response = gateway.generate_structured(request)

            assert response.success is False
            assert response.error_code == "UNAUTHORIZED"
            assert "Invalid API key" in response.error_message

    def test_http_500_server_error_fails_loudly(self):
        gateway = ModelGateway()
        gateway.config.active_provider = ProviderType.LLAMACPP

        http_err = urllib.error.HTTPError(
            url="http://localhost:8080/completion",
            code=500,
            msg="Internal Server Error",
            hdrs={},
            fp=io.BytesIO(b"CUDA out of memory in tensor alloc"),
        )

        with patch("urllib.request.urlopen", side_effect=http_err):
            request = ModelRequest(prompt="Forecast next quarter")
            response = gateway.generate_structured(request)

            assert response.success is False
            assert response.error_code == "HTTP_500"
            assert "CUDA out of memory" in response.error_message

    def test_malformed_truncated_json_fails_loudly(self):
        gateway = ModelGateway()
        gateway.config.active_provider = ProviderType.OLLAMA

        mock_res = {
            "response": '{"action": "clean", "target_columns": ["sales", ',  # Truncated syntax
        }

        with patch("urllib.request.urlopen", return_value=MockHTTPResponse(mock_res, status=200)):
            request = ModelRequest(
                prompt="Clean missing values",
                response_schema=SampleIntentSchema,
            )
            response = gateway.generate_structured(request)

            assert response.success is False
            assert response.error_code == "SCHEMA_VALIDATION_FAILED"
            assert "syntax" in response.error_message.lower() or "schema validation" in response.error_message.lower()

    def test_schema_mismatch_missing_required_fields_fails_loudly(self):
        gateway = ModelGateway()
        gateway.config.active_provider = ProviderType.OLLAMA

        # Missing required field 'confidence'
        invalid_output = {"action": "outlier_removal", "target_columns": ["price"]}
        mock_res = {"response": json.dumps(invalid_output)}

        with patch("urllib.request.urlopen", return_value=MockHTTPResponse(mock_res, status=200)):
            request = ModelRequest(
                prompt="Remove price outliers",
                response_schema=SampleIntentSchema,
            )
            response = gateway.generate_structured(request)

            assert response.success is False
            assert response.error_code == "SCHEMA_VALIDATION_FAILED"
            assert "confidence" in response.error_message

    def test_markdown_code_fence_json_extraction(self):
        gateway = ModelGateway()
        gateway.config.active_provider = ProviderType.OLLAMA

        fenced_output = """Here is the structured analysis you requested:
```json
{
    "action": "impute",
    "target_columns": ["salary"],
    "confidence": 0.94
}
```
Hope this helps!"""
        mock_res = {"response": fenced_output}

        with patch("urllib.request.urlopen", return_value=MockHTTPResponse(mock_res, status=200)):
            request = ModelRequest(
                prompt="Impute missing salary with median",
                response_schema=SampleIntentSchema,
            )
            response = gateway.generate_structured(request)

            assert response.success is True
            assert response.parsed_json == {
                "action": "impute",
                "target_columns": ["salary"],
                "confidence": 0.94,
            }

    def test_empty_response_fails_loudly(self):
        gateway = ModelGateway()
        gateway.config.active_provider = ProviderType.OLLAMA

        mock_res = {"response": ""}

        with patch("urllib.request.urlopen", return_value=MockHTTPResponse(mock_res, status=200)):
            request = ModelRequest(
                prompt="Do something",
                response_schema=SampleIntentSchema,
            )
            response = gateway.generate_structured(request)

            assert response.success is False
            assert response.error_code == "SCHEMA_VALIDATION_FAILED"
            assert "empty response" in response.error_message.lower()

    def test_raw_dict_jsonschema_validation_failure(self):
        gateway = ModelGateway()
        gateway.config.active_provider = ProviderType.OPENAI_COMPATIBLE

        raw_schema = {
            "type": "object",
            "required": ["step", "threshold"],
            "properties": {
                "step": {"type": "string"},
                "threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
        }

        # Value violates maximum constraint (1.5 > 1.0)
        invalid_output = {"step": "clip_values", "threshold": 1.5}
        mock_res = {"choices": [{"message": {"content": json.dumps(invalid_output)}}]}

        with patch("urllib.request.urlopen", return_value=MockHTTPResponse(mock_res, status=200)):
            request = ModelRequest(
                prompt="Clip values with threshold 1.5",
                response_schema=raw_schema,
            )
            response = gateway.generate_structured(request)

            assert response.success is False
            assert response.error_code == "SCHEMA_VALIDATION_FAILED"


# ---------------------------------------------------------------------------
# 3. Gateway Router & Management Tests
# ---------------------------------------------------------------------------

class TestModelGatewayManagement:
    """Tests ModelGateway dynamic routing, health verification, and determinism."""

    def test_default_provider_initialization(self):
        gateway = ModelGateway()
        assert gateway.config.active_provider == ProviderType.OLLAMA
        assert gateway.config.active_model == "qwen2.5:3b-instruct"
        adapter = gateway.get_active_adapter()
        assert isinstance(adapter, OllamaAdapter)

    def test_set_active_provider_healthy_succeeds(self):
        gateway = ModelGateway()

        # Mock healthy response for LlamaCpp
        with patch("urllib.request.urlopen", return_value=MockHTTPResponse({"status": "ok"}, status=200)):
            status = gateway.set_active_provider(
                provider_type=ProviderType.LLAMACPP,
                model="mistral-7b-q4",
                verify_health=True,
            )
            assert status.is_available is True
            assert gateway.config.active_provider == ProviderType.LLAMACPP
            assert gateway.config.active_model == "mistral-7b-q4"
            assert isinstance(gateway.get_active_adapter(), LlamaCppAdapter)

    def test_set_active_provider_offline_fails_loudly_and_preserves_active(self):
        gateway = ModelGateway()
        original_provider = gateway.config.active_provider

        # Mock connection error on target provider
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
            with pytest.raises(ValueError) as exc_info:
                gateway.set_active_provider(
                    provider_type=ProviderType.OPENAI_COMPATIBLE,
                    verify_health=True,
                )
            assert "offline or unreachable" in str(exc_info.value)
            # Active provider remains original
            assert gateway.config.active_provider == original_provider

    def test_set_active_provider_without_health_check_airgapped_override(self):
        gateway = ModelGateway()
        # Allows manual override in air-gapped scenarios when server is ready but not yet listening
        gateway.set_active_provider(
            provider_type=ProviderType.LLAMACPP,
            model="custom-gguf",
            endpoint_url="http://192.168.1.100:8080",
            verify_health=False,
        )
        assert gateway.config.active_provider == ProviderType.LLAMACPP
        assert gateway.config.active_model == "custom-gguf"
        assert gateway.get_active_adapter().endpoint_url == "http://192.168.1.100:8080"

    def test_deterministic_temperature_zero_enforcement(self):
        gateway = ModelGateway()
        captured_payloads = []

        def capture_urlopen(req, *args, **kwargs):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return MockHTTPResponse({"response": '{"ok": true}'}, status=200)

        with patch("urllib.request.urlopen", side_effect=capture_urlopen):
            # User passed temperature=0.8, gateway MUST enforce temperature=0.0
            req = ModelRequest(prompt="Deterministic clustering", temperature=0.8)
            res = gateway.generate_structured(req)

            assert res.success is True
            assert len(captured_payloads) == 1
            assert captured_payloads[0]["options"]["temperature"] == 0.0

    def test_list_available_providers_aggregates_health(self):
        gateway = ModelGateway()

        def mock_dispatch(req, *args, **kwargs):
            url = req.full_url
            if "11434" in url:
                return MockHTTPResponse({"models": [{"name": "qwen2.5:3b-instruct"}]}, status=200)
            elif "8080" in url:
                return MockHTTPResponse({"status": "ok"}, status=200)
            else:
                raise urllib.error.HTTPError(url=url, code=401, msg="Unauthorized", hdrs={}, fp=io.BytesIO(b""))

        with patch("urllib.request.urlopen", side_effect=mock_dispatch):
            providers = gateway.list_available_providers()
            assert len(providers) == 4
            assert providers[ProviderType.OLLAMA.value].is_available is True
            assert providers[ProviderType.LLAMACPP.value].is_available is True
            assert providers[ProviderType.OPENAI_COMPATIBLE.value].is_available is False
            assert providers[ProviderType.ANTHROPIC.value].is_available is False

    def test_ping_provider_does_not_change_active_routing(self):
        gateway = ModelGateway()
        initial_provider = gateway.config.active_provider

        with patch("urllib.request.urlopen", return_value=MockHTTPResponse({"status": "ok"}, status=200)):
            ping_status = gateway.ping_provider(ProviderType.LLAMACPP)
            assert ping_status.is_available is True
            assert gateway.config.active_provider == initial_provider

    def test_singleton_get_model_gateway(self):
        gw1 = get_model_gateway()
        gw2 = model_gateway
        assert gw1 is gw2
        assert isinstance(gw1, ModelGateway)
