"""
DataPilot OS — Model Management REST API.
Exposes endpoints to query supported providers, inspect active model configuration,
ping endpoints on-demand, execute structured test completions, and switch active providers.

STRICT ZERO SILENT FALLBACK:
Switching to an unreachable provider or querying an offline provider fails loudly
with explicit HTTP 400/502 errors and structured diagnostic detail.
"""
from typing import List, Optional, Dict, Any
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.intelligence.model_gateway import (
    model_gateway,
    ProviderType,
    ModelRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/models", tags=["models"])


# ---------------------------------------------------------------------------
# Request & Response Contracts
# ---------------------------------------------------------------------------

class SwitchProviderRequest(BaseModel):
    provider: str = Field(..., description="Target provider identifier (e.g. 'ollama', 'llama_cpp', 'openai_compatible', 'anthropic')")
    model: Optional[str] = Field(default=None, description="Model identifier override")
    endpoint_url: Optional[str] = Field(default=None, description="Custom endpoint URL override")
    api_key: Optional[str] = Field(default=None, description="Custom API key / bearer token override")
    verify_health: bool = Field(default=True, description="Whether to ping target provider before committing switch")


class PingProviderRequest(BaseModel):
    provider: str = Field(..., description="Provider identifier to ping")
    endpoint_url: Optional[str] = Field(default=None, description="Optional custom endpoint URL to test")


class ModelTestRequest(BaseModel):
    prompt: str = Field(default="Respond with JSON status: OK", description="Test prompt")
    model: Optional[str] = Field(default=None, description="Optional model override")


class ProviderInfoResponse(BaseModel):
    provider: str
    is_available: bool
    endpoint_url: str
    available_models: List[str] = Field(default_factory=list)
    latency_ms: Optional[float] = None
    error_message: Optional[str] = None


class ActiveModelStatusResponse(BaseModel):
    active_provider: str
    active_model: str
    is_available: bool
    endpoint_url: str


class ModelTestResponse(BaseModel):
    success: bool
    provider: str
    model_used: str
    latency_ms: float = 0.0
    content: Optional[str] = None
    parsed_json: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/providers", response_model=List[ProviderInfoResponse])
def get_providers():
    """Returns list of all supported providers with health status, endpoint URLs, and available models."""
    providers_health = model_gateway.list_available_providers()
    response: List[ProviderInfoResponse] = []
    for p_name, health in providers_health.items():
        response.append(
            ProviderInfoResponse(
                provider=p_name,
                is_available=health.is_available,
                endpoint_url=health.endpoint_url,
                available_models=health.available_models,
                latency_ms=health.latency_ms,
                error_message=health.error_message,
            )
        )
    return response


@router.get("/active", response_model=ActiveModelStatusResponse)
def get_active_model_status():
    """Returns current active provider, active model, and availability status."""
    adapter = model_gateway.get_active_adapter()
    health = adapter.check_health()
    return ActiveModelStatusResponse(
        active_provider=model_gateway.config.active_provider.value,
        active_model=model_gateway.config.active_model,
        is_available=health.is_available,
        endpoint_url=health.endpoint_url,
    )


@router.post("/active", response_model=ActiveModelStatusResponse)
def switch_active_provider(req: SwitchProviderRequest):
    """
    Switches the active LLM provider and default model.
    Validates target health unless verify_health=False.
    If target is offline, fails loudly with HTTP 400 and preserves current active provider.
    """
    try:
        p_type = ProviderType(req.provider.lower())
    except ValueError:
        valid_types = [p.value for p in ProviderType]
        raise HTTPException(
            status_code=400,
            detail=f"Unknown provider '{req.provider}'. Supported providers: {valid_types}"
        )

    try:
        health = model_gateway.set_active_provider(
            provider_type=p_type,
            model=req.model,
            endpoint_url=req.endpoint_url,
            api_key=req.api_key,
            verify_health=req.verify_health,
        )
    except ValueError as e:
        logger.warning("Rejected provider switch to '%s': %s", req.provider, e)
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    return ActiveModelStatusResponse(
        active_provider=model_gateway.config.active_provider.value,
        active_model=model_gateway.config.active_model,
        is_available=health.is_available,
        endpoint_url=health.endpoint_url,
    )


@router.post("/ping", response_model=ProviderInfoResponse)
def ping_provider(req: PingProviderRequest):
    """Pings a provider endpoint on-demand to test connectivity without switching active provider."""
    try:
        p_type = ProviderType(req.provider.lower())
    except ValueError:
        valid_types = [p.value for p in ProviderType]
        raise HTTPException(
            status_code=400,
            detail=f"Unknown provider '{req.provider}'. Supported providers: {valid_types}"
        )

    if req.endpoint_url:
        adapter = model_gateway.get_adapter(p_type)
        temp_adapter = adapter.__class__(
            endpoint_url=req.endpoint_url,
            api_key=adapter.api_key,
            default_model=adapter.default_model,
            timeout_sec=5.0,
        )
        health = temp_adapter.check_health()
    else:
        health = model_gateway.ping_provider(p_type)

    return ProviderInfoResponse(
        provider=health.provider_type,
        is_available=health.is_available,
        endpoint_url=health.endpoint_url,
        available_models=health.available_models,
        latency_ms=health.latency_ms,
        error_message=health.error_message,
    )


@router.post("/test", response_model=ModelTestResponse)
def test_active_model(req: ModelTestRequest):
    """Sends a test request through the active provider to verify completion latency and structured parsing."""
    test_req = ModelRequest(
        prompt=req.prompt,
        system_prompt="You are a system health verification probe. Respond strictly with JSON: {\"status\": \"OK\"}",
        response_schema={"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]},
        temperature=0.0,
        model=req.model,
        timeout_sec=30.0,
    )
    resp = model_gateway.generate_structured(test_req)
    if not resp.success:
        raise HTTPException(
            status_code=502,
            detail=f"Model test failed on provider '{resp.provider}': {resp.error_message}",
        )
    return ModelTestResponse(
        success=resp.success,
        provider=resp.provider,
        model_used=resp.model_used,
        latency_ms=resp.latency_ms,
        content=resp.content,
        parsed_json=resp.parsed_json,
        error_message=resp.error_message,
    )
