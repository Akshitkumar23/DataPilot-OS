import ast
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from pydantic import BaseModel, Field

from backend.core.execution_trace import resolve_origin, trace_event

logger = logging.getLogger(__name__)

OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "180.0"))
OLLAMA_HEALTH_TIMEOUT = float(os.getenv("OLLAMA_HEALTH_TIMEOUT", "3.0"))

DEFAULT_PLANNER_MODEL = os.getenv("OLLAMA_PLANNER_MODEL", "qwen2.5:7b-instruct")
DEFAULT_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:7b-instruct")
DEFAULT_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5:7b-instruct")

EXPLICIT_COMPATIBLE_MODELS = [
    # Prefer an installed instruction-tuned tool model with enough capacity to
    # follow a multi-field ToolSpec contract.  This is availability ranking,
    # not a dataset/query fallback: an explicit OLLAMA_PLANNER_MODEL still wins
    # and any selected model must pass the same strict schema validation.
    "qwen2.5:7b-instruct", "qwen2.5-coder:7b", "qwen2.5:7b",
    "qwen2.5:3b-instruct", "qwen2.5-coder:3b-instruct",
    # Other models can only be chosen explicitly through OLLAMA_PLANNER_MODEL.
    # 2. Gemma Multimodal Series
    "gemma3:1b", "gemma3:4b", "gemma4:e2b", "gemma2:2b",
    # 3. Llama 3.2 Series
    "llama3.2:1b", "llama3.2:3b", "llama3.1:8b", "mistral:7b", "phi3:mini"
]


class OllamaModel(BaseModel):
    name: str
    size_gb: Optional[float] = None
    modified_at: Optional[str] = None
    digest: Optional[str] = None

class OllamaStatus(BaseModel):
    is_running: bool
    ollama_url: str
    available_models: List[OllamaModel] = Field(default_factory=list)
    active_model: Optional[str] = None
    latency_ms: Optional[float] = None
    error: Optional[str] = None

class OllamaReadinessStatus(BaseModel):
    ready: bool
    ollama_url: str = ""
    model: str = ""
    model_available: bool = False
    error_code: Optional[str] = None
    error_message: Optional[str] = None

class OllamaRequest(BaseModel):
    prompt: str = ""
    messages: Optional[List[Dict[str, Any]]] = None
    system_prompt: Optional[str] = None
    response_schema: Optional[Union[Dict[str, Any], str]] = None
    temperature: float = 0.0
    top_p: float = 0.1
    timeout_sec: float = OLLAMA_TIMEOUT
    model: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    think: Optional[bool] = None
    max_tokens: int = 1024

class OllamaResponse(BaseModel):
    success: bool
    content: Optional[str] = None
    parsed_json: Optional[Dict[str, Any]] = None
    latency_ms: float = 0.0
    prompt_eval_count: int = 0
    eval_count: int = 0
    load_duration_ms: float = 0.0
    prompt_eval_duration_ms: float = 0.0
    eval_duration_ms: float = 0.0
    model_used: str = ""
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    error_code: Optional[str] = None
    error_message: Optional[str] = None

class OllamaService:
    def __init__(self):
        self.OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
        self._initial_ollama_url = self.OLLAMA_URL.rstrip("/")
        self.DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", DEFAULT_PLANNER_MODEL)
        self._active_model: Optional[str] = None
        self._model_cache: List[OllamaModel] = []

    def _resolve_ollama_details(self) -> Tuple[str, Dict[str, str], str, Optional[Any]]:
        adapter = None
        try:
            from backend.intelligence.model_gateway import ProviderType, model_gateway

            if model_gateway.config.active_provider == ProviderType.OLLAMA:
                adapter = model_gateway.get_adapter(ProviderType.OLLAMA)
        except Exception:
            adapter = None

        svc_url = str(getattr(self, "OLLAMA_URL", "") or "").strip().rstrip("/")
        initial_url = str(getattr(self, "_initial_ollama_url", "http://localhost:11434") or "").strip().rstrip("/")
        env_url = os.getenv("OLLAMA_URL", "").strip().rstrip("/")
        adapter_url = str(getattr(adapter, "endpoint_url", "") or "").strip().rstrip("/") if adapter is not None else ""

        if svc_url and svc_url != initial_url:
            url = svc_url
        elif adapter_url and adapter_url != "http://localhost:11434" and adapter_url != initial_url:
            url = adapter_url
        elif env_url:
            url = env_url
        else:
            url = svc_url or adapter_url or "http://localhost:11434"

        adapter_key = str(getattr(adapter, "api_key", "") or "").strip() if adapter is not None else ""
        api_key = adapter_key or os.getenv("OLLAMA_API_KEY", "").strip()
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return url, headers, api_key, adapter

    def _resolve_ollama_endpoint_and_headers(self) -> Tuple[str, Dict[str, str]]:
        url, headers, _, _ = self._resolve_ollama_details()
        return url, headers

    def _ollama_request_headers(
        self,
        url: Optional[str] = None,
        *,
        include_content_type: bool = True,
    ) -> Dict[str, str]:
        _, headers = self._resolve_ollama_endpoint_and_headers()
        if include_content_type:
            return dict(headers)
        return {k: v for k, v in headers.items() if k.lower() != "content-type"}

    def _check_ollama_egress_allowed(
        self,
        url: str,
        api_key: str = "",
        adapter: Any = None,
    ) -> Optional[Tuple[str, str]]:
        if self._is_local_endpoint(url):
            return None
        from backend.intelligence.model_gateway import ProviderType

        return self._ensure_external_llm_allowed(
            adapter,
            url,
            provider_type=ProviderType.OLLAMA,
            api_key=api_key,
        )

    def _sanitize_messages_for_remote_endpoint(
        self,
        messages: List[Dict[str, Any]],
        endpoint_url: str,
        *,
        model: str = "",
    ) -> Tuple[List[Dict[str, Any]], bool]:
        if self._is_local_endpoint(endpoint_url):
            return messages, False

        from backend.agent.network_policy import network_policy_manager
        from backend.agent.security import redact_secrets

        was_redacted = False

        def _sanitize_text(text: str) -> str:
            nonlocal was_redacted
            if not text:
                return text
            after_secrets = redact_secrets(text)
            after_pii, pii_changed = network_policy_manager.sanitize_outbound_text(after_secrets)
            if after_pii != text or pii_changed:
                was_redacted = True
            return after_pii

        def _sanitize_value(val: Any) -> Any:
            if isinstance(val, str):
                return _sanitize_text(val)
            if isinstance(val, dict):
                return {k: _sanitize_value(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_sanitize_value(item) for item in val]
            return val

        sanitized_messages: List[Dict[str, Any]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                sanitized_messages.append(msg)
                continue
            msg_copy = dict(msg)
            if isinstance(msg_copy.get("content"), (str, dict, list)):
                msg_copy["content"] = _sanitize_value(msg_copy["content"])
            if isinstance(msg_copy.get("thinking"), str):
                msg_copy["thinking"] = _sanitize_text(msg_copy["thinking"])
            if isinstance(msg_copy.get("arguments"), (str, dict, list)):
                msg_copy["arguments"] = _sanitize_value(msg_copy["arguments"])
            if isinstance(msg_copy.get("tool_calls"), list):
                new_calls: List[Any] = []
                for tc in msg_copy["tool_calls"]:
                    if not isinstance(tc, dict):
                        new_calls.append(tc)
                        continue
                    tc_copy = dict(tc)
                    if isinstance(tc_copy.get("arguments"), (str, dict, list)):
                        tc_copy["arguments"] = _sanitize_value(tc_copy["arguments"])
                    fn = tc_copy.get("function")
                    if isinstance(fn, dict):
                        fn_copy = dict(fn)
                        if isinstance(fn_copy.get("arguments"), (str, dict, list)):
                            fn_copy["arguments"] = _sanitize_value(fn_copy["arguments"])
                        tc_copy["function"] = fn_copy
                    new_calls.append(tc_copy)
                msg_copy["tool_calls"] = new_calls
            sanitized_messages.append(msg_copy)

        try:
            network_policy_manager.record_outbound_audit(
                "llm_remote",
                endpoint_url,
                "DISPATCH",
                detail=f"model={model}",
                redacted=was_redacted,
            )
        except Exception as exc:
            logger.debug("Outbound LLM audit logging skipped: %s", exc)

        return sanitized_messages, was_redacted

    def _get_active_gateway_provider(self) -> Optional[Tuple[Any, Any]]:
        from backend.intelligence.model_gateway import ProviderType, model_gateway

        active_provider = model_gateway.config.active_provider
        if active_provider in {ProviderType.OPENAI_COMPATIBLE, ProviderType.ANTHROPIC}:
            return active_provider, model_gateway.get_active_adapter()

        env_provider = os.getenv("DATAPILOT_LLM_PROVIDER", "").strip().lower()
        if env_provider and active_provider == ProviderType.OLLAMA:
            try:
                parsed = ProviderType(env_provider)
            except ValueError:
                logger.warning("Ignoring unknown DATAPILOT_LLM_PROVIDER=%r", env_provider)
                return None
            if parsed in {ProviderType.OPENAI_COMPATIBLE, ProviderType.ANTHROPIC}:
                return parsed, model_gateway.get_adapter(parsed)
        return None

    @staticmethod
    def _resolve_cloud_config(provider_type: Any, adapter: Any) -> Tuple[str, str, str]:
        from backend.intelligence.model_gateway import OpenAICompatibleAdapter, ProviderType, model_gateway

        endpoint_url = str(getattr(adapter, "endpoint_url", "") or "").strip().rstrip("/")
        api_key = str(getattr(adapter, "api_key", "") or "").strip()
        default_model = str(getattr(adapter, "default_model", "") or "").strip()

        if model_gateway.config.active_provider == provider_type:
            if not default_model:
                default_model = str(model_gateway.config.active_model or "").strip()
            if provider_type == ProviderType.OPENAI_COMPATIBLE and endpoint_url:
                endpoint_url = OpenAICompatibleAdapter._normalize_endpoint_url(endpoint_url)
            return endpoint_url, api_key, default_model

        if provider_type == ProviderType.OPENAI_COMPATIBLE:
            endpoint_url = (os.getenv("OPENAI_API_BASE", "").strip() or endpoint_url).rstrip("/")
            if endpoint_url:
                endpoint_url = OpenAICompatibleAdapter._normalize_endpoint_url(endpoint_url)
            api_key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
            default_model = os.getenv("OPENAI_MODEL", "").strip() or default_model
        elif provider_type == ProviderType.ANTHROPIC:
            endpoint_url = (os.getenv("ANTHROPIC_API_BASE", "").strip() or endpoint_url).rstrip("/")
            api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "").strip()
            default_model = os.getenv("ANTHROPIC_MODEL", "").strip() or default_model
        return endpoint_url, api_key, default_model

    @staticmethod
    def _is_local_endpoint(endpoint_url: str) -> bool:
        url = str(endpoint_url or "").strip()
        if not url:
            return False
        try:
            parsed = urllib.parse.urlparse(url)
        except ValueError:
            return False
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if scheme not in {"http", "https"} or host not in {"localhost", "127.0.0.1", "::1"}:
            return False
        return url.startswith((
            "http://localhost",
            "http://127.0.0.1",
            "https://localhost",
            "https://127.0.0.1",
            "http://[::1]",
            "https://[::1]",
        ))

    _PUBLIC_CLOUD_DOMAINS = (
        "openai.com",
        "openrouter.ai",
        "anthropic.com",
        "groq.com",
        "together.xyz",
        "together.ai",
        "mistral.ai",
        "deepseek.com",
        "googleapis.com",
        "fireworks.ai",
        "perplexity.ai",
        "cohere.com",
        "cohere.ai",
        "x.ai",
        "ollama.com",
    )

    @classmethod
    def _is_public_cloud_endpoint(cls, endpoint_url: str) -> bool:
        try:
            host = (urllib.parse.urlparse(str(endpoint_url or "")).hostname or "").strip().lower().rstrip(".")
        except ValueError:
            return True
        if not host:
            return True
        return any(host == dom or host.endswith("." + dom) for dom in cls._PUBLIC_CLOUD_DOMAINS)

    def _ensure_external_llm_allowed(
        self,
        adapter: Any = None,
        endpoint_url: Optional[str] = None,
        *,
        provider_type: Optional[Any] = None,
        api_key: Optional[str] = None,
        require_key: Optional[bool] = None,
    ) -> Optional[Tuple[str, str]]:
        from backend.intelligence.model_gateway import AnthropicAdapter, ProviderType

        if isinstance(adapter, str) and endpoint_url is None:
            adapter_obj = None
            url = adapter.strip()
        else:
            adapter_obj = adapter
            url = str(
                endpoint_url if endpoint_url is not None else getattr(adapter_obj, "endpoint_url", "") or ""
            ).strip()

        if not url:
            return "EXTERNAL_LLM_DISABLED", "Cloud LLM endpoint URL is not configured."
        if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in url) or "\\" in url:
            return "EXTERNAL_LLM_DISABLED", f"Invalid cloud LLM endpoint URL '{url}'."

        try:
            parsed = urllib.parse.urlparse(url)
        except ValueError as exc:
            return "EXTERNAL_LLM_DISABLED", f"Invalid cloud LLM endpoint URL '{url}': {exc}"
        if (
            (parsed.scheme or "").lower() not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or "@" in parsed.netloc
        ):
            return "EXTERNAL_LLM_DISABLED", f"Invalid cloud LLM endpoint URL '{url}'."

        host = (parsed.hostname or "").strip().lower().rstrip(".")
        is_local = self._is_local_endpoint(url)
        if not is_local:
            try:
                from backend.agent.network_policy import _is_blocked_ip, _parse_ip_literal, network_policy_manager

                can_call_fn = getattr(network_policy_manager, "can_call_external_llm", None)
                if callable(can_call_fn):
                    res = can_call_fn()
                    allowed = bool(res[0]) if isinstance(res, tuple) else bool(res)
                else:
                    allowed = not bool(network_policy_manager.is_air_gapped())
                if not allowed:
                    return (
                        "EXTERNAL_LLM_DISABLED",
                        "External cloud LLM calls are disabled while Air-Gap Mode is enabled. "
                        "Enable online access in Network Policy settings or use a local endpoint.",
                    )

                check_outbound_fn = getattr(network_policy_manager, "check_outbound_url", None)
                if callable(check_outbound_fn):
                    url_ok, reason = check_outbound_fn(url)
                    if not url_ok:
                        return "EXTERNAL_LLM_DISABLED", f"External LLM URL blocked by Network Policy: {reason}"
                else:
                    policy = network_policy_manager.get_policy()
                    allowed_domains = policy.get("allowed_domains") or []
                    is_raw_loopback = host in {"localhost", "127.0.0.1", "::1"}
                    if not is_raw_loopback or allowed_domains:
                        allow_private = os.getenv("DATAPILOT_ALLOW_PRIVATE_LLM", "").strip().lower() in {
                            "1",
                            "true",
                            "yes",
                        }
                        if allow_private:
                            # Explicitly opted into private/LAN/Tailscale remote GPU: still block cloud metadata, loopback spoofing, and unallowlisted domains.
                            ip_lit = _parse_ip_literal(host)
                            if ip_lit is not None and (
                                ip_lit.is_link_local or ip_lit.is_multicast or ip_lit.is_unspecified or ip_lit.is_loopback
                            ):
                                return (
                                    "EXTERNAL_LLM_DISABLED",
                                    f"External LLM URL blocked by SSRF protection ({_is_blocked_ip(ip_lit) or ip_lit}).",
                                )
                            if host in {"metadata", "metadata.google.internal", "metadata.goog", "instance-data"} or host.endswith((".internal", ".arpa")):
                                return (
                                    "EXTERNAL_LLM_DISABLED",
                                    f"External LLM URL blocked by SSRF protection for '{host}'.",
                                )
                            if allowed_domains:
                                from backend.agent.network_policy import _matches_allowed_domains
                                if not _matches_allowed_domains(host, allowed_domains):
                                    return (
                                        "EXTERNAL_LLM_DISABLED",
                                        f"Hostname '{host}' is not in allowed_domains.",
                                    )
                        else:
                            url_ok, reason = network_policy_manager.validate_outbound_url(url)
                            if not url_ok:
                                return (
                                    "EXTERNAL_LLM_DISABLED",
                                    f"External LLM URL blocked by Network Policy: {reason}",
                                )
            except Exception as exc:
                return "EXTERNAL_LLM_DISABLED", f"External LLM egress check failed closed: {exc}"

        if provider_type is not None:
            resolved_provider = provider_type
        elif isinstance(adapter_obj, AnthropicAdapter):
            resolved_provider = ProviderType.ANTHROPIC
        elif adapter_obj is not None and adapter_obj.__class__.__name__ == "OllamaAdapter":
            resolved_provider = ProviderType.OLLAMA
        elif adapter_obj is None:
            resolved_provider = ProviderType.OLLAMA
        else:
            resolved_provider = ProviderType.OPENAI_COMPATIBLE

        eff_key = str(
            api_key
            if api_key is not None
            else (getattr(adapter_obj, "api_key", "") if adapter_obj is not None else "")
            or (os.getenv("OLLAMA_API_KEY", "") if resolved_provider == ProviderType.OLLAMA else "")
        ).strip()

        is_ollama_cloud = host == "ollama.com" or host.endswith(".ollama.com")
        is_public_cloud = self._is_public_cloud_endpoint(url)
        allow_keyless_remote = os.getenv("DATAPILOT_ALLOW_KEYLESS_REMOTE_LLM", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if require_key is True and not eff_key:
            return "API_KEY_MISSING", f"API key is missing for {resolved_provider.value} provider ({url})."
        if require_key is False:
            return None
        if resolved_provider == ProviderType.ANTHROPIC and not eff_key:
            return "API_KEY_MISSING", f"API key is missing for Anthropic provider ({url})."
        if resolved_provider == ProviderType.OPENAI_COMPATIBLE and not is_local and not eff_key:
            if not (allow_keyless_remote and not is_public_cloud):
                return "API_KEY_MISSING", f"API key is missing for OpenAI-compatible provider ({url})."
        if resolved_provider == ProviderType.OLLAMA and not is_local and is_ollama_cloud and not eff_key:
            return "API_KEY_MISSING", f"API key is missing for Ollama Cloud provider ({url}). Set OLLAMA_API_KEY."
        return None

    def verify_ready(self) -> OllamaReadinessStatus:
        gateway_info = self._get_active_gateway_provider()
        if gateway_info is not None:
            provider_type, adapter = gateway_info
            endpoint_url, api_key, cloud_model = self._resolve_cloud_config(provider_type, adapter)
            err = self._ensure_external_llm_allowed(
                adapter,
                endpoint_url,
                provider_type=provider_type,
                api_key=api_key,
            )
            if err is not None:
                return OllamaReadinessStatus(
                    ready=False,
                    ollama_url=endpoint_url,
                    model=cloud_model,
                    model_available=False,
                    error_code=err[0],
                    error_message=err[1],
                )
            if not cloud_model:
                return OllamaReadinessStatus(
                    ready=False,
                    ollama_url=endpoint_url,
                    model="",
                    model_available=False,
                    error_code="CONFIGURED_MODEL_UNAVAILABLE",
                    error_message=f"No model configured for {provider_type.value} provider at {endpoint_url}.",
                )
            return OllamaReadinessStatus(
                ready=True,
                ollama_url=endpoint_url,
                model=cloud_model,
                model_available=True,
                error_code=None,
                error_message=None,
            )

        ollama_url, _, api_key, adapter = self._resolve_ollama_details()
        err = self._check_ollama_egress_allowed(ollama_url, api_key, adapter)
        if err is not None:
            requested_or_default = (
                self._active_model
                or os.getenv("OLLAMA_PLANNER_MODEL")
                or os.getenv("OLLAMA_MODEL")
                or self.DEFAULT_MODEL
            )
            return OllamaReadinessStatus(
                ready=False,
                ollama_url=ollama_url,
                model=requested_or_default,
                model_available=False,
                error_code=err[0],
                error_message=err[1],
            )

        status = self.detect_server()
        eff_url = status.ollama_url or ollama_url
        if not status.is_running:
            return OllamaReadinessStatus(
                ready=False,
                ollama_url=eff_url,
                model=self.DEFAULT_MODEL,
                model_available=False,
                error_code="INTENT_PLANNER_UNAVAILABLE",
                error_message=status.error or f"Ollama server is unreachable at {eff_url}."
            )

        avail_names = [m.name for m in status.available_models]
        
        selected_model = None
        if self._active_model:
            if any(m == self._active_model for m in avail_names):
                selected_model = self._active_model
            else:
                return OllamaReadinessStatus(
                    ready=False,
                    ollama_url=eff_url,
                    model=self._active_model,
                    model_available=False,
                    error_code="CONFIGURED_MODEL_UNAVAILABLE",
                    error_message=(
                        f"Active model '{self._active_model}' is not available on Ollama server at {eff_url}. "
                        f"Available models: {avail_names}."
                    ),
                )

        if not selected_model:
            # An explicit planner setting is an operator decision and must
            # take precedence over automatic capability ranking.
            requested_model = os.getenv("OLLAMA_PLANNER_MODEL") or os.getenv("OLLAMA_MODEL")
            if not requested_model and adapter is not None:
                gw_model = str(getattr(adapter, "default_model", "") or "").strip()
                if gw_model and gw_model not in {"qwen2.5:7b-instruct", "qwen2.5:3b-instruct"}:
                    requested_model = gw_model
            if requested_model:
                selected_model = next((m for m in avail_names if m == requested_model), None)
                if not selected_model and ":" not in requested_model:
                    selected_model = next(
                        (m for m in avail_names if m.startswith(requested_model + ":")),
                        None,
                    )
                if not selected_model:
                    return OllamaReadinessStatus(
                        ready=False,
                        ollama_url=eff_url,
                        model=requested_model,
                        model_available=False,
                        error_code="CONFIGURED_MODEL_UNAVAILABLE",
                        error_message=(
                            f"Configured model '{requested_model}' is not available on Ollama server at {eff_url}. "
                            f"Available models: {avail_names}. Pull the model via 'ollama pull {requested_model}'."
                        ),
                    )

        if not selected_model:
            # Search strictly within explicit compatible allowlist (exact matches first, then tag prefix)
            for pref in EXPLICIT_COMPATIBLE_MODELS:
                found = next((m for m in avail_names if m == pref), None)
                if found:
                    selected_model = found
                    break
            if not selected_model:
                for pref in EXPLICIT_COMPATIBLE_MODELS:
                    base = pref.split(":")[0]
                    found = next(
                        (m for m in avail_names if m.startswith(pref) or m.startswith(base + ":")),
                        None,
                    )
                    if found:
                        selected_model = found
                        break

        if not selected_model:
            return OllamaReadinessStatus(
                ready=False,
                ollama_url=eff_url,
                model=self.DEFAULT_MODEL,
                model_available=False,
                error_code="OLLAMA_MODEL_NOT_FOUND",
                error_message=(
                    f"No compatible model found on Ollama server at {eff_url}. "
                    f"Available models: {avail_names}. Required one of: {EXPLICIT_COMPATIBLE_MODELS}."
                ),
            )

        self._active_model = selected_model
        return OllamaReadinessStatus(
            ready=True,
            ollama_url=eff_url,
            model=selected_model,
            model_available=True,
            error_code=None,
            error_message=None
        )

    def detect_server(self) -> OllamaStatus:
        """
        Detects if the Ollama server is running and fetches available models.
        Returns a typed status object instead of throwing exceptions.
        """
        ollama_url, _, api_key, adapter = self._resolve_ollama_details()
        err = self._check_ollama_egress_allowed(ollama_url, api_key, adapter)
        if err is not None:
            return OllamaStatus(
                is_running=False,
                ollama_url=ollama_url,
                error=f"{err[0]}: {err[1]}",
            )

        url = f"{ollama_url}/api/tags"
        req_headers = self._ollama_request_headers(ollama_url, include_content_type=False)
        start_time = time.time()
        
        try:
            req = urllib.request.Request(url, headers=req_headers, method="GET")
            with urllib.request.urlopen(req, timeout=OLLAMA_HEALTH_TIMEOUT) as response:
                latency_ms = (time.time() - start_time) * 1000
                data = json.loads(response.read().decode("utf-8"))
                
                models = []
                for m in data.get("models", []):
                    size_gb = m.get("size", 0) / (1024**3) if "size" in m else None
                    models.append(OllamaModel(
                        name=m.get("name", ""),
                        size_gb=size_gb,
                        modified_at=m.get("modified_at"),
                        digest=m.get("digest")
                    ))
                
                self._model_cache = models
                return OllamaStatus(
                    is_running=True,
                    ollama_url=ollama_url,
                    available_models=models,
                    active_model=self.get_active_model(),
                    latency_ms=latency_ms,
                    error=None
                )
        except urllib.error.URLError as e:
            return OllamaStatus(
                is_running=False,
                ollama_url=ollama_url,
                error=f"OLLAMA_UNAVAILABLE: Ollama server not running at {ollama_url}. Detail: {str(e)}"
            )
        except Exception as e:
            return OllamaStatus(
                is_running=False,
                ollama_url=ollama_url,
                error=f"OLLAMA_UNAVAILABLE: Unexpected error checking Ollama at {ollama_url}. Detail: {str(e)}"
            )

    def list_models(self) -> List[OllamaModel]:
        """
        Calls detect_server and updates the local model cache, returning the list of available models.
        """
        status = self.detect_server()
        if status.is_running:
            self._model_cache = status.available_models
            return self._model_cache
        return []

    def get_active_model(self) -> Optional[str]:
        """
        Returns the active model, or falls back to default fast model if unassigned.
        """
        gateway_info = self._get_active_gateway_provider()
        if gateway_info is not None:
            provider_type, adapter = gateway_info
            _, _, cloud_model = self._resolve_cloud_config(provider_type, adapter)
            if cloud_model:
                return cloud_model

        if self._active_model:
            return self._active_model

        try:
            from backend.intelligence.model_gateway import ProviderType, model_gateway

            if model_gateway.config.active_provider == ProviderType.OLLAMA:
                gw_model = str(model_gateway.config.active_model or "").strip()
                if gw_model and gw_model not in {"qwen2.5:7b-instruct", "qwen2.5:3b-instruct"}:
                    return gw_model
        except Exception:
            pass

        return os.getenv("OLLAMA_MODEL", self.DEFAULT_MODEL)

    def model_supports_vision(self, model_name: Optional[str] = None) -> bool:
        """Ask Ollama for declared capabilities; unavailable metadata fails closed."""
        if self._get_active_gateway_provider() is not None:
            return False
        selected = str(model_name or self.get_active_model() or "").strip()
        if not selected:
            return False
        ollama_url, headers, api_key, adapter = self._resolve_ollama_details()
        if self._check_ollama_egress_allowed(ollama_url, api_key, adapter) is not None:
            return False
        try:
            payload = json.dumps({"model": selected}).encode("utf-8")
            req = urllib.request.Request(
                f"{ollama_url}/api/show",
                data=payload,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=OLLAMA_HEALTH_TIMEOUT) as response:
                data = json.loads(response.read().decode("utf-8"))
            capabilities = data.get("capabilities") or []
            return any(str(item).strip().lower() == "vision" for item in capabilities)
        except Exception:
            return False

    def set_active_model(self, model_name: str) -> bool:
        """
        Sets the active model if it exists on the Ollama server and syncs with ModelGateway.
        """
        requested = str(model_name or "").strip()
        if not requested:
            return False

        if not self._model_cache:
            self.list_models()

        def _find_match(models: List[OllamaModel]) -> Optional[str]:
            exact = next((m.name for m in models if m.name == requested), None)
            if exact:
                return exact
            if ":" not in requested:
                return next((m.name for m in models if m.name.startswith(requested + ":")), None)
            return None

        models = list(self._model_cache) if self._model_cache else list(self.list_models() or [])
        matched = _find_match(models)
        if not matched:
            models = list(self.list_models() or [])
            matched = _find_match(models)

        if not matched:
            return False

        self._model_cache = models
        self._active_model = matched
        try:
            from backend.intelligence.model_gateway import ProviderType, model_gateway

            if model_gateway.config.active_provider == ProviderType.OLLAMA:
                model_gateway.config.active_model = matched
                adapter = model_gateway.get_adapter(ProviderType.OLLAMA)
                adapter.default_model = matched
        except Exception as exc:
            logger.debug("ModelGateway sync skipped during set_active_model: %s", exc)
        return True

    @staticmethod
    def _extract_think_blocks(text: str) -> Tuple[str, str]:
        """Extract <think>...</think> reasoning blocks cleanly from visible content."""
        if not text:
            return "", ""
        thoughts: List[str] = []

        def _collect(match: re.Match[str]) -> str:
            inner = (match.group(1) or "").strip()
            if inner:
                thoughts.append(inner)
            return ""

        cleaned = re.sub(r"<think>([\s\S]*?)</think>", _collect, text, flags=re.IGNORECASE)
        unclosed = re.search(r"<think>([\s\S]*)$", cleaned, flags=re.IGNORECASE)
        if unclosed:
            tail = (unclosed.group(1) or "").strip()
            if tail:
                thoughts.append(tail)
            cleaned = cleaned[: unclosed.start()]
        return "\n".join(thoughts).strip(), cleaned.strip()

    @staticmethod
    def _strip_tool_call_tags(text: str) -> str:
        """Remove Qwen <tool_call>...</tool_call> XML blocks cleanly from user-visible prose."""
        if not text:
            return ""
        cleaned = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", text, flags=re.IGNORECASE)
        # Also strip any unclosed trailing <tool_call>... block from truncated output
        cleaned = re.sub(r"<tool_call>[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    _WIN_CORRUPT_DRIVE_RE = re.compile(r"^\s*[A-Za-z]:[\x08\x09\x0a\x0c\x0d]")
    _WIN_DRIVE_SINGLE_BS_RE = re.compile(r"^[A-Za-z]:\\(?!\\)")
    _WIN_DRIVE_ANY_BS_RE = re.compile(r"^[A-Za-z]:\\")
    _INVALID_JSON_ESCAPE_RE = re.compile(r"\\(?:[^\"\\/bfnrtu]|u(?![0-9a-fA-F]{4}))")

    @classmethod
    def _contains_corrupted_windows_drive_escape(cls, obj: Any) -> bool:
        if isinstance(obj, str):
            return bool(cls._WIN_CORRUPT_DRIVE_RE.search(obj))
        if isinstance(obj, dict):
            return any(cls._contains_corrupted_windows_drive_escape(v) for v in obj.values())
        if isinstance(obj, list):
            return any(cls._contains_corrupted_windows_drive_escape(v) for v in obj)
        return False

    @classmethod
    def _escape_inner_string_backslashes(
        cls,
        inner: str,
        quote_char: str,
        *,
        convert_single_to_double: bool,
        for_python_literal: bool,
    ) -> str:
        is_win_path_str = bool(cls._WIN_DRIVE_SINGLE_BS_RE.match(inner)) or (
            bool(cls._WIN_DRIVE_ANY_BS_RE.match(inner))
            and bool(cls._INVALID_JSON_ESCAPE_RE.search(inner))
        )
        buf: List[str] = []
        j = 0
        n = len(inner)
        while j < n:
            ch = inner[j]
            if ch == "\\":
                if j + 1 >= n:
                    buf.append("\\\\")
                    j += 1
                    continue
                nxt = inner[j + 1]
                if nxt == "\\":
                    buf.append("\\\\")
                    j += 2
                    continue
                if nxt == quote_char:
                    if quote_char == "'" and convert_single_to_double:
                        buf.append("'")
                    else:
                        buf.append("\\" + quote_char)
                    j += 2
                    continue
                if nxt == '"' and quote_char == "'" and convert_single_to_double:
                    buf.append('\\"')
                    j += 2
                    continue
                if nxt == "'" and quote_char == '"' and not convert_single_to_double and not for_python_literal:
                    buf.append("\\\\'" if is_win_path_str else "'")
                    j += 2
                    continue
                if is_win_path_str:
                    buf.append("\\\\")
                    j += 1
                    continue
                if nxt == "/":
                    buf.append("\\/")
                    j += 2
                    continue
                if nxt == "u":
                    if j + 6 <= n and all(c in "0123456789abcdefABCDEF" for c in inner[j + 2:j + 6]):
                        buf.append(inner[j:j + 6])
                        j += 6
                    else:
                        buf.append("\\\\")
                        j += 1
                    continue
                if nxt in ("n", "t", "r"):
                    buf.append("\\" + nxt)
                    j += 2
                    continue
                if nxt in ("b", "f"):
                    last_sep = max(
                        inner.rfind(" ", 0, j),
                        inner.rfind("\t", 0, j),
                        inner.rfind("\n", 0, j),
                        inner.rfind("\r", 0, j),
                    )
                    segment = inner[last_sep + 1:j]
                    if re.search(r"(?:[A-Za-z]:\\|^\\\\[^\\/\s]+\\)", segment):
                        buf.append("\\\\" + nxt)
                    else:
                        buf.append("\\" + nxt)
                    j += 2
                    continue
                buf.append("\\\\")
                j += 1
                continue
            if ch == '"' and quote_char == "'" and convert_single_to_double:
                buf.append('\\"')
            else:
                buf.append(ch)
            j += 1
        return "".join(buf)

    @classmethod
    def _repair_structured_text(
        cls,
        text: str,
        *,
        convert_single_to_double: bool = False,
        for_python_literal: bool = False,
    ) -> str:
        out: List[str] = []
        n = len(text)
        i = 0
        while i < n:
            ch = text[i]
            if ch in ('"', "'"):
                quote = ch
                j = i + 1
                escaped = False
                closed = False
                while j < n:
                    c = text[j]
                    if escaped:
                        escaped = False
                    elif c == "\\":
                        escaped = True
                    elif c == quote:
                        closed = True
                        break
                    j += 1
                if not closed:
                    out.append(text[i:])
                    break
                inner = text[i + 1:j]
                repaired_inner = cls._escape_inner_string_backslashes(
                    inner,
                    quote,
                    convert_single_to_double=convert_single_to_double,
                    for_python_literal=for_python_literal,
                )
                target_quote = '"' if (quote == "'" and convert_single_to_double) else quote
                out.append(target_quote + repaired_inner + target_quote)
                i = j + 1
                continue
            if ch == ",":
                k = i + 1
                while k < n and text[k] in " \t\r\n":
                    k += 1
                if k < n and text[k] in ("}", "]"):
                    i += 1
                    continue
            out.append(ch)
            i += 1
        return "".join(out)

    @classmethod
    def _parse_json_or_literal(
        cls,
        raw_text: str,
        *,
        allow_list: bool = False,
    ) -> Tuple[Optional[Any], Optional[str]]:
        stripped = raw_text.strip()
        if not stripped:
            return {}, None

        first_err: Optional[str] = None
        try:
            loaded = json.loads(stripped)
            if not cls._contains_corrupted_windows_drive_escape(loaded):
                return loaded, None
        except json.JSONDecodeError as err:
            first_err = str(err)

        # Pass 1: Double-quoted JSON backslash + trailing-comma repair
        repaired_json = cls._repair_structured_text(stripped, convert_single_to_double=False)
        try:
            loaded = json.loads(repaired_json)
            return loaded, None
        except json.JSONDecodeError as err:
            if first_err is None:
                first_err = str(err)

        # Pass 2: Convert single-quoted keys/values to JSON double quotes + backslash/comma repair
        if "'" in stripped and stripped.startswith(("{", "[") if allow_list else "{"):
            repaired_sq = cls._repair_structured_text(stripped, convert_single_to_double=True)
            try:
                loaded = json.loads(repaired_sq)
                return loaded, None
            except json.JSONDecodeError:
                pass

        # Pass 3: Safe ast.literal_eval fallback for Python-style dicts/lists (True/False/None, single quotes)
        allowed_types: Any = (dict, list) if allow_list else dict
        if stripped.startswith(("{", "[") if allow_list else "{") and len(stripped) <= 200_000:
            repaired_py = cls._repair_structured_text(
                stripped,
                convert_single_to_double=False,
                for_python_literal=True,
            )
            try:
                literal_val = ast.literal_eval(repaired_py)
                if isinstance(literal_val, allowed_types):
                    return literal_val, None
            except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
                pass

        return None, first_err or "Invalid JSON"

    @classmethod
    def parse_tool_arguments(cls, raw_args: Any) -> Dict[str, Any]:
        """Parse tool-call arguments with safe Windows backslash, single-quote, and trailing-comma repair."""
        if isinstance(raw_args, dict):
            return raw_args
        if raw_args is None:
            return {}
        if isinstance(raw_args, str):
            stripped = raw_args.strip()
            if not stripped:
                return {}
            loaded, parse_err = cls._parse_json_or_literal(stripped, allow_list=False)
            if parse_err is None:
                if loaded is None:
                    return {}
                return loaded if isinstance(loaded, dict) else {"value": loaded}
            return {
                "__parse_error__": parse_err,
                "__raw_args__": raw_args,
            }
        return {
            "__parse_error__": f"Expected JSON object or string, got {type(raw_args).__name__}",
            "__raw_args__": str(raw_args),
        }

    @classmethod
    def _extract_qwen_tool_calls(
        cls,
        message: Optional[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Extract native Ollama tool_calls and fallback <tool_call> XML blocks from message.

        Returns ``(normalized_tool_calls, cleaned_content)`` with all XML tags stripped.
        """
        if not isinstance(message, dict):
            return [], ""

        raw_content = str(message.get("content") or "")
        _, content_no_think = cls._extract_think_blocks(raw_content)
        normalized_calls: List[Dict[str, Any]] = []
        seen_signatures: set[Tuple[str, str]] = set()

        def _append_call(name: Any, arguments: Any, call_id: Optional[str] = None) -> None:
            if not isinstance(name, str) or not name.strip():
                return
            clean_name = name.strip()
            args_dict = cls.parse_tool_arguments(arguments)
            sig = (clean_name, json.dumps(args_dict, sort_keys=True, default=str))
            if sig in seen_signatures:
                return
            seen_signatures.add(sig)
            normalized_calls.append({
                "id": call_id or f"call_{len(normalized_calls) + 1}",
                "type": "function",
                "function": {
                    "name": clean_name,
                    "arguments": args_dict,
                },
            })

        raw_tool_calls = message.get("tool_calls") or []
        if isinstance(raw_tool_calls, list):
            for idx, call in enumerate(raw_tool_calls):
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") if isinstance(call.get("function"), dict) else call
                _append_call(
                    fn.get("name"),
                    fn.get("arguments", {}),
                    call_id=call.get("id") or f"call_{idx + 1}",
                )

        for block in re.findall(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", content_no_think, flags=re.IGNORECASE):
            candidate = block.strip()
            if not candidate:
                continue
            if candidate.startswith("```"):
                candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
                candidate = re.sub(r"\s*```$", "", candidate).strip()
            parsed_obj, outer_parse_err = cls._parse_json_or_literal(candidate, allow_list=True)
            if parsed_obj is None:
                match = re.search(r"\{[\s\S]*\}", candidate)
                if match:
                    matched_obj, match_err = cls._parse_json_or_literal(match.group(0), allow_list=True)
                    if matched_obj is not None:
                        parsed_obj = matched_obj
                        outer_parse_err = None
                    elif match_err:
                        outer_parse_err = match_err
            if isinstance(parsed_obj, dict):
                _append_call(
                    parsed_obj.get("name") or parsed_obj.get("tool"),
                    parsed_obj.get("arguments", parsed_obj.get("parameters", {})),
                )
            elif isinstance(parsed_obj, list):
                for item in parsed_obj:
                    if isinstance(item, dict):
                        _append_call(
                            item.get("name") or item.get("tool"),
                            item.get("arguments", item.get("parameters", {})),
                        )
            elif outer_parse_err:
                name_match = re.search(r"""['"](?:name|tool)['"]\s*:\s*['"]([^'"]+)['"]""", candidate)
                if name_match:
                    _append_call(
                        name_match.group(1),
                        {"__parse_error__": outer_parse_err, "__raw_args__": candidate},
                    )

        cleaned_content = cls._strip_tool_call_tags(content_no_think)
        return normalized_calls, cleaned_content

    @staticmethod
    def _looks_like_broken_tool_output(content: str) -> bool:
        """True when the model attempted a JSON/tool envelope that did not parse."""
        text = (content or "").strip()
        if not text:
            return False
        if "<tool_call" in text.lower():
            return True
        if text.startswith("```"):
            return True
        if text[0] not in "{[":
            return False
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return True
        if isinstance(parsed, dict):
            return not (parsed.get("answer") or parsed.get("response"))
        return True

    def _repair_tool_json(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        broken_content: str,
        timeout_sec: float,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """One grammar-constrained repair attempt: ask Ollama for strict JSON and
        accept only tool names that exist in the live tool schema."""
        allowed: List[str] = []
        for tool in tools or []:
            fn = (tool or {}).get("function") or {}
            name = fn.get("name")
            if isinstance(name, str) and name.strip():
                allowed.append(name.strip())
        schema_hint = ", ".join(allowed[:24]) or "(none)"
        repair_messages = [dict(msg) for msg in messages if isinstance(msg, dict)]
        if broken_content.strip():
            repair_messages.append({"role": "assistant", "content": broken_content[:2000]})
        repair_messages.append({
            "role": "user",
            "content": (
                "Your previous reply could not be parsed as a tool call. Reply with ONE JSON object and nothing else. "
                f'Use {{"tool_calls": [{{"name": "<one of: {schema_hint}>", "arguments": {{...}}}}]}} '
                'or {"answer": "<final answer>"}. No markdown fences and no prose.'
            ),
        })
        ollama_url, headers, api_key, adapter = self._resolve_ollama_details()
        if self._check_ollama_egress_allowed(ollama_url, api_key, adapter) is not None:
            return [], ""
        repair_messages, _ = self._sanitize_messages_for_remote_endpoint(
            repair_messages,
            ollama_url,
            model=model,
        )
        payload = {
            "model": model,
            "messages": repair_messages,
            "stream": False,
            "format": "json",
            "think": False,
            "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "60m"),
            "options": {
                "temperature": 0.0,
                "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "8192")),
            },
        }
        try:
            req = urllib.request.Request(
                f"{ollama_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as response:
                data = json.loads(response.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            logger.warning("[ollama] JSON tool-call repair failed: %s", exc)
            return [], ""

        content = str((data.get("message") or {}).get("content") or "")
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            return [], ""
        if not isinstance(parsed, dict):
            return [], ""

        answer = str(parsed.get("answer") or parsed.get("response") or "").strip()
        raw_calls = parsed.get("tool_calls")
        if raw_calls is None and parsed.get("name") and parsed.get("arguments") is not None:
            raw_calls = [parsed]
        calls, _ = self._extract_qwen_tool_calls({
            "content": "",
            "tool_calls": raw_calls if isinstance(raw_calls, list) else [],
        })
        allowed_set = set(allowed)
        valid_calls = [
            call for call in calls
            if call["function"]["name"] in allowed_set
            and "__parse_error__" not in call["function"]["arguments"]
        ]
        return valid_calls, answer if not valid_calls else ""

    @staticmethod
    def _collect_request_messages(request: OllamaRequest) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []
        if request.messages:
            if request.system_prompt and not (
                isinstance(request.messages[0], dict)
                and request.messages[0].get("role") == "system"
            ):
                messages.append({"role": "system", "content": request.system_prompt})
            for msg in request.messages:
                if isinstance(msg, dict):
                    messages.append(dict(msg))
            if request.prompt and str(request.prompt).strip():
                messages.append({"role": "user", "content": request.prompt})
        else:
            if request.system_prompt:
                messages.append({"role": "system", "content": request.system_prompt})
            messages.append({"role": "user", "content": request.prompt})
        return messages

    @classmethod
    def _convert_messages_for_openai(cls, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        converted: List[Dict[str, Any]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user").strip().lower()
            if role == "tool":
                converted.append({
                    "role": "tool",
                    "tool_call_id": str(msg.get("tool_call_id") or msg.get("id") or "call_1"),
                    "content": str(msg.get("content") or ""),
                })
                continue
            if role == "assistant":
                out: Dict[str, Any] = {
                    "role": "assistant",
                    "content": str(msg.get("content") or ""),
                }
                raw_tcs = msg.get("tool_calls") or []
                if isinstance(raw_tcs, list) and raw_tcs:
                    out_tcs: List[Dict[str, Any]] = []
                    for idx, tc in enumerate(raw_tcs):
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        fn_name = str(fn.get("name") or "").strip()
                        if not fn_name:
                            continue
                        raw_args = fn.get("arguments", {})
                        if isinstance(raw_args, str):
                            args_str = raw_args if raw_args.strip() else "{}"
                        else:
                            args_str = json.dumps(
                                raw_args if raw_args is not None else {},
                                ensure_ascii=False,
                                default=str,
                            )
                        out_tcs.append({
                            "id": str(tc.get("id") or f"call_{idx + 1}"),
                            "type": "function",
                            "function": {"name": fn_name, "arguments": args_str},
                        })
                    if out_tcs:
                        out["tool_calls"] = out_tcs
                converted.append(out)
                continue
            converted.append({
                "role": role if role in {"system", "user"} else "user",
                "content": str(msg.get("content") or ""),
            })
        return converted

    @classmethod
    def _convert_messages_for_anthropic(
        cls,
        messages: List[Dict[str, Any]],
    ) -> Tuple[str, List[Dict[str, Any]]]:
        system_parts: List[str] = []
        converted: List[Dict[str, Any]] = []

        def _append_blocks(role: str, blocks: List[Dict[str, Any]]) -> None:
            if not blocks:
                return
            if converted and converted[-1]["role"] == role:
                converted[-1]["content"].extend(blocks)
            else:
                converted.append({"role": role, "content": blocks})

        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user").strip().lower()
            if role == "system":
                txt = str(msg.get("content") or "").strip()
                if txt:
                    if not converted:
                        system_parts.append(txt)
                    else:
                        _append_blocks("user", [{"type": "text", "text": f"[System Note]\n{txt}"}])
                continue
            if role == "tool":
                tool_use_id = str(msg.get("tool_call_id") or msg.get("id") or "call_1")
                _append_blocks(
                    "user",
                    [{"type": "tool_result", "tool_use_id": tool_use_id, "content": str(msg.get("content") or "")}],
                )
                continue
            if role == "assistant":
                blocks: List[Dict[str, Any]] = []
                txt = str(msg.get("content") or "")
                if txt:
                    blocks.append({"type": "text", "text": txt})
                raw_tcs = msg.get("tool_calls") or []
                if isinstance(raw_tcs, list):
                    for idx, tc in enumerate(raw_tcs):
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        fn_name = str(fn.get("name") or "").strip()
                        if not fn_name:
                            continue
                        args_dict = cls.parse_tool_arguments(fn.get("arguments"))
                        blocks.append({
                            "type": "tool_use",
                            "id": str(tc.get("id") or f"call_{idx + 1}"),
                            "name": fn_name,
                            "input": args_dict,
                        })
                _append_blocks("assistant", blocks)
                continue

            txt = str(msg.get("content") or "")
            if txt:
                _append_blocks("user", [{"type": "text", "text": txt}])

        if not converted:
            converted.append({"role": "user", "content": [{"type": "text", "text": "Continue."}]})
        return "\n\n".join(system_parts).strip(), converted

    @staticmethod
    def _convert_tools_for_anthropic(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        converted: List[Dict[str, Any]] = []
        for tool in tools or []:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            schema = fn.get("parameters") or tool.get("input_schema")
            if not isinstance(schema, dict):
                schema = {"type": "object", "properties": {}}
            elif "type" not in schema:
                schema = {"type": "object", **schema}
            converted.append({
                "name": name,
                "description": str(fn.get("description") or ""),
                "input_schema": schema,
            })
        return converted

    def _build_cloud_request(
        self,
        provider_type: Any,
        adapter: Any,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stream: bool = False,
        response_schema: Optional[Union[Dict[str, Any], str]] = None,
        think: Optional[bool] = None,
    ) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
        from backend.intelligence.model_gateway import ProviderType

        endpoint_url, api_key, _ = self._resolve_cloud_config(provider_type, adapter)
        messages, _ = self._sanitize_messages_for_remote_endpoint(
            messages,
            endpoint_url,
            model=model,
        )
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if stream:
            headers["Accept"] = "text/event-stream"

        if provider_type == ProviderType.ANTHROPIC:
            if api_key:
                headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
            sys_text, ant_msgs = self._convert_messages_for_anthropic(messages)
            payload: Dict[str, Any] = {
                "model": model,
                "messages": ant_msgs,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": stream,
            }
            if sys_text:
                payload["system"] = sys_text
            ant_tools = self._convert_tools_for_anthropic(tools)
            if ant_tools:
                payload["tools"] = ant_tools
            elif isinstance(response_schema, dict):
                payload["tools"] = [{
                    "name": "structured_output",
                    "description": "Output structured data adhering strictly to this schema.",
                    "input_schema": response_schema,
                }]
                payload["tool_choice"] = {"type": "tool", "name": "structured_output"}
            return f"{endpoint_url}/messages", headers, payload

        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        openai_msgs = self._convert_messages_for_openai(messages)
        payload = {
            "model": model,
            "messages": openai_msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
        elif response_schema is not None:
            mentions_json = any("json" in str(m.get("content") or "").lower() for m in openai_msgs)
            if response_schema == "json" or mentions_json:
                payload["response_format"] = {"type": "json_object"}
        if (
            provider_type == ProviderType.OPENAI_COMPATIBLE
            and think is not None
            and not self._is_public_cloud_endpoint(endpoint_url)
        ):
            payload["enable_thinking"] = bool(think)
            payload["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        return f"{endpoint_url}/chat/completions", headers, payload

    @staticmethod
    def _cloud_http_error_code(status_code: int) -> str:
        if status_code in {401, 403}:
            return "UNAUTHORIZED"
        if status_code == 404:
            return "MODEL_NOT_FOUND"
        if status_code == 429:
            return "RATE_LIMITED"
        return f"HTTP_{status_code}"

    def _parse_cloud_nonstream_response(
        self,
        provider_type: Any,
        data: Dict[str, Any],
        *,
        extract_structured_tool: bool = False,
    ) -> Tuple[str, List[Dict[str, Any]], int, int]:
        from backend.intelligence.model_gateway import ProviderType

        if provider_type == ProviderType.ANTHROPIC:
            blocks = data.get("content") or []
            text_parts: List[str] = []
            raw_calls: List[Dict[str, Any]] = []
            if isinstance(blocks, list):
                for idx, blk in enumerate(blocks):
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text":
                        text_parts.append(str(blk.get("text") or ""))
                    elif btype == "tool_use":
                        name = str(blk.get("name") or "").strip()
                        inp = blk.get("input")
                        if extract_structured_tool and name == "structured_output" and isinstance(inp, dict):
                            text_parts.append(json.dumps(inp))
                        elif name:
                            raw_calls.append({
                                "id": str(blk.get("id") or f"call_{idx + 1}"),
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": self.parse_tool_arguments(inp),
                                },
                            })
            usage = data.get("usage") or {}
            return (
                "".join(text_parts),
                raw_calls,
                int(usage.get("input_tokens") or 0),
                int(usage.get("output_tokens") or 0),
            )

        choices = data.get("choices") or []
        msg = choices[0].get("message") or {} if choices and isinstance(choices[0], dict) else {}
        content = str(msg.get("content") or "")
        raw_calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
        usage = data.get("usage") or {}
        return (
            content,
            raw_calls,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
        )

    @staticmethod
    def _make_stream_tag_filter():
        pending_buf = ""
        tag_mode: Optional[str] = None

        def _flush_safe_events(chunk_text: str, final: bool = False) -> List[Dict[str, str]]:
            nonlocal pending_buf, tag_mode
            if chunk_text:
                pending_buf += chunk_text
            raw_events: List[Tuple[str, str]] = []
            while pending_buf:
                if tag_mode == "tool_call":
                    end_idx = pending_buf.lower().find("</tool_call>")
                    if end_idx == -1:
                        if final:
                            pending_buf = ""
                        break
                    pending_buf = pending_buf[end_idx + len("</tool_call>"):]
                    tag_mode = None
                    continue

                if tag_mode == "think":
                    end_idx = pending_buf.lower().find("</think>")
                    if end_idx == -1:
                        if final:
                            if pending_buf:
                                raw_events.append(("thought_delta", pending_buf))
                                pending_buf = ""
                            break
                        hold = len("</think>") - 1
                        if len(pending_buf) > hold:
                            raw_events.append(("thought_delta", pending_buf[:-hold]))
                            pending_buf = pending_buf[-hold:]
                        break
                    if end_idx > 0:
                        raw_events.append(("thought_delta", pending_buf[:end_idx]))
                    pending_buf = pending_buf[end_idx + len("</think>"):]
                    tag_mode = None
                    continue

                lt_idx = pending_buf.find("<")
                if lt_idx == -1:
                    raw_events.append(("token", pending_buf))
                    pending_buf = ""
                    break

                if lt_idx > 0:
                    raw_events.append(("token", pending_buf[:lt_idx]))
                    pending_buf = pending_buf[lt_idx:]

                lower_buf = pending_buf.lower()
                if lower_buf.startswith("<tool_call>"):
                    tag_mode = "tool_call"
                    pending_buf = pending_buf[len("<tool_call>"):]
                    continue
                if lower_buf.startswith("<think>"):
                    tag_mode = "think"
                    pending_buf = pending_buf[len("<think>"):]
                    continue
                if ("<tool_call>".startswith(lower_buf) or "<think>".startswith(lower_buf)) and not final:
                    break
                raw_events.append(("token", pending_buf[0]))
                pending_buf = pending_buf[1:]

            merged: List[Dict[str, str]] = []
            for kind, txt in raw_events:
                if not txt:
                    continue
                if merged and merged[-1]["type"] == kind:
                    key = "delta" if kind == "thought_delta" else "text"
                    merged[-1][key] += txt
                else:
                    merged.append({"type": kind, ("delta" if kind == "thought_delta" else "text"): txt})
            return merged

        return _flush_safe_events

    def _stream_cloud_with_tools(
        self,
        provider_type: Any,
        adapter: Any,
        model: str,
        request: OllamaRequest,
    ) -> Iterator[Dict[str, Any]]:
        from backend.intelligence.model_gateway import ProviderType

        messages = self._collect_request_messages(request)
        url, headers, payload = self._build_cloud_request(
            provider_type,
            adapter,
            model,
            messages,
            tools=request.tools,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=True,
            response_schema=request.response_schema,
            think=request.think,
        )
        start_time = time.time()
        trace_event(
            "llm.request",
            level=logging.DEBUG,
            fn="chat_with_tools_stream",
            provider=provider_type.value,
            model=model,
            msgs=len(messages),
            tools=len(request.tools or []),
            max_tokens=request.max_tokens,
        )

        raw_content_parts: List[str] = []
        raw_thinking_parts: List[str] = []
        tool_call_acc: Dict[int, Dict[str, Any]] = {}
        final_metrics: Dict[str, Any] = {
            "prompt_eval_count": 0,
            "eval_count": 0,
            "load_duration_ms": 0.0,
            "prompt_eval_duration_ms": 0.0,
            "eval_duration_ms": 0.0,
            "model_used": model,
        }
        flush_safe_events = self._make_stream_tag_filter()

        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=request.timeout_sec) as response:
                if hasattr(response, "__iter__") and not isinstance(response, (bytes, str)):
                    line_iter = response
                else:
                    line_iter = response.read().splitlines()

                for raw_line in line_iter:
                    line = (
                        raw_line.decode("utf-8", errors="replace").strip()
                        if isinstance(raw_line, bytes)
                        else str(raw_line).strip()
                    )
                    if not line or line.startswith(":") or line.startswith("event:"):
                        continue
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                    elif line.startswith("{"):
                        data_str = line
                    else:
                        continue
                    if not data_str or data_str == "[DONE]":
                        if data_str == "[DONE]":
                            break
                        continue
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        logger.debug("Ignoring non-JSON SSE chunk from %s: %r", provider_type.value, data_str[:120])
                        continue
                    if not isinstance(chunk, dict):
                        continue

                    if isinstance(chunk.get("error"), dict) or chunk.get("type") == "error":
                        err_obj = chunk.get("error") if isinstance(chunk.get("error"), dict) else chunk
                        err_msg = str(err_obj.get("message") or err_obj or "Cloud stream error")
                        trace_event(
                            "llm.error",
                            level=logging.ERROR,
                            fn="chat_with_tools_stream",
                            provider=provider_type.value,
                            model=model,
                            code="PROVIDER_STREAM_ERROR",
                            origin=resolve_origin(target=self._stream_cloud_with_tools),
                            msg=err_msg,
                        )
                        yield {
                            "type": "error",
                            "error_code": "PROVIDER_STREAM_ERROR",
                            "error_message": err_msg,
                            "model_used": model,
                        }
                        return

                    if provider_type == ProviderType.OPENAI_COMPATIBLE:
                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            final_metrics["prompt_eval_count"] = int(usage.get("prompt_tokens") or 0)
                            final_metrics["eval_count"] = int(usage.get("completion_tokens") or 0)

                        choices = chunk.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            c0 = choices[0]
                            if isinstance(c0.get("delta"), dict):
                                delta = c0["delta"]
                            elif isinstance(c0.get("message"), dict):
                                delta = c0["message"]
                            else:
                                delta = {}

                            think_chunk = delta.get("reasoning_content") or delta.get("thinking") or ""
                            if think_chunk:
                                think_txt = str(think_chunk)
                                raw_thinking_parts.append(think_txt)
                                yield {"type": "thought_delta", "delta": think_txt}

                            text_chunk = delta.get("content") or ""
                            if text_chunk:
                                text_str = str(text_chunk)
                                raw_content_parts.append(text_str)
                                for safe_ev in flush_safe_events(text_str, final=False):
                                    yield safe_ev

                            tc_list = delta.get("tool_calls")
                            if isinstance(tc_list, list):
                                for tc in tc_list:
                                    if not isinstance(tc, dict):
                                        continue
                                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                                    raw_idx = tc.get("index")
                                    if raw_idx is None:
                                        if tc.get("id"):
                                            existing = next(
                                                (k for k, v in tool_call_acc.items() if v["id"] == str(tc["id"])),
                                                None,
                                            )
                                            idx = (
                                                existing
                                                if existing is not None
                                                else (max(tool_call_acc.keys(), default=-1) + 1)
                                            )
                                        elif not fn.get("name") and tool_call_acc:
                                            idx = max(tool_call_acc.keys())
                                        else:
                                            idx = max(tool_call_acc.keys(), default=-1) + 1
                                    else:
                                        idx = int(raw_idx)

                                    entry = tool_call_acc.setdefault(
                                        idx,
                                        {"id": "", "name": "", "arguments_parts": [], "arguments_dict": None},
                                    )
                                    if tc.get("id"):
                                        entry["id"] = str(tc["id"])
                                    if fn.get("name"):
                                        name_chunk = str(fn["name"])
                                        if not entry["name"]:
                                            entry["name"] = name_chunk
                                        elif name_chunk != entry["name"]:
                                            entry["name"] += name_chunk
                                    raw_arg = fn.get("arguments")
                                    if isinstance(raw_arg, dict):
                                        entry["arguments_dict"] = raw_arg
                                    elif raw_arg is not None:
                                        entry["arguments_parts"].append(str(raw_arg))
                    else:
                        ev_type = chunk.get("type")
                        if ev_type == "message" and isinstance(chunk.get("content"), list):
                            usage = chunk.get("usage") or {}
                            if isinstance(usage, dict):
                                final_metrics["prompt_eval_count"] = int(usage.get("input_tokens") or 0)
                                final_metrics["eval_count"] = int(usage.get("output_tokens") or 0)
                            for idx, blk in enumerate(chunk["content"]):
                                if not isinstance(blk, dict):
                                    continue
                                btype = blk.get("type")
                                if btype == "thinking" and blk.get("thinking"):
                                    t_txt = str(blk["thinking"])
                                    raw_thinking_parts.append(t_txt)
                                    yield {"type": "thought_delta", "delta": t_txt}
                                elif btype == "text" and blk.get("text"):
                                    txt = str(blk["text"])
                                    raw_content_parts.append(txt)
                                    for safe_ev in flush_safe_events(txt, final=False):
                                        yield safe_ev
                                elif btype == "tool_use":
                                    init_inp = blk.get("input")
                                    tool_call_acc[idx] = {
                                        "id": str(blk.get("id") or f"call_{idx + 1}"),
                                        "name": str(blk.get("name") or ""),
                                        "arguments_parts": [],
                                        "arguments_dict": init_inp if isinstance(init_inp, dict) else {},
                                    }
                        elif ev_type == "message_start":
                            usage = (chunk.get("message") or {}).get("usage") or {}
                            if isinstance(usage, dict) and "input_tokens" in usage:
                                final_metrics["prompt_eval_count"] = int(usage.get("input_tokens") or 0)
                        elif ev_type == "content_block_start":
                            idx = int(chunk.get("index", 0) or 0)
                            blk = chunk.get("content_block") or {}
                            btype = blk.get("type")
                            if btype == "tool_use":
                                init_inp = blk.get("input")
                                tool_call_acc[idx] = {
                                    "id": str(blk.get("id") or f"call_{idx + 1}"),
                                    "name": str(blk.get("name") or ""),
                                    "arguments_parts": [],
                                    "arguments_dict": init_inp if isinstance(init_inp, dict) and init_inp else None,
                                }
                            elif btype == "text" and blk.get("text"):
                                txt = str(blk["text"])
                                raw_content_parts.append(txt)
                                for safe_ev in flush_safe_events(txt, final=False):
                                    yield safe_ev
                            elif btype == "thinking" and blk.get("thinking"):
                                t_txt = str(blk["thinking"])
                                raw_thinking_parts.append(t_txt)
                                yield {"type": "thought_delta", "delta": t_txt}
                        elif ev_type == "content_block_delta":
                            idx = int(chunk.get("index", 0) or 0)
                            delta = chunk.get("delta") or {}
                            dtype = delta.get("type")
                            if dtype == "text_delta":
                                txt = str(delta.get("text") or "")
                                if txt:
                                    raw_content_parts.append(txt)
                                    for safe_ev in flush_safe_events(txt, final=False):
                                        yield safe_ev
                            elif dtype == "thinking_delta":
                                t_txt = str(delta.get("thinking") or "")
                                if t_txt:
                                    raw_thinking_parts.append(t_txt)
                                    yield {"type": "thought_delta", "delta": t_txt}
                            elif dtype == "input_json_delta":
                                partial = delta.get("partial_json")
                                if partial is not None:
                                    entry = tool_call_acc.setdefault(
                                        idx,
                                        {"id": f"call_{idx + 1}", "name": "", "arguments_parts": [], "arguments_dict": None},
                                    )
                                    entry["arguments_parts"].append(str(partial))
                        elif ev_type == "message_delta":
                            usage = chunk.get("usage") or {}
                            if isinstance(usage, dict):
                                if "output_tokens" in usage:
                                    final_metrics["eval_count"] = int(usage.get("output_tokens") or 0)
                                if "input_tokens" in usage and not final_metrics["prompt_eval_count"]:
                                    final_metrics["prompt_eval_count"] = int(usage.get("input_tokens") or 0)
                        elif ev_type == "message_stop":
                            break

            for tail_ev in flush_safe_events("", final=True):
                yield tail_ev

            final_metrics["latency_ms"] = (time.time() - start_time) * 1000
            full_raw_content = "".join(raw_content_parts)
            inline_thought, content_no_think = self._extract_think_blocks(full_raw_content)
            full_thought = "".join(raw_thinking_parts).strip()
            if inline_thought:
                full_thought = f"{full_thought}\n{inline_thought}".strip() if full_thought else inline_thought

            assembled_calls: List[Dict[str, Any]] = []
            for idx in sorted(tool_call_acc.keys()):
                entry = tool_call_acc[idx]
                fn_name = str(entry.get("name") or "").strip()
                if not fn_name:
                    continue
                if entry.get("arguments_parts"):
                    parsed_args = self.parse_tool_arguments("".join(entry["arguments_parts"]))
                elif entry.get("arguments_dict") is not None:
                    parsed_args = entry["arguments_dict"]
                else:
                    parsed_args = {}
                assembled_calls.append({
                    "id": str(entry.get("id") or f"call_{len(assembled_calls) + 1}"),
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": parsed_args,
                    },
                })

            if assembled_calls:
                extracted_calls = assembled_calls
                cleaned_content = self._strip_tool_call_tags(content_no_think)
            else:
                extracted_calls, cleaned_content = self._extract_qwen_tool_calls({
                    "content": content_no_think,
                    "tool_calls": [],
                })

            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": cleaned_content,
            }
            if full_thought:
                assistant_msg["thinking"] = full_thought
            if extracted_calls:
                assistant_msg["tool_calls"] = extracted_calls

            yield {
                "type": "message",
                "message": assistant_msg,
                "content": cleaned_content,
                "thinking": full_thought or None,
                "tool_calls": extracted_calls,
                "metrics": final_metrics,
            }
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else str(e)
            code_name = self._cloud_http_error_code(e.code)
            trace_event(
                "llm.error",
                level=logging.ERROR,
                fn="chat_with_tools_stream",
                provider=provider_type.value,
                model=model,
                code=code_name,
                exc=type(e).__name__,
                origin=resolve_origin(e),
                msg=f"HTTP {e.code}: {err_body}",
            )
            yield {
                "type": "error",
                "error_code": code_name,
                "error_message": f"HTTP {e.code}: {err_body}",
                "model_used": model,
            }
        except urllib.error.URLError as e:
            trace_event(
                "llm.error",
                level=logging.ERROR,
                fn="chat_with_tools_stream",
                provider=provider_type.value,
                model=model,
                code="INTENT_PLANNER_UNAVAILABLE",
                exc=type(e).__name__,
                origin=resolve_origin(e),
                msg=str(e),
            )
            yield {
                "type": "error",
                "error_code": "INTENT_PLANNER_UNAVAILABLE",
                "error_message": f"Cloud LLM Service Unavailable: {e}",
                "model_used": model,
            }
        except Exception as e:
            trace_event(
                "llm.error",
                level=logging.ERROR,
                fn="chat_with_tools_stream",
                provider=provider_type.value,
                model=model,
                code="INTENT_PLANNER_UNAVAILABLE",
                exc=type(e).__name__,
                origin=resolve_origin(e),
                msg=str(e),
            )
            yield {
                "type": "error",
                "error_code": "INTENT_PLANNER_UNAVAILABLE",
                "error_message": f"Cloud LLM stream failed: {e}",
                "model_used": model,
            }

    def _build_chat_payload(
        self,
        request: OllamaRequest,
        model: str,
        *,
        stream: bool,
        endpoint_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        messages = self._collect_request_messages(request)
        if endpoint_url:
            messages, _ = self._sanitize_messages_for_remote_endpoint(
                messages,
                endpoint_url,
                model=model,
            )

        num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
        options: Dict[str, Any] = {
            "temperature": request.temperature,
            "top_p": request.top_p,
            "num_ctx": num_ctx,
            "num_predict": request.max_tokens,
            "repeat_penalty": float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.1")),
            "repeat_last_n": int(os.getenv("OLLAMA_REPEAT_LAST_N", "64")),
        }
        num_threads = os.getenv("OLLAMA_NUM_THREADS")
        if num_threads:
            try:
                options["num_thread"] = int(num_threads)
            except ValueError:
                pass

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "60m"),
            "options": options,
            "think": request.think if request.think is not None else False,
        }

        if request.tools:
            # Native function calling gives the model the live ToolSpec schema
            # directly, instead of asking it to imitate a JSON envelope.
            payload["tools"] = request.tools
        if request.response_schema is not None:
            payload["format"] = request.response_schema
        return payload

    def _resolve_request_model(self, explicit_model: Optional[str]) -> Tuple[Optional[str], Optional[OllamaReadinessStatus]]:
        if self._get_active_gateway_provider() is not None:
            readiness = self.verify_ready()
            if not readiness.ready:
                return None, readiness
            chosen = str(explicit_model or "").strip() or readiness.model
            return chosen, None
        ollama_url, _, api_key, adapter = self._resolve_ollama_details()
        err = self._check_ollama_egress_allowed(ollama_url, api_key, adapter)
        if err is not None:
            requested_or_default = str(explicit_model or self._active_model or self.DEFAULT_MODEL)
            return None, OllamaReadinessStatus(
                ready=False,
                ollama_url=ollama_url,
                model=requested_or_default,
                model_available=False,
                error_code=err[0],
                error_message=err[1],
            )
        if explicit_model:
            return explicit_model, None
        if self._active_model:
            return self._active_model, None
        readiness = self.verify_ready()
        if not readiness.ready:
            return None, readiness
        return readiness.model or self.DEFAULT_MODEL, None

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.7
    ) -> Dict[str, Any]:
        """
        Executes a multi-turn chat completion request via active provider.
        """
        readiness = self.verify_ready()
        if not readiness.ready:
            raise RuntimeError(readiness.error_message or "Ollama server is not ready")

        formatted_messages = []
        if system_prompt:
            formatted_messages.append({"role": "system", "content": system_prompt})
        formatted_messages.extend(messages)

        num_predict = int(os.getenv("OLLAMA_CHAT_MAX_TOKENS", "1024"))
        gateway_info = self._get_active_gateway_provider()
        if gateway_info is not None:
            provider_type, adapter = gateway_info
            selected_model = str(model or readiness.model or "").strip()
            url, headers, payload = self._build_cloud_request(
                provider_type,
                adapter,
                selected_model,
                formatted_messages,
                temperature=temperature,
                max_tokens=num_predict,
                stream=False,
                think=False,
            )
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as response:
                res_json = json.loads(response.read().decode("utf-8"))
            raw_content, _, _, _ = self._parse_cloud_nonstream_response(provider_type, res_json)
            return {"content": self._strip_tool_call_tags(raw_content), "raw": res_json}

        selected_model = model or self._active_model or readiness.model or self.DEFAULT_MODEL
        ollama_url, headers, api_key, adapter = self._resolve_ollama_details()
        err = self._check_ollama_egress_allowed(ollama_url, api_key, adapter)
        if err is not None:
            raise RuntimeError(err[1])
        formatted_messages, _ = self._sanitize_messages_for_remote_endpoint(
            formatted_messages,
            ollama_url,
            model=selected_model,
        )
        num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
        payload = {
            "model": selected_model,
            "messages": formatted_messages,
            "stream": False,
            "think": False,
            "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "60m"),
            "options": {
                "temperature": temperature,
                "top_p": 0.9,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            }
        }
        data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{ollama_url}/api/chat",
            data=data_bytes,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as response:
            res_json = json.loads(response.read().decode("utf-8"))
            msg = res_json.get("message", {})
            content = self._strip_tool_call_tags(msg.get("content", ""))
            return {"content": content, "raw": res_json}

    def chat_with_tools_stream(self, request: OllamaRequest) -> Iterator[Dict[str, Any]]:
        """Stream chat tokens and final tool_calls from Ollama /api/chat.

        Never sends `format` when `response_schema is None` so Qwen responds in
        natural prose whenever no tool call is required.
        """
        model, failed_readiness = self._resolve_request_model(request.model)
        if failed_readiness is not None or not model:
            err_code = (failed_readiness.error_code if failed_readiness else None) or "INTENT_PLANNER_UNAVAILABLE"
            err_msg = (failed_readiness.error_message if failed_readiness else None) or "Ollama server is not ready."
            err_model = (failed_readiness.model if failed_readiness else None) or self.DEFAULT_MODEL
            trace_event(
                "llm.error",
                level=logging.ERROR,
                fn="chat_with_tools_stream",
                model=err_model,
                code=err_code,
                origin=resolve_origin(target=self.chat_with_tools_stream),
                msg=err_msg,
            )
            yield {
                "type": "error",
                "error_code": err_code,
                "error_message": err_msg,
                "model_used": err_model,
            }
            return

        gateway_info = self._get_active_gateway_provider()
        if gateway_info is not None:
            provider_type, adapter = gateway_info
            yield from self._stream_cloud_with_tools(provider_type, adapter, model, request)
            return

        ollama_url, headers, api_key, adapter = self._resolve_ollama_details()
        err = self._check_ollama_egress_allowed(ollama_url, api_key, adapter)
        if err is not None:
            yield {
                "type": "error",
                "error_code": err[0],
                "error_message": err[1],
                "model_used": model,
            }
            return

        payload = self._build_chat_payload(request, model, stream=True, endpoint_url=ollama_url)
        url = f"{ollama_url}/api/chat"
        start_time = time.time()
        trace_event(
            "llm.request",
            level=logging.DEBUG,
            fn="chat_with_tools_stream",
            model=model,
            msgs=len(payload.get("messages") or []),
            tools=len(request.tools or []),
            max_tokens=request.max_tokens,
        )

        raw_content_parts: List[str] = []
        raw_thinking_parts: List[str] = []
        raw_tool_calls: List[Dict[str, Any]] = []
        final_metrics: Dict[str, Any] = {
            "prompt_eval_count": 0,
            "eval_count": 0,
            "load_duration_ms": 0.0,
            "prompt_eval_duration_ms": 0.0,
            "eval_duration_ms": 0.0,
            "model_used": model,
        }

        # Suppress <tool_call>...</tool_call> XML blocks and route <think>...</think> into thought_delta events
        _flush_safe_events = self._make_stream_tag_filter()

        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=request.timeout_sec) as response:
                if hasattr(response, "__iter__") and not isinstance(response, (bytes, str)):
                    line_iter = response
                else:
                    line_iter = response.read().splitlines()

                for raw_line in line_iter:
                    if isinstance(raw_line, bytes):
                        line = raw_line.decode("utf-8", errors="replace").strip()
                    else:
                        line = str(raw_line).strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    msg = chunk.get("message") or {}
                    thinking_delta = msg.get("thinking") or ""
                    if thinking_delta:
                        raw_thinking_parts.append(thinking_delta)
                        yield {"type": "thought_delta", "delta": thinking_delta}

                    delta_text = msg.get("content") or ""
                    if delta_text:
                        raw_content_parts.append(delta_text)
                        for safe_ev in _flush_safe_events(delta_text, final=False):
                            yield safe_ev

                    if isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
                        raw_tool_calls.extend(msg["tool_calls"])

                    if chunk.get("done"):
                        final_metrics["prompt_eval_count"] = chunk.get("prompt_eval_count", 0)
                        final_metrics["eval_count"] = chunk.get("eval_count", 0)
                        final_metrics["load_duration_ms"] = float(chunk.get("load_duration", 0) or 0) / 1e6
                        final_metrics["prompt_eval_duration_ms"] = float(chunk.get("prompt_eval_duration", 0) or 0) / 1e6
                        final_metrics["eval_duration_ms"] = float(chunk.get("eval_duration", 0) or 0) / 1e6

            for tail_ev in _flush_safe_events("", final=True):
                yield tail_ev

            final_metrics["latency_ms"] = (time.time() - start_time) * 1000
            full_raw_content = "".join(raw_content_parts)
            inline_thought, content_no_think = self._extract_think_blocks(full_raw_content)
            full_thought = "".join(raw_thinking_parts).strip()
            if inline_thought:
                full_thought = f"{full_thought}\n{inline_thought}".strip() if full_thought else inline_thought

            extracted_calls, cleaned_content = self._extract_qwen_tool_calls({
                "content": content_no_think,
                "tool_calls": raw_tool_calls,
            })
            if (
                not extracted_calls
                and request.tools
                and self._looks_like_broken_tool_output(cleaned_content)
            ):
                repaired_calls, repaired_answer = self._repair_tool_json(
                    model=model,
                    messages=payload["messages"],
                    tools=request.tools,
                    broken_content=cleaned_content,
                    timeout_sec=request.timeout_sec,
                )
                if repaired_calls:
                    extracted_calls = repaired_calls
                    cleaned_content = repaired_answer
                    final_metrics["tool_json_repair_used"] = True
                    trace_event(
                        "llm.json_repair",
                        level=logging.WARNING,
                        fn="chat_with_tools_stream",
                        model=model,
                        origin=resolve_origin(target=self._repair_tool_json),
                        repaired_calls=len(repaired_calls),
                    )
                elif repaired_answer:
                    cleaned_content = repaired_answer
                    final_metrics["tool_json_repair_used"] = True
                    trace_event(
                        "llm.json_repair",
                        level=logging.WARNING,
                        fn="chat_with_tools_stream",
                        model=model,
                        origin=resolve_origin(target=self._repair_tool_json),
                        repaired_calls=0,
                    )
            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": cleaned_content,
            }
            if full_thought:
                assistant_msg["thinking"] = full_thought
            if extracted_calls:
                assistant_msg["tool_calls"] = extracted_calls

            yield {
                "type": "message",
                "message": assistant_msg,
                "content": cleaned_content,
                "thinking": full_thought or None,
                "tool_calls": extracted_calls,
                "metrics": final_metrics,
            }
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else str(e)
            code_name = "OLLAMA_MODEL_NOT_FOUND" if e.code == 404 else "OLLAMA_INVALID_RESPONSE"
            trace_event(
                "llm.error",
                level=logging.ERROR,
                fn="chat_with_tools_stream",
                model=model,
                code=code_name,
                exc=type(e).__name__,
                origin=resolve_origin(e),
                msg=f"HTTP {e.code}: {err_body}",
            )
            yield {
                "type": "error",
                "error_code": code_name,
                "error_message": f"HTTP {e.code}: {err_body}",
                "model_used": model,
            }
        except urllib.error.URLError as e:
            trace_event(
                "llm.error",
                level=logging.ERROR,
                fn="chat_with_tools_stream",
                model=model,
                code="INTENT_PLANNER_UNAVAILABLE",
                exc=type(e).__name__,
                origin=resolve_origin(e),
                msg=str(e),
            )
            yield {
                "type": "error",
                "error_code": "INTENT_PLANNER_UNAVAILABLE",
                "error_message": f"Ollama Service Unavailable: {e}",
                "model_used": model,
            }
        except Exception as e:
            trace_event(
                "llm.error",
                level=logging.ERROR,
                fn="chat_with_tools_stream",
                model=model,
                code="INTENT_PLANNER_UNAVAILABLE",
                exc=type(e).__name__,
                origin=resolve_origin(e),
                msg=str(e),
            )
            yield {
                "type": "error",
                "error_code": "INTENT_PLANNER_UNAVAILABLE",
                "error_message": f"Ollama stream failed: {e}",
                "model_used": model,
            }

    def chat_with_tools(self, request: OllamaRequest) -> OllamaResponse:
        """Non-streaming chat with native Qwen tool calling and optional natural prose response."""
        model, failed_readiness = self._resolve_request_model(request.model)
        if failed_readiness is not None or not model:
            err_code = (failed_readiness.error_code if failed_readiness else None) or "INTENT_PLANNER_UNAVAILABLE"
            err_msg = (failed_readiness.error_message if failed_readiness else None) or "Ollama server is not ready."
            err_model = (failed_readiness.model if failed_readiness else None) or self.DEFAULT_MODEL
            trace_event(
                "llm.error",
                level=logging.ERROR,
                fn="chat_with_tools",
                model=err_model,
                code=err_code,
                origin=resolve_origin(target=self.chat_with_tools),
                msg=err_msg,
            )
            return OllamaResponse(
                success=False,
                latency_ms=0.0,
                model_used=err_model,
                error_code=err_code,
                error_message=err_msg,
            )

        gateway_info = self._get_active_gateway_provider()
        if gateway_info is not None:
            provider_type, adapter = gateway_info
            messages = self._collect_request_messages(request)
            url, headers, payload = self._build_cloud_request(
                provider_type,
                adapter,
                model,
                messages,
                tools=request.tools,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=False,
                response_schema=request.response_schema,
                think=request.think,
            )
            max_attempts = 2
            last_error = None
            trace_event(
                "llm.request",
                level=logging.DEBUG,
                fn="chat_with_tools",
                provider=provider_type.value,
                model=model,
                msgs=len(messages),
                tools=len(request.tools or []),
                max_tokens=request.max_tokens,
            )
            for attempt in range(1, max_attempts + 1):
                start_time = time.time()
                try:
                    req = urllib.request.Request(
                        url,
                        data=json.dumps(payload).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=request.timeout_sec) as response:
                        latency_ms = (time.time() - start_time) * 1000
                        data = json.loads(response.read().decode("utf-8"))
                    raw_content, raw_calls, prompt_tok, eval_tok = self._parse_cloud_nonstream_response(
                        provider_type, data
                    )
                    extracted_calls, cleaned_content = self._extract_qwen_tool_calls({
                        "content": raw_content,
                        "tool_calls": raw_calls,
                    })
                    return OllamaResponse(
                        success=True,
                        content=cleaned_content,
                        parsed_json=None,
                        latency_ms=latency_ms,
                        prompt_eval_count=prompt_tok,
                        eval_count=eval_tok,
                        model_used=model,
                        tool_calls=extracted_calls,
                    )
                except urllib.error.HTTPError as e:
                    err_body = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else str(e)
                    code_name = self._cloud_http_error_code(e.code)
                    trace_event(
                        "llm.error",
                        level=logging.ERROR,
                        fn="chat_with_tools",
                        provider=provider_type.value,
                        model=model,
                        code=code_name,
                        exc=type(e).__name__,
                        origin=resolve_origin(e),
                        msg=f"HTTP {e.code}: {err_body}",
                    )
                    return OllamaResponse(
                        success=False,
                        latency_ms=(time.time() - start_time) * 1000,
                        model_used=model,
                        error_code=code_name,
                        error_message=f"HTTP {e.code}: {err_body}",
                    )
                except urllib.error.URLError as e:
                    last_error = f"URLError on attempt #{attempt}: {str(e)}"
                    trace_event(
                        "llm.error",
                        level=logging.ERROR,
                        fn="chat_with_tools",
                        provider=provider_type.value,
                        model=model,
                        attempt=attempt,
                        exc=type(e).__name__,
                        origin=resolve_origin(e),
                        msg=str(e),
                    )
                    if attempt < max_attempts:
                        time.sleep(0.5)
                except Exception as e:
                    last_error = f"Unexpected error on attempt #{attempt}: {str(e)}"
                    trace_event(
                        "llm.error",
                        level=logging.ERROR,
                        fn="chat_with_tools",
                        provider=provider_type.value,
                        model=model,
                        attempt=attempt,
                        exc=type(e).__name__,
                        origin=resolve_origin(e),
                        msg=str(e),
                    )
                    if attempt < max_attempts:
                        time.sleep(0.5)
            return OllamaResponse(
                success=False,
                latency_ms=0.0,
                model_used=model,
                error_code="INTENT_PLANNER_UNAVAILABLE",
                error_message=f"Cloud LLM Service Unavailable after {max_attempts} attempts. Detail: {last_error}",
            )

        ollama_url, headers, api_key, adapter = self._resolve_ollama_details()
        err = self._check_ollama_egress_allowed(ollama_url, api_key, adapter)
        if err is not None:
            return OllamaResponse(
                success=False,
                latency_ms=0.0,
                model_used=model,
                error_code=err[0],
                error_message=err[1],
            )

        payload = self._build_chat_payload(request, model, stream=False, endpoint_url=ollama_url)
        url = f"{ollama_url}/api/chat"
        max_attempts = 2
        last_error = None
        trace_event(
            "llm.request",
            level=logging.DEBUG,
            fn="chat_with_tools",
            model=model,
            msgs=len(payload.get("messages") or []),
            tools=len(request.tools or []),
            max_tokens=request.max_tokens,
        )

        for attempt in range(1, max_attempts + 1):
            start_time = time.time()
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=request.timeout_sec) as response:
                    latency_ms = (time.time() - start_time) * 1000
                    data = json.loads(response.read().decode("utf-8"))
                    message = data.get("message", {})
                    extracted_calls, cleaned_content = self._extract_qwen_tool_calls(message)
                    if (
                        not extracted_calls
                        and request.tools
                        and self._looks_like_broken_tool_output(cleaned_content)
                    ):
                        repaired_calls, repaired_answer = self._repair_tool_json(
                            model=model,
                            messages=payload["messages"],
                            tools=request.tools,
                            broken_content=cleaned_content,
                            timeout_sec=request.timeout_sec,
                        )
                        if repaired_calls:
                            extracted_calls = repaired_calls
                            cleaned_content = repaired_answer
                            trace_event(
                                "llm.json_repair",
                                level=logging.WARNING,
                                fn="chat_with_tools",
                                model=model,
                                origin=resolve_origin(target=self._repair_tool_json),
                                repaired_calls=len(repaired_calls),
                            )
                        elif repaired_answer:
                            cleaned_content = repaired_answer
                            trace_event(
                                "llm.json_repair",
                                level=logging.WARNING,
                                fn="chat_with_tools",
                                model=model,
                                origin=resolve_origin(target=self._repair_tool_json),
                                repaired_calls=0,
                            )
                    return OllamaResponse(
                        success=True,
                        content=cleaned_content,
                        parsed_json=None,
                        latency_ms=latency_ms,
                        prompt_eval_count=data.get("prompt_eval_count", 0),
                        eval_count=data.get("eval_count", 0),
                        load_duration_ms=float(data.get("load_duration", 0) or 0) / 1e6,
                        prompt_eval_duration_ms=float(data.get("prompt_eval_duration", 0) or 0) / 1e6,
                        eval_duration_ms=float(data.get("eval_duration", 0) or 0) / 1e6,
                        model_used=model,
                        tool_calls=extracted_calls,
                    )
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else str(e)
                code_name = "OLLAMA_MODEL_NOT_FOUND" if e.code == 404 else "OLLAMA_INVALID_RESPONSE"
                trace_event(
                    "llm.error",
                    level=logging.ERROR,
                    fn="chat_with_tools",
                    model=model,
                    code=code_name,
                    exc=type(e).__name__,
                    origin=resolve_origin(e),
                    msg=f"HTTP {e.code}: {err_body}",
                )
                return OllamaResponse(
                    success=False,
                    latency_ms=(time.time() - start_time) * 1000,
                    model_used=model,
                    error_code=code_name,
                    error_message=f"HTTP {e.code}: {err_body}",
                )
            except urllib.error.URLError as e:
                last_error = f"URLError on attempt #{attempt}: {str(e)}"
                trace_event(
                    "llm.error",
                    level=logging.ERROR,
                    fn="chat_with_tools",
                    model=model,
                    attempt=attempt,
                    exc=type(e).__name__,
                    origin=resolve_origin(e),
                    msg=str(e),
                )
                if attempt < max_attempts:
                    time.sleep(0.5)
            except Exception as e:
                last_error = f"Unexpected error on attempt #{attempt}: {str(e)}"
                trace_event(
                    "llm.error",
                    level=logging.ERROR,
                    fn="chat_with_tools",
                    model=model,
                    attempt=attempt,
                    exc=type(e).__name__,
                    origin=resolve_origin(e),
                    msg=str(e),
                )
                if attempt < max_attempts:
                    time.sleep(0.5)

        return OllamaResponse(
            success=False,
            latency_ms=0.0,
            model_used=model,
            error_code="INTENT_PLANNER_UNAVAILABLE",
            error_message=f"Ollama Service Unavailable after {max_attempts} attempts. Detail: {last_error}",
        )

    def embed_texts(
        self,
        texts: List[str],
        model: str,
        timeout_sec: float = 15.0,
    ) -> Optional[List[List[float]]]:
        """Embed a small batch for semantic capability retrieval.

        Retrieval is deliberately separate from query execution: a failed
        embedding request yields ``None`` so the caller can use its explicitly
        configured lexical retriever and still fail closed at planning time.
        """
        if not texts:
            return []
        ollama_url, headers, api_key, adapter = self._resolve_ollama_details()
        err = self._check_ollama_egress_allowed(ollama_url, api_key, adapter)
        if err is not None:
            logger.warning("OLLAMA_EMBEDDING_BLOCKED | Model: %s | Code: %s", model, err[0])
            return None
        safe_texts = texts
        if not self._is_local_endpoint(ollama_url):
            sanitized_msgs, _ = self._sanitize_messages_for_remote_endpoint(
                [{"role": "user", "content": t} for t in texts],
                ollama_url,
                model=model,
            )
            safe_texts = [str(m.get("content") or "") for m in sanitized_msgs]
        payload = {"model": model, "input": safe_texts}
        try:
            req = urllib.request.Request(
                f"{ollama_url}/api/embed",
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as response:
                embeddings = json.loads(response.read().decode("utf-8")).get("embeddings")
            if (
                isinstance(embeddings, list)
                and len(embeddings) == len(texts)
                and all(isinstance(vector, list) and vector for vector in embeddings)
            ):
                return embeddings
            logger.warning("OLLAMA_EMBEDDING_INVALID_RESPONSE | Model: %s", model)
        except Exception as exc:
            logger.warning("OLLAMA_EMBEDDING_UNAVAILABLE | Model: %s | Error: %s", model, exc)
        return None

    def structured_request(self, request: OllamaRequest) -> OllamaResponse:
        """
        Makes a request to the active provider, requesting structured JSON output if a schema is provided.
        Includes bounded retry (max 2 attempts) ONLY for transient communication failures.
        Retry is NOT a fallback (it never swaps providers).
        """
        gateway_info = self._get_active_gateway_provider()
        if gateway_info is not None:
            provider_type, adapter = gateway_info
            model, failed_readiness = self._resolve_request_model(request.model)
            if failed_readiness is not None or not model:
                err_code = (failed_readiness.error_code if failed_readiness else None) or "INTENT_PLANNER_UNAVAILABLE"
                err_msg = (failed_readiness.error_message if failed_readiness else None) or "Provider is not ready."
                err_model = (failed_readiness.model if failed_readiness else None) or self.DEFAULT_MODEL
                trace_event(
                    "llm.error",
                    level=logging.ERROR,
                    fn="structured_request",
                    provider=provider_type.value,
                    model=err_model,
                    code=err_code,
                    origin=resolve_origin(target=self.structured_request),
                    msg=err_msg,
                )
                return OllamaResponse(
                    success=False,
                    latency_ms=0.0,
                    model_used=err_model,
                    error_code=err_code,
                    error_message=err_msg,
                )
            messages = self._collect_request_messages(request)
            url, headers, payload = self._build_cloud_request(
                provider_type,
                adapter,
                model,
                messages,
                tools=request.tools,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=False,
                response_schema=request.response_schema,
                think=request.think,
            )
            extract_structured_tool = isinstance(request.response_schema, dict) and not request.tools
        else:
            ollama_url, headers, api_key, adapter = self._resolve_ollama_details()
            err = self._check_ollama_egress_allowed(ollama_url, api_key, adapter)
            if err is not None:
                err_model = request.model or self._active_model or self.DEFAULT_MODEL
                return OllamaResponse(
                    success=False,
                    latency_ms=0.0,
                    model_used=err_model,
                    error_code=err[0],
                    error_message=err[1],
                )
            if not self._active_model:
                self.verify_ready()
            model = request.model or self._active_model or self.get_active_model() or self.DEFAULT_MODEL
            url = f"{ollama_url}/api/chat"
            payload = self._build_chat_payload(request, model, stream=False, endpoint_url=ollama_url)
            extract_structured_tool = False

        max_attempts = 2
        last_error = None
        trace_event(
            "llm.request",
            level=logging.DEBUG,
            fn="structured_request",
            model=model,
            msgs=len(payload.get("messages") or []),
            has_schema=bool(request.response_schema),
            max_tokens=request.max_tokens,
        )

        for attempt in range(1, max_attempts + 1):
            start_time = time.time()
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=request.timeout_sec) as response:
                    latency_ms = (time.time() - start_time) * 1000
                    data = json.loads(response.read().decode("utf-8"))

                    if gateway_info is not None:
                        provider_type, _ = gateway_info
                        raw_content, raw_tool_calls, prompt_eval_count, eval_count = (
                            self._parse_cloud_nonstream_response(
                                provider_type,
                                data,
                                extract_structured_tool=extract_structured_tool,
                            )
                        )
                        extracted_calls, content = self._extract_qwen_tool_calls({
                            "content": raw_content,
                            "tool_calls": raw_tool_calls,
                        })
                        load_duration_ms = 0.0
                        prompt_eval_duration_ms = 0.0
                        eval_duration_ms = 0.0
                    else:
                        message = data.get("message", {})
                        extracted_calls, cleaned_content = self._extract_qwen_tool_calls(message)
                        content = cleaned_content
                        prompt_eval_count = data.get("prompt_eval_count", 0)
                        eval_count = data.get("eval_count", 0)
                        load_duration_ms = float(data.get("load_duration", 0) or 0) / 1e6
                        prompt_eval_duration_ms = float(data.get("prompt_eval_duration", 0) or 0) / 1e6
                        eval_duration_ms = float(data.get("eval_duration", 0) or 0) / 1e6
                        raw_tool_calls = message.get("tool_calls") or []
                    parsed_json = None
                    if extracted_calls:
                        commands = []
                        for call in extracted_calls:
                            function = call.get("function", {}) if isinstance(call, dict) else {}
                            name = function.get("name")
                            arguments = function.get("arguments", {})
                            if name:
                                commands.append({"tool": name, "arguments": arguments})
                        if commands:
                            parsed_json = {"commands": commands}
                            # Preserve a durable audit payload even when native
                            # tool calling returns an empty content field.
                            content = content or json.dumps(parsed_json)
                    # Native tool calls are the API's structured contract and
                    # must take precedence over any accompanying prose.  Some
                    # local models emit a valid tool_calls array *and* a short
                    # textual explanation; reparsing that text used to erase
                    # the already-valid command and left the planner with no
                    # tool name.
                    if content and parsed_json is None:
                        cleaned = content.strip()
                        if "```" in cleaned:
                            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
                            cleaned = re.sub(r"\s*```$", "", cleaned).strip()
                        cleaned_no_comments = re.sub(r'//.*', '', cleaned)
                        try:
                            parsed_json = json.loads(cleaned_no_comments)
                        except Exception:
                            try:
                                parsed_json = json.loads(cleaned)
                            except Exception:
                                match = re.search(r"\{.*\}", cleaned_no_comments, re.DOTALL)
                                if match:
                                    try:
                                        parsed_json = json.loads(match.group(0))
                                    except Exception:
                                        parsed_json = None

                                if not parsed_json:
                                    # Strip Gemma token delimiters e.g. <|"|> or <|...|>
                                    cleaned_tokens = re.sub(r'<\|[^>]*\|>', '', cleaned).strip()
                                    fn_match = re.match(r'([a-zA-Z0-9_]+)\s*(\{.*\})', cleaned_tokens, re.DOTALL)
                                    if fn_match:
                                        tool_name = fn_match.group(1)
                                        raw_args = fn_match.group(2)
                                        try:
                                            # Fix unquoted keys if any
                                            fixed_args = re.sub(r'([a-zA-Z0-9_]+)\s*:', r'"\1":', raw_args)
                                            args_dict = json.loads(fixed_args)
                                            parsed_json = {"tool": tool_name, "arguments": args_dict}
                                        except Exception:
                                            pass

                    trace_event(
                        "llm.structured",
                        level=logging.DEBUG,
                        model=model,
                        latency_ms=round(latency_ms, 2),
                        ok=(parsed_json is not None),
                        in_tok=prompt_eval_count,
                        out_tok=eval_count,
                    )
                    return OllamaResponse(
                        success=True,
                        content=content,
                        parsed_json=parsed_json,
                        latency_ms=latency_ms,
                        prompt_eval_count=prompt_eval_count,
                        eval_count=eval_count,
                        load_duration_ms=load_duration_ms,
                        prompt_eval_duration_ms=prompt_eval_duration_ms,
                        eval_duration_ms=eval_duration_ms,
                        model_used=model,
                        tool_calls=raw_tool_calls or extracted_calls,
                    )
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8") if hasattr(e, 'read') else str(e)
                logger.error(f"OLLAMA_HTTP_ERROR | Code: {e.code} | Body: {err_body}")
                code_name = (
                    self._cloud_http_error_code(e.code)
                    if gateway_info is not None
                    else ("OLLAMA_MODEL_NOT_FOUND" if e.code == 404 else "OLLAMA_INVALID_RESPONSE")
                )
                trace_event(
                    "llm.error",
                    level=logging.ERROR,
                    fn="structured_request",
                    model=model,
                    code=code_name,
                    exc=type(e).__name__,
                    origin=resolve_origin(e),
                    msg=f"HTTP {e.code}: {err_body}",
                )
                return OllamaResponse(
                    success=False,
                    latency_ms=(time.time() - start_time) * 1000,
                    model_used=model,
                    error_code=code_name,
                    error_message=f"HTTP {e.code}: {err_body}"
                )
            except urllib.error.URLError as e:
                last_error = f"URLError on attempt #{attempt}: {str(e)}"
                logger.warning(f"OLLAMA_TRANSIENT_RETRY | Attempt #{attempt}/{max_attempts} failed: {e}")
                trace_event(
                    "llm.error",
                    level=logging.ERROR,
                    fn="structured_request",
                    model=model,
                    attempt=attempt,
                    exc=type(e).__name__,
                    origin=resolve_origin(e),
                    msg=str(e),
                )
                if attempt < max_attempts:
                    time.sleep(0.5)
            except Exception as e:
                last_error = f"Unexpected error on attempt #{attempt}: {str(e)}"
                logger.warning(f"OLLAMA_TRANSIENT_RETRY | Attempt #{attempt}/{max_attempts} failed: {e}")
                trace_event(
                    "llm.error",
                    level=logging.ERROR,
                    fn="structured_request",
                    model=model,
                    attempt=attempt,
                    exc=type(e).__name__,
                    origin=resolve_origin(e),
                    msg=str(e),
                )
                if attempt < max_attempts:
                    time.sleep(0.5)

        return OllamaResponse(
            success=False,
            latency_ms=0.0,
            model_used=model,
            error_code="INTENT_PLANNER_UNAVAILABLE",
            error_message=f"Ollama Service Unavailable after {max_attempts} attempts. Detail: {last_error}"
        )

    def generate_intent(self, user_query: str, dataset_context: dict, conversation_history: list) -> OllamaResponse:
        """
        Generates a structured user intent based on the query and dataset context.
        """
        system_prompt = (
            "You are the Intent Analysis engine for DataPilot OS. "
            "Your job is to analyze the user query and dataset context to produce a structured intent. "
            "You must map user queries precisely to the provided dataset context."
        )
        
        prompt = (
            f"User Query: {user_query}\n"
            f"Dataset Context: {json.dumps(dataset_context)}\n"
            f"Conversation History: {json.dumps(conversation_history)}"
        )
        
        schema = {
            "type": "object",
            "properties": {
                "objective": {"type": "string"},
                "analysis_type": {"type": "string"},
                "metrics": {"type": "array", "items": {"type": "string"}},
                "dimensions": {"type": "array", "items": {"type": "string"}},
                "time_dimension": {"type": ["string", "null"]},
                "operations": {"type": "array", "items": {"type": "string"}},
                "visualizations": {"type": "array", "items": {"type": "string"}},
                "requires_clarification": {"type": "boolean"},
                "clarification_questions": {"type": "array", "items": {"type": "string"}},
                "intent_complete": {"type": "boolean"},
                "ambiguities": {"type": "array", "items": {"type": "string"}},
                "assumptions": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["objective", "analysis_type", "operations", "requires_clarification", "intent_complete"]
        }
        
        req = OllamaRequest(
            prompt=prompt,
            system_prompt=system_prompt,
            response_schema=schema,
            temperature=0.1
        )
        return self.structured_request(req)

    def generate_code(self, plan: dict, dataset_context: dict, code_requirements: dict) -> OllamaResponse:
        """
        [DEPRECATED] DataPilot DS Engine owns all code generation deterministically.
        Ollama is strictly restricted to Intent extraction ('WHAT' only).
        """
        return OllamaResponse(
            success=False,
            latency_ms=0.0,
            model_used=self.get_active_model() or self.DEFAULT_MODEL,
            error_code="CODE_GENERATION_DEPRECATED",
            error_message="Raw LLM code generation is deprecated. All executable Python code is compiled deterministically by DataPilot DS Engine capability drivers."
        )

    def analyze_error(self, code: str, error_message: str, dataset_context: dict) -> OllamaResponse:
        """
        Analyzes a runtime execution error and returns structured diagnostic root cause.
        Does NOT generate raw Python code (DataPilot DS Engine owns code repair).
        """
        system_prompt = (
            "You are a Data Science Diagnostic Analyst for DataPilot OS. Analyze the failed execution and error message, "
            "and output a structured JSON diagnostic summary explaining the root cause."
        )
        
        prompt = (
            f"Failed Execution Context:\n{code[:500]}\n\n"
            f"Error Message:\n{error_message}\n\n"
            f"Dataset Context: {json.dumps(dataset_context)}"
        )
        
        schema = {
            "type": "object",
            "properties": {
                "root_cause": {"type": "string"},
                "error_category": {"type": "string"},
                "suggested_repair_action": {"type": "string"},
                "explanation": {"type": "string"}
            },
            "required": ["root_cause", "error_category", "suggested_repair_action", "explanation"]
        }
        
        req = OllamaRequest(
            prompt=prompt,
            system_prompt=system_prompt,
            response_schema=schema,
            temperature=0.1
        )
        return self.structured_request(req)

    def generate_insight(self, validated_results: dict, user_query: str) -> OllamaResponse:
        """
        Summarizes validated execution results into natural language insights.
        """
        system_prompt = (
            "Generate insight from validated data analysis results. Every numerical claim must "
            "reference the provided data. Do NOT invent values."
        )
        
        prompt = (
            f"User Query: {user_query}\n"
            f"Validated Results: {json.dumps(validated_results)}"
        )
        
        schema = {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "key_findings": {"type": "array", "items": {"type": "string"}},
                "drivers": {"type": "array", "items": {"type": "string"}},
                "anomalies": {"type": "array", "items": {"type": "string"}},
                "limitations": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]}
            },
            "required": ["summary", "key_findings", "confidence"]
        }
        
        req = OllamaRequest(
            prompt=prompt,
            system_prompt=system_prompt,
            response_schema=schema,
            temperature=0.2
        )
        return self.structured_request(req)

ollama_service = OllamaService()
