"""Standalone OpenAI-compatible FastAPI inference server for Qwen3-8B."""

from __future__ import annotations

import asyncio
import hmac
import os
import re
import time
import uuid
from collections.abc import Mapping
from contextlib import asynccontextmanager, nullcontext
from typing import Any, Dict, List, Optional, Tuple, Union

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

_THINK_CLOSED_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>(.*)$", re.IGNORECASE | re.DOTALL)


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _parse_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = int(raw.strip())
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _get_model_id() -> str:
    return (os.getenv("QWEN_MODEL_ID") or "").strip() or "Qwen/Qwen3-8B"


def _strip_thinking(text: str) -> Tuple[str, str]:
    """Strip <think>...</think> (and unclosed trailing <think>) blocks from output."""
    thoughts: List[str] = [m.strip() for m in _THINK_CLOSED_RE.findall(text) if m.strip()]
    cleaned = _THINK_CLOSED_RE.sub("", text)

    open_match = _THINK_OPEN_RE.search(cleaned)
    if open_match:
        tail = open_match.group(1).strip()
        if tail:
            thoughts.append(tail)
        cleaned = _THINK_OPEN_RE.sub("", cleaned)

    return cleaned.strip(), "\n\n".join(thoughts)


def _get_gpu_status() -> Tuple[bool, int, List[Dict[str, Any]]]:
    try:
        import torch
    except ImportError:
        return False, 0, []

    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        return False, 0, []

    count = int(cuda.device_count())
    gpus: List[Dict[str, Any]] = []
    for idx in range(count):
        info: Dict[str, Any] = {
            "index": idx,
            "name": str(cuda.get_device_name(idx)),
        }
        if hasattr(cuda, "get_device_properties"):
            props = cuda.get_device_properties(idx)
            if hasattr(props, "total_memory"):
                info["memory_total_mb"] = round(props.total_memory / (1024 * 1024), 1)
        if hasattr(cuda, "memory_allocated"):
            info["memory_allocated_mb"] = round(cuda.memory_allocated(idx) / (1024 * 1024), 1)
        gpus.append(info)
    return True, count, gpus


def _load_model_and_tokenizer(model_id: str, load_in_4bit: bool) -> Tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cuda = getattr(torch, "cuda", None)
    has_cuda = bool(cuda is not None and cuda.is_available())
    use_bf16 = bool(
        has_cuda
        and hasattr(cuda, "get_device_capability")
        and cuda.get_device_capability(0)[0] >= 8
    )

    compute_dtype = (torch.bfloat16 if use_bf16 else torch.float16) if has_cuda else torch.float32
    model_kwargs: Dict[str, Any] = {
        "device_map": "balanced" if has_cuda else "auto",
        "low_cpu_mem_usage": True,
        "torch_dtype": compute_dtype,
    }
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if hasattr(model, "eval"):
        model.eval()
    return model, tokenizer


def _normalize_messages(messages: List["ChatMessage"]) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    for msg in messages:
        if msg.content is None:
            text = ""
        elif isinstance(msg.content, str):
            text = msg.content
        else:
            parts: List[str] = []
            for block in msg.content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
            text = "".join(parts)
        normalized.append({"role": msg.role, "content": text})
    return normalized


def _generate_sync(
    model: Any,
    tokenizer: Any,
    messages: List[Dict[str, str]],
    *,
    temperature: float,
    max_new_tokens: int,
    enable_thinking: bool,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, int, int]:
    template_kwargs: Dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_tensors": "pt",
    }
    optional_kwargs: Dict[str, Any] = {"enable_thinking": enable_thinking}
    if tools:
        optional_kwargs["tools"] = tools

    while True:
        try:
            model_inputs = tokenizer.apply_chat_template(
                messages,
                **optional_kwargs,
                **template_kwargs,
            )
            break
        except TypeError as exc:
            err_msg = str(exc)
            matched_keys = [key for key in optional_kwargs if key in err_msg]
            if matched_keys:
                for key in matched_keys:
                    optional_kwargs.pop(key, None)
                continue
            if optional_kwargs and "unexpected keyword" in err_msg:
                optional_kwargs.popitem()
                continue
            raise

    if isinstance(model_inputs, Mapping) or (hasattr(model_inputs, "get") and "input_ids" in model_inputs):
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs.get("attention_mask")
    else:
        input_ids = model_inputs
        attention_mask = None

    target_device = getattr(model, "device", None)
    if target_device is not None and hasattr(input_ids, "to"):
        input_ids = input_ids.to(target_device)
        if attention_mask is not None and hasattr(attention_mask, "to"):
            attention_mask = attention_mask.to(target_device)

    prompt_tokens = int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else len(input_ids[0])

    gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if attention_mask is not None:
        gen_kwargs["attention_mask"] = attention_mask
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is not None:
        gen_kwargs["pad_token_id"] = pad_token_id
    if temperature <= 0.0:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temperature)

    try:
        import torch

        infer_ctx = torch.inference_mode() if hasattr(torch, "inference_mode") else nullcontext()
    except ImportError:
        infer_ctx = nullcontext()

    with infer_ctx:
        generated = model.generate(input_ids=input_ids, **gen_kwargs)

    output_ids = generated[0][prompt_tokens:]
    completion_tokens = int(len(output_ids))
    raw_text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return raw_text, prompt_tokens, completion_tokens


class ChatMessage(BaseModel):
    role: str = Field(..., min_length=1)
    content: Optional[Union[str, List[Union[str, Dict[str, Any]]]]] = ""

    @field_validator("role")
    @classmethod
    def _strip_role(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("role must not be blank")
        return cleaned


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage] = Field(..., min_length=1)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    enable_thinking: Optional[bool] = None
    tools: Optional[List[Dict[str, Any]]] = None
    response_format: Optional[Dict[str, Any]] = None


def verify_api_key(request: Request) -> None:
    expected_key = os.getenv("INFERENCE_API_KEY", "").strip()
    if not expected_key:
        return
    auth_header = request.headers.get("Authorization", "")
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip() or not hmac.compare_digest(token.strip(), expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    model_id = _get_model_id()
    load_in_4bit = _parse_bool_env("QWEN_LOAD_IN_4BIT", True)
    enable_thinking = _parse_bool_env("QWEN_ENABLE_THINKING", True)
    max_new_tokens = _parse_int_env("QWEN_MAX_NEW_TOKENS", 1024, minimum=1)

    model, tokenizer = _load_model_and_tokenizer(model_id, load_in_4bit)
    fastapi_app.state.model = model
    fastapi_app.state.tokenizer = tokenizer
    fastapi_app.state.model_id = model_id
    fastapi_app.state.load_in_4bit = load_in_4bit
    fastapi_app.state.enable_thinking = enable_thinking
    fastapi_app.state.max_new_tokens = max_new_tokens
    fastapi_app.state.gpu_lock = asyncio.Lock()

    try:
        yield
    finally:
        fastapi_app.state.model = None
        fastapi_app.state.tokenizer = None
        try:
            import torch

            cuda = getattr(torch, "cuda", None)
            if cuda is not None and cuda.is_available() and hasattr(cuda, "empty_cache"):
                cuda.empty_cache()
        except ImportError:
            pass


app = FastAPI(title="DataPilot Remote Qwen3-8B Inference Server", lifespan=lifespan)
v1_router = APIRouter(prefix="/v1", dependencies=[Depends(verify_api_key)])


@app.get("/health")
def health(request: Request):
    state = request.app.state
    loaded = getattr(state, "model", None) is not None and getattr(state, "tokenizer", None) is not None
    cuda_available, gpu_count, gpus = _get_gpu_status()
    payload = {
        "status": "ok" if loaded else "unavailable",
        "model": getattr(state, "model_id", None) or _get_model_id(),
        "cuda_available": cuda_available,
        "gpu_count": gpu_count,
        "gpus": gpus,
        "enable_thinking": getattr(state, "enable_thinking", _parse_bool_env("QWEN_ENABLE_THINKING", True)),
    }
    if not loaded:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload)
    return payload


@v1_router.get("/models")
def list_models(request: Request):
    model_id = getattr(request.app.state, "model_id", None) or _get_model_id()
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "qwen",
            }
        ],
    }


@v1_router.post("/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    state = request.app.state
    model = getattr(state, "model", None)
    tokenizer = getattr(state, "tokenizer", None)
    if model is None or tokenizer is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model is not loaded")

    model_id = getattr(state, "model_id", None) or _get_model_id()
    default_thinking = getattr(state, "enable_thinking", _parse_bool_env("QWEN_ENABLE_THINKING", True))
    use_thinking = default_thinking if req.enable_thinking is None else req.enable_thinking
    max_new_tokens = req.max_tokens if req.max_tokens is not None else getattr(state, "max_new_tokens", 1024)
    temperature = req.temperature if req.temperature is not None else (0.6 if use_thinking else 0.7)
    normalized_messages = _normalize_messages(req.messages)

    gpu_lock = getattr(state, "gpu_lock", None)
    if gpu_lock is None:
        gpu_lock = asyncio.Lock()
        state.gpu_lock = gpu_lock

    async with gpu_lock:
        raw_text, prompt_tokens, completion_tokens = await asyncio.to_thread(
            _generate_sync,
            model,
            tokenizer,
            normalized_messages,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            enable_thinking=use_thinking,
            tools=req.tools,
        )

    clean_content, reasoning_content = _strip_thinking(raw_text)
    message: Dict[str, Any] = {
        "role": "assistant",
        "content": clean_content,
    }
    if reasoning_content:
        message["reasoning_content"] = reasoning_content

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "length" if completion_tokens >= max_new_tokens else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


app.include_router(v1_router)


if __name__ == "__main__":
    import uvicorn

    host = (os.getenv("HOST") or "").strip() or "0.0.0.0"
    port = _parse_int_env("PORT", 8000, minimum=1)
    uvicorn.run(app, host=host, port=port)
