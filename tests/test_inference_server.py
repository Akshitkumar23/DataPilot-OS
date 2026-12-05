import asyncio
import json
import sys
import threading
import time
import types

import httpx
import pytest
from fastapi.testclient import TestClient

from inference_server import qwen_server


class _FakeTensor:
    def __init__(self, rows):
        self._rows = [list(r) for r in rows]
        self.device_history = []

    @property
    def shape(self):
        return (len(self._rows), len(self._rows[0]) if self._rows else 0)

    def to(self, device):
        self.device_history.append(device)
        return self

    def __getitem__(self, idx):
        return self._rows[idx]

    def __len__(self):
        return len(self._rows)


class _StubTokenizer:
    def __init__(
        self,
        decoded_text: str = "Hello!",
        *,
        support_enable_thinking: bool = True,
        support_tools: bool = True,
        return_dict: bool = False,
        raise_other_type_error: bool = False,
    ):
        self.decoded_text = decoded_text
        self.support_enable_thinking = support_enable_thinking
        self.support_tools = support_tools
        self.return_dict = return_dict
        self.raise_other_type_error = raise_other_type_error
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.template_calls = []
        self.decoded_slices = []

    def apply_chat_template(self, messages, **kwargs):
        if self.raise_other_type_error:
            raise TypeError("broken message role format")
        if not self.support_enable_thinking and "enable_thinking" in kwargs:
            raise TypeError("apply_chat_template() got an unexpected keyword argument 'enable_thinking'")
        if not self.support_tools and "tools" in kwargs:
            raise TypeError("apply_chat_template() got an unexpected keyword argument 'tools'")
        self.template_calls.append({"messages": messages, "kwargs": dict(kwargs)})
        input_ids = _FakeTensor([[101, 102, 103, 104]])
        if self.return_dict:
            return {
                "input_ids": input_ids,
                "attention_mask": _FakeTensor([[1, 1, 1, 1]]),
            }
        return input_ids

    def decode(self, token_ids, skip_special_tokens=True):
        self.decoded_slices.append(list(token_ids))
        return self.decoded_text


class _StubModel:
    def __init__(self, *, new_token_count: int = 3, sleep_sec: float = 0.0):
        self.device = "cuda:0"
        self.new_token_count = new_token_count
        self.sleep_sec = sleep_sec
        self.generate_calls = []
        self._lock = threading.Lock()
        self.active_calls = 0
        self.max_concurrent_calls = 0

    def generate(self, input_ids=None, **kwargs):
        with self._lock:
            self.active_calls += 1
            if self.active_calls > self.max_concurrent_calls:
                self.max_concurrent_calls = self.active_calls
        try:
            if self.sleep_sec > 0:
                time.sleep(self.sleep_sec)
            self.generate_calls.append({"input_ids": input_ids, "kwargs": dict(kwargs)})
            prompt_row = list(input_ids[0])
            new_tokens = [200 + i for i in range(self.new_token_count)]
            return _FakeTensor([prompt_row + new_tokens])
        finally:
            with self._lock:
                self.active_calls -= 1


def _install_stub_loader(monkeypatch, model, tokenizer):
    def _fake_loader(model_id: str, load_in_4bit: bool):
        return model, tokenizer

    monkeypatch.setattr(qwen_server, "_load_model_and_tokenizer", _fake_loader)


def test_health_and_models_endpoints(monkeypatch):
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    monkeypatch.setenv("QWEN_MODEL_ID", "Qwen/Qwen3-8B-Custom")
    monkeypatch.setenv("QWEN_ENABLE_THINKING", "0")

    model = _StubModel()
    tokenizer = _StubTokenizer()
    _install_stub_loader(monkeypatch, model, tokenizer)

    with TestClient(qwen_server.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model"] == "Qwen/Qwen3-8B-Custom"
        assert isinstance(health_data["cuda_available"], bool)
        assert isinstance(health_data["gpu_count"], int)
        assert isinstance(health_data["gpus"], list)
        assert health_data["enable_thinking"] is False

        models_resp = client.get("/v1/models")
        assert models_resp.status_code == 200
        models_data = models_resp.json()
        assert models_data["object"] == "list"
        assert [m["id"] for m in models_data["data"]] == ["Qwen/Qwen3-8B-Custom"]


def test_health_unavailable_when_model_not_loaded():
    qwen_server.app.state.model = None
    qwen_server.app.state.tokenizer = None
    client = TestClient(qwen_server.app)
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["status"] == "unavailable"


def test_health_reports_mocked_gpus(monkeypatch):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_name=lambda idx: f"Tesla T4 #{idx}",
            get_device_properties=lambda idx: types.SimpleNamespace(total_memory=15 * 1024 * 1024 * 1024),
            memory_allocated=lambda idx: (idx + 1) * 1024 * 1024 * 1024,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    _install_stub_loader(monkeypatch, _StubModel(), _StubTokenizer())

    with TestClient(qwen_server.app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["cuda_available"] is True
        assert body["gpu_count"] == 2
        assert len(body["gpus"]) == 2
        assert body["gpus"][0]["name"] == "Tesla T4 #0"
        assert body["gpus"][1]["memory_total_mb"] == 15360.0


def test_chat_completions_strips_think_and_preserves_json(monkeypatch):
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    monkeypatch.setenv("QWEN_ENABLE_THINKING", "1")

    model = _StubModel(new_token_count=4)
    tokenizer = _StubTokenizer(
        decoded_text='<think>\nLet me reason step by step.\n</think>\n\n{"status": "ok", "count": 3}'
    )
    _install_stub_loader(monkeypatch, model, tokenizer)

    with TestClient(qwen_server.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "Qwen/Qwen3-8B",
                "messages": [{"role": "user", "content": "Return JSON"}],
                "temperature": 0.0,
                "max_tokens": 128,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert data["model"] == "Qwen/Qwen3-8B"
        msg = data["choices"][0]["message"]
        assert json.loads(msg["content"]) == {"status": "ok", "count": 3}
        assert msg["reasoning_content"] == "Let me reason step by step."
        assert data["choices"][0]["finish_reason"] == "stop"
        assert data["usage"] == {
            "prompt_tokens": 4,
            "completion_tokens": 4,
            "total_tokens": 8,
        }
        assert model.generate_calls[0]["kwargs"]["do_sample"] is False
        assert "temperature" not in model.generate_calls[0]["kwargs"]
        assert tokenizer.template_calls[0]["kwargs"]["enable_thinking"] is True


@pytest.mark.parametrize(
    "raw_output,expected_content,expected_reasoning",
    [
        ("<think>\n\n</think>\n\nDirect answer", "Direct answer", None),
        ("Plain response without tags", "Plain response without tags", None),
        (
            "<THINK>step 1</THINK> middle <think>step 2</think> final",
            "middle  final",
            "step 1\n\nstep 2",
        ),
        ("<think>cut off mid thought", "", "cut off mid thought"),
    ],
)
def test_think_stripping_edge_cases(monkeypatch, raw_output, expected_content, expected_reasoning):
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    model = _StubModel(new_token_count=5)
    tokenizer = _StubTokenizer(decoded_text=raw_output)
    _install_stub_loader(monkeypatch, model, tokenizer)

    with TestClient(qwen_server.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 5 if "cut off" in raw_output else 64,
            },
        )
        assert resp.status_code == 200
        choice = resp.json()["choices"][0]
        assert choice["message"]["content"] == expected_content
        if expected_reasoning is None:
            assert "reasoning_content" not in choice["message"]
        else:
            assert choice["message"]["reasoning_content"] == expected_reasoning
        if "cut off" in raw_output:
            assert choice["finish_reason"] == "length"


def test_enable_thinking_per_request_override_and_fallback(monkeypatch):
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    monkeypatch.setenv("QWEN_ENABLE_THINKING", "1")

    model = _StubModel()
    tokenizer = _StubTokenizer(decoded_text="ok", return_dict=True)
    _install_stub_loader(monkeypatch, model, tokenizer)

    with TestClient(qwen_server.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
                "enable_thinking": False,
                "temperature": 0.4,
            },
        )
        assert resp.status_code == 200
        assert tokenizer.template_calls[0]["messages"] == [{"role": "user", "content": "hello"}]
        assert tokenizer.template_calls[0]["kwargs"]["enable_thinking"] is False
        assert "attention_mask" in model.generate_calls[0]["kwargs"]
        assert model.generate_calls[0]["kwargs"]["do_sample"] is True
        assert model.generate_calls[0]["kwargs"]["temperature"] == 0.4

    # Fallback when tokenizer does not accept enable_thinking
    fallback_tokenizer = _StubTokenizer(decoded_text="fallback ok", support_enable_thinking=False)
    _install_stub_loader(monkeypatch, _StubModel(), fallback_tokenizer)
    with TestClient(qwen_server.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "enable_thinking": True},
        )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "fallback ok"
        assert "enable_thinking" not in fallback_tokenizer.template_calls[0]["kwargs"]


def test_non_thinking_type_error_is_not_swallowed(monkeypatch):
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    bad_tokenizer = _StubTokenizer(raise_other_type_error=True)
    _install_stub_loader(monkeypatch, _StubModel(), bad_tokenizer)

    with TestClient(qwen_server.app, raise_server_exceptions=False) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 500


def test_chat_completions_forwards_tools_and_response_format(monkeypatch):
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    monkeypatch.setenv("QWEN_ENABLE_THINKING", "1")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "list_directory",
                "description": "List files and folders in a directory.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    tool_xml = '<tool_call>\n{"name": "list_directory", "arguments": {"path": "D:\\\\Projects"}}\n</tool_call>'
    tokenizer = _StubTokenizer(decoded_text=f"<think>Need to inspect folder.</think>\n{tool_xml}")
    _install_stub_loader(monkeypatch, _StubModel(), tokenizer)

    with TestClient(qwen_server.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "Qwen/Qwen3-8B",
                "messages": [{"role": "user", "content": "List D:\\Projects"}],
                "tools": tools,
                "response_format": {"type": "json_object"},
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["choices"][0]["message"]["content"] == tool_xml
        assert body["choices"][0]["message"]["reasoning_content"] == "Need to inspect folder."
        template_kwargs = tokenizer.template_calls[0]["kwargs"]
        assert template_kwargs["tools"] == tools
        assert template_kwargs["enable_thinking"] is True


def test_chat_completions_tools_and_thinking_type_error_fallbacks(monkeypatch):
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    monkeypatch.setenv("QWEN_ENABLE_THINKING", "1")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_python",
                "description": "Execute python code",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
            },
        }
    ]

    # 1. Tokenizer supports tools but NOT enable_thinking -> tools must still be preserved
    tok_no_thinking = _StubTokenizer(decoded_text="ok-tools", support_enable_thinking=False, support_tools=True)
    _install_stub_loader(monkeypatch, _StubModel(), tok_no_thinking)
    with TestClient(qwen_server.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "tools": tools, "enable_thinking": True},
        )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "ok-tools"
        assert tok_no_thinking.template_calls[0]["kwargs"]["tools"] == tools
        assert "enable_thinking" not in tok_no_thinking.template_calls[0]["kwargs"]

    # 2. Tokenizer supports enable_thinking but NOT tools -> enable_thinking must still be preserved
    tok_no_tools = _StubTokenizer(decoded_text="ok-think", support_enable_thinking=True, support_tools=False)
    _install_stub_loader(monkeypatch, _StubModel(), tok_no_tools)
    with TestClient(qwen_server.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "tools": tools, "enable_thinking": False},
        )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "ok-think"
        assert tok_no_tools.template_calls[0]["kwargs"]["enable_thinking"] is False
        assert "tools" not in tok_no_tools.template_calls[0]["kwargs"]

    # 3. Tokenizer supports neither -> falls back cleanly without crashing
    tok_neither = _StubTokenizer(decoded_text="ok-neither", support_enable_thinking=False, support_tools=False)
    _install_stub_loader(monkeypatch, _StubModel(), tok_neither)
    with TestClient(qwen_server.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "tools": tools},
        )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "ok-neither"
        assert "tools" not in tok_neither.template_calls[0]["kwargs"]
        assert "enable_thinking" not in tok_neither.template_calls[0]["kwargs"]

    # 4. Empty tools=[] should not forward an empty tools kwarg to apply_chat_template
    tok_empty_tools = _StubTokenizer(decoded_text="ok-empty")
    _install_stub_loader(monkeypatch, _StubModel(), tok_empty_tools)
    with TestClient(qwen_server.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "tools": []},
        )
        assert resp.status_code == 200
        assert "tools" not in tok_empty_tools.template_calls[0]["kwargs"]

    # 5. Unrelated TypeError with tools present is still NOT swallowed
    tok_bad = _StubTokenizer(raise_other_type_error=True)
    _install_stub_loader(monkeypatch, _StubModel(), tok_bad)
    with TestClient(qwen_server.app, raise_server_exceptions=False) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "tools": tools},
        )
        assert resp.status_code == 500


def test_optional_inference_api_key_auth(monkeypatch):
    monkeypatch.setenv("INFERENCE_API_KEY", "secret-key-xyz")
    _install_stub_loader(monkeypatch, _StubModel(), _StubTokenizer(decoded_text="authed"))

    with TestClient(qwen_server.app) as client:
        # /health stays accessible without API key
        assert client.get("/health").status_code == 200

        # Missing / invalid auth rejected on all /v1/* routes
        for bad_headers in [
            {},
            {"Authorization": "Basic secret-key-xyz"},
            {"Authorization": "Bearer "},
            {"Authorization": "Bearer wrong-key"},
        ]:
            r1 = client.get("/v1/models", headers=bad_headers)
            r2 = client.post(
                "/v1/chat/completions",
                headers=bad_headers,
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            assert r1.status_code == 401
            assert r2.status_code == 401

        good_headers = {"Authorization": "Bearer secret-key-xyz"}
        assert client.get("/v1/models", headers=good_headers).status_code == 200
        ok_chat = client.post(
            "/v1/chat/completions",
            headers=good_headers,
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert ok_chat.status_code == 200
        assert ok_chat.json()["choices"][0]["message"]["content"] == "authed"


def test_concurrent_requests_serialize_with_gpu_lock(monkeypatch):
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    slow_model = _StubModel(sleep_sec=0.05)
    tokenizer = _StubTokenizer(decoded_text="ok")
    _install_stub_loader(monkeypatch, slow_model, tokenizer)

    async def _run_concurrent():
        async with qwen_server.lifespan(qwen_server.app):
            transport = httpx.ASGITransport(app=qwen_server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                payload = {"messages": [{"role": "user", "content": "ping"}]}
                responses = await asyncio.gather(
                    ac.post("/v1/chat/completions", json=payload),
                    ac.post("/v1/chat/completions", json=payload),
                    ac.post("/v1/chat/completions", json=payload),
                )
                return responses

    responses = asyncio.run(_run_concurrent())
    assert all(r.status_code == 200 for r in responses)
    assert len(slow_model.generate_calls) == 3
    assert slow_model.max_concurrent_calls == 1


def test_adversarial_payload_validation(monkeypatch):
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    _install_stub_loader(monkeypatch, _StubModel(), _StubTokenizer())

    with TestClient(qwen_server.app) as client:
        assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 422
        assert (
            client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "   ", "content": "hi"}]},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "temperature": 2.5},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "tools": "not-a-list"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "response_format": "json_object"},
            ).status_code
            == 422
        )


def test_load_model_and_tokenizer_uses_4bit_nf4_balanced_config(monkeypatch):
    captured = {}

    class _FakeBnbConfig:
        def __init__(self, **kwargs):
            captured["bnb_kwargs"] = kwargs

    class _FakeTokenizer:
        pad_token_id = None
        eos_token_id = 151645

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id):
            captured["tokenizer_model_id"] = model_id
            return _FakeTokenizer()

    class _FakeLoadedModel:
        def __init__(self):
            self.eval_called = False

        def eval(self):
            self.eval_called = True

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            captured["model_id"] = model_id
            captured["model_kwargs"] = kwargs
            return _FakeLoadedModel()

    fake_torch = types.SimpleNamespace(
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda idx: (7, 5),  # Turing T4 -> float16
        ),
    )
    fake_transformers = types.SimpleNamespace(
        AutoModelForCausalLM=_FakeAutoModel,
        AutoTokenizer=_FakeAutoTokenizer,
        BitsAndBytesConfig=_FakeBnbConfig,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    model, tokenizer = qwen_server._load_model_and_tokenizer("Qwen/Qwen3-8B", load_in_4bit=True)
    assert model.eval_called is True
    assert tokenizer.pad_token_id == 151645
    assert captured["model_id"] == "Qwen/Qwen3-8B"
    assert captured["model_kwargs"]["device_map"] == "balanced"
    assert captured["model_kwargs"]["low_cpu_mem_usage"] is True
    assert captured["model_kwargs"]["torch_dtype"] == "fp16"
    assert captured["bnb_kwargs"] == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": "fp16",
    }
