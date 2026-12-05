"""
DataPilot OS — Remote Python Qwen (OpenAI-Compatible) Gateway & Startup Tests.

Verifies:
1. Thinking-tag (<think>...</think>) stripping in BaseModelAdapter._validate_and_parse_json
   (including braces, markdown fences, case-insensitivity, and empty-after-strip).
2. ModelGateway config persistence to <DATAPILOT_DATA_DIR or .datapilot>/llm_config.json
   on successful set_active_provider(), reload on ModelGateway.__init__(), env override
   precedence (DATAPILOT_LLM_PROVIDER), and corrupt-file safety.
3. OpenAICompatibleAdapter endpoint_url normalization for both https://host and https://host/v1
   across check_health(), generate_completion(), ModelGateway.set_active_provider(), and
   ollama_service._resolve_cloud_config().
4. External LLM policy enforcement in ollama_service._ensure_external_llm_allowed:
   strict API_KEY_MISSING for public cloud APIs even when DATAPILOT_ALLOW_KEYLESS_REMOTE_LLM=1,
   while allowing keyless self-hosted/tunnel endpoints under DATAPILOT_ALLOW_KEYLESS_REMOTE_LLM=1
   or placeholder keys like "kaggle-direct".
5. Electron startup guard (electron/main.cjs) skipping `ollama serve` when configured provider
   is not `ollama`.
"""
from __future__ import annotations

import io
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from backend.agent.network_policy import network_policy_manager
from backend.intelligence.model_gateway import (
    ModelGateway,
    ModelRequest,
    OpenAICompatibleAdapter,
    ProviderType,
    model_gateway,
)
from backend.intelligence.ollama_service import ollama_service
from backend.main import app


class _MockHTTPResponse:
    def __init__(self, body_data: Any, status: int = 200) -> None:
        raw = json.dumps(body_data) if isinstance(body_data, (dict, list)) else str(body_data)
        self._stream = io.BytesIO(raw.encode("utf-8"))
        self.status = status
        self.code = status

    def read(self, *args: Any, **kwargs: Any) -> bytes:
        return self._stream.read(*args, **kwargs)

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> "_MockHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass


class _QwenOutputSchema(BaseModel):
    action: str
    columns: List[str]
    confidence: float


@pytest.fixture(autouse=True)
def _clean_gateway():
    model_gateway.reset()
    yield
    model_gateway.reset()


# ---------------------------------------------------------------------------
# 1. Thinking-tag (<think>...</think>) JSON parsing tests
# ---------------------------------------------------------------------------

class TestThinkTagJsonParsing:
    def test_strips_think_block_containing_braces_before_json_extraction(self):
        adapter = OpenAICompatibleAdapter(endpoint_url="https://qwen.example.com", api_key="k")
        raw = (
            '<think>\nLet me analyze {"wrong": 1, "nested": {"x": 2}} and partial {broken.\n</think>\n'
            '{"action": "group_by", "columns": ["region", "revenue"], "confidence": 0.96}'
        )
        parsed, err = adapter._validate_and_parse_json(raw, _QwenOutputSchema)
        assert err is None
        assert parsed == {
            "action": "group_by",
            "columns": ["region", "revenue"],
            "confidence": 0.96,
        }

    def test_strips_case_insensitive_think_blocks_with_markdown_fences(self):
        adapter = OpenAICompatibleAdapter(endpoint_url="https://qwen.example.com", api_key="k")
        raw = (
            "<THINK>\n```json\n{\"wrong\": true}\n```\n</Think>\n"
            "Here is the answer:\n"
            "```json\n"
            '{"action": "summarize", "columns": ["sales"], "confidence": 0.88}\n'
            "```\n"
            "<tHiNk>trailing thoughts {ignored}</ThInK>"
        )
        parsed, err = adapter._validate_and_parse_json(raw, _QwenOutputSchema)
        assert err is None
        assert parsed == {
            "action": "summarize",
            "columns": ["sales"],
            "confidence": 0.88,
        }

    def test_think_only_response_never_returns_thought_json(self):
        adapter = OpenAICompatibleAdapter(endpoint_url="https://qwen.example.com", api_key="k")
        raw = '<think>{"action": "fake", "columns": ["x"], "confidence": 1.0}</think>'
        parsed, err = adapter._validate_and_parse_json(raw, _QwenOutputSchema)
        assert parsed is None
        assert err is not None
        assert "empty" in err.lower()

    def test_openai_compatible_completion_parses_thinking_qwen3_response(self):
        adapter = OpenAICompatibleAdapter(
            endpoint_url="https://qwen.trycloudflare.com",
            api_key="kaggle-direct",
            default_model="Qwen/Qwen3-32B",
        )
        mock_res = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "<think>We need {revenue} by {region}.</think>\n"
                            '{"action": "aggregate", "columns": ["revenue"], "confidence": 0.99}'
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 24, "total_tokens": 36},
        }
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(mock_res)):
            resp = adapter.generate_completion(
                ModelRequest(prompt="Sum revenue", response_schema=_QwenOutputSchema)
            )
        assert resp.success is True
        assert resp.parsed_json == {
            "action": "aggregate",
            "columns": ["revenue"],
            "confidence": 0.99,
        }
        assert resp.content == '{"action": "aggregate", "columns": ["revenue"], "confidence": 0.99}'

    def test_strips_unclosed_think_block_never_leaks_json(self):
        adapter = OpenAICompatibleAdapter(endpoint_url="https://qwen.example.com", api_key="k")

        # Pure unclosed <think> containing valid JSON -> stripped to empty, never leaks JSON
        raw_only_unclosed = '<think>{"action": "leak", "columns": ["x"], "confidence": 1.0}'
        parsed, err = adapter._validate_and_parse_json(raw_only_unclosed, _QwenOutputSchema)
        assert parsed is None
        assert err is not None
        assert "empty" in err.lower()

        # Prose followed by unclosed <THINK> containing valid JSON -> fails syntax, never leaks JSON
        raw_prefixed_unclosed = (
            'Answer prefix <THINK>truncated {"action": "leak", "columns": ["x"], "confidence": 1.0}'
        )
        parsed_prefixed, err_prefixed = adapter._validate_and_parse_json(raw_prefixed_unclosed, _QwenOutputSchema)
        assert parsed_prefixed is None
        assert err_prefixed is not None
        assert "invalid json syntax" in err_prefixed.lower()

        # Closed think + valid JSON + unclosed trailing <tHiNk> -> parses valid JSON and drops trailing think
        raw_mixed = (
            '<think>reasoning</think>\n'
            '{"action": "keep", "columns": ["region"], "confidence": 0.91}\n'
            '<tHiNk>truncated {"action": "leak", "columns": ["y"], "confidence": 0.1}'
        )
        parsed_mixed, err_mixed = adapter._validate_and_parse_json(raw_mixed, _QwenOutputSchema)
        assert err_mixed is None
        assert parsed_mixed == {
            "action": "keep",
            "columns": ["region"],
            "confidence": 0.91,
        }

    def test_openai_compatible_completion_strips_think_when_response_schema_is_none(self):
        adapter = OpenAICompatibleAdapter(
            endpoint_url="https://qwen.trycloudflare.com",
            api_key="kaggle-direct",
            default_model="Qwen/Qwen3-32B",
        )

        # Closed <think>...</think> stripped from prose response when response_schema=None
        closed_res = {
            "choices": [{"message": {"content": "<think>Step 1\nStep 2</think>\nFinal prose answer"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(closed_res)):
            resp_closed = adapter.generate_completion(ModelRequest(prompt="Explain", response_schema=None))
        assert resp_closed.success is True
        assert resp_closed.parsed_json is None
        assert resp_closed.content == "Final prose answer"

        # Unclosed trailing <THINK> stripped from prose response when response_schema=None
        unclosed_res = {
            "choices": [{"message": {"content": "Visible summary\n<THINK>truncated reasoning..."}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(unclosed_res)):
            resp_unclosed = adapter.generate_completion(ModelRequest(prompt="Explain", response_schema=None))
        assert resp_unclosed.success is True
        assert resp_unclosed.parsed_json is None
        assert resp_unclosed.content == "Visible summary"

        # Pure unclosed <think> yields empty string rather than leaking <think>
        only_think_res = {
            "choices": [{"message": {"content": "<think>cut off mid-thought"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        }
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(only_think_res)):
            resp_only = adapter.generate_completion(ModelRequest(prompt="Explain", response_schema=None))
        assert resp_only.success is True
        assert resp_only.content == ""


# ---------------------------------------------------------------------------
# 2. OpenAICompatibleAdapter URL Normalization tests
# ---------------------------------------------------------------------------

class TestOpenAIUrlNormalization:
    @pytest.mark.parametrize(
        ("input_url", "expected_base"),
        [
            ("https://example.trycloudflare.com", "https://example.trycloudflare.com/v1"),
            ("https://example.trycloudflare.com/", "https://example.trycloudflare.com/v1"),
            ("https://example.trycloudflare.com/v1", "https://example.trycloudflare.com/v1"),
            ("https://example.trycloudflare.com/v1/", "https://example.trycloudflare.com/v1"),
            ("https://v1.example.trycloudflare.com", "https://v1.example.trycloudflare.com/v1"),
            ("https://api.openai.com/v1", "https://api.openai.com/v1"),
            ("https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1"),
            ("https://example.trycloudflare.com/v1/chat/completions", "https://example.trycloudflare.com/v1"),
            ("http://127.0.0.1:8000", "http://127.0.0.1:8000/v1"),
        ],
    )
    def test_endpoint_url_normalizes_for_health_and_completions(self, input_url: str, expected_base: str):
        adapter = OpenAICompatibleAdapter(
            endpoint_url=input_url,
            api_key="kaggle-direct",
            default_model="Qwen/Qwen3-32B",
        )
        assert adapter.endpoint_url == expected_base

        captured_urls: List[str] = []

        def fake_urlopen(req: Any, *_args: Any, **_kwargs: Any):
            captured_urls.append(req.full_url)
            if req.full_url.endswith("/models"):
                return _MockHTTPResponse({"data": [{"id": "Qwen/Qwen3-32B"}]})
            return _MockHTTPResponse(
                {
                    "choices": [{"message": {"content": '{"action": "ok", "columns": [], "confidence": 1.0}'}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            health = adapter.check_health()
            comp = adapter.generate_completion(
                ModelRequest(prompt="test", response_schema=_QwenOutputSchema)
            )

        assert health.is_available is True
        assert comp.success is True
        assert captured_urls == [
            f"{expected_base}/models",
            f"{expected_base}/chat/completions",
        ]

    def test_ollama_service_resolve_cloud_config_normalizes_base_without_v1(self, monkeypatch):
        model_gateway.set_active_provider(
            ProviderType.OPENAI_COMPATIBLE,
            model="Qwen/Qwen3-32B",
            endpoint_url="https://example.trycloudflare.com",
            api_key="kaggle-direct",
            verify_health=False,
        )
        adapter = model_gateway.get_active_adapter()
        assert adapter.endpoint_url == "https://example.trycloudflare.com/v1"

        monkeypatch.setenv("OPENAI_API_BASE", "https://override.trycloudflare.com")
        endpoint_url, _, _ = ollama_service._resolve_cloud_config(ProviderType.OPENAI_COMPATIBLE, adapter)
        # Active gateway adapter endpoint is used when provider is active, normalized with /v1
        assert endpoint_url == "https://example.trycloudflare.com/v1"

        # When gateway is on Ollama (DATAPILOT_LLM_PROVIDER env path), OPENAI_API_BASE without /v1 is normalized
        model_gateway.reset()
        endpoint_inactive, _, _ = ollama_service._resolve_cloud_config(
            ProviderType.OPENAI_COMPATIBLE,
            OpenAICompatibleAdapter(endpoint_url="https://override.trycloudflare.com"),
        )
        assert endpoint_inactive == "https://override.trycloudflare.com/v1"


# ---------------------------------------------------------------------------
# 3. ModelGateway Persistence & Reload tests
# ---------------------------------------------------------------------------

class TestModelGatewayPersistence:
    def test_persists_to_datapilot_data_dir_and_reloads(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
        monkeypatch.delenv("DATAPILOT_LLM_PROVIDER", raising=False)

        gw1 = ModelGateway()
        with patch("urllib.request.urlopen", return_value=_MockHTTPResponse({"data": [{"id": "Qwen/Qwen3-32B"}]})):
            gw1.set_active_provider(
                ProviderType.OPENAI_COMPATIBLE,
                model="Qwen/Qwen3-32B",
                endpoint_url="https://qwen-host.trycloudflare.com",
                api_key="kaggle-direct",
                verify_health=True,
            )

        cfg_file = tmp_path / "llm_config.json"
        assert cfg_file.exists()
        saved = json.loads(cfg_file.read_text(encoding="utf-8"))
        assert saved == {
            "active_provider": "openai_compatible",
            "active_model": "Qwen/Qwen3-32B",
            "endpoint_url": "https://qwen-host.trycloudflare.com/v1",
            "api_key": "kaggle-direct",
        }

        # Fresh ModelGateway reloads persisted Remote Qwen config
        gw2 = ModelGateway()
        assert gw2.config.active_provider == ProviderType.OPENAI_COMPATIBLE
        assert gw2.config.active_model == "Qwen/Qwen3-32B"
        adapter2 = gw2.get_active_adapter()
        assert isinstance(adapter2, OpenAICompatibleAdapter)
        assert adapter2.endpoint_url == "https://qwen-host.trycloudflare.com/v1"
        assert adapter2.api_key == "kaggle-direct"

    def test_persists_to_dot_datapilot_when_data_dir_unset(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("DATAPILOT_DATA_DIR", raising=False)
        monkeypatch.delenv("DATAPILOT_LLM_PROVIDER", raising=False)
        monkeypatch.chdir(tmp_path)

        gw1 = ModelGateway()
        gw1.set_active_provider(
            ProviderType.OPENAI_COMPATIBLE,
            model="Qwen/Qwen3-8B",
            endpoint_url="https://no-key.trycloudflare.com",
            api_key="",
            verify_health=False,
        )

        cfg_file = tmp_path / ".datapilot" / "llm_config.json"
        assert cfg_file.exists()
        saved = json.loads(cfg_file.read_text(encoding="utf-8"))
        assert saved == {
            "active_provider": "openai_compatible",
            "active_model": "Qwen/Qwen3-8B",
            "endpoint_url": "https://no-key.trycloudflare.com/v1",
        }
        assert "api_key" not in saved

        gw2 = ModelGateway()
        assert gw2.config.active_provider == ProviderType.OPENAI_COMPATIBLE
        assert gw2.config.active_model == "Qwen/Qwen3-8B"
        assert gw2.get_active_adapter().endpoint_url == "https://no-key.trycloudflare.com/v1"

    def test_failed_provider_switch_does_not_overwrite_persisted_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
        monkeypatch.delenv("DATAPILOT_LLM_PROVIDER", raising=False)

        gw = ModelGateway()
        gw.set_active_provider(
            ProviderType.OPENAI_COMPATIBLE,
            model="Qwen/Qwen3-32B",
            endpoint_url="https://good.trycloudflare.com/v1",
            api_key="kaggle-direct",
            verify_health=False,
        )

        with patch("urllib.request.urlopen", side_effect=ConnectionRefusedError("offline")):
            with pytest.raises(ValueError):
                gw.set_active_provider(
                    ProviderType.OLLAMA,
                    model="qwen2.5:7b-instruct",
                    verify_health=True,
                )

        saved = json.loads((tmp_path / "llm_config.json").read_text(encoding="utf-8"))
        assert saved["active_provider"] == "openai_compatible"
        assert saved["active_model"] == "Qwen/Qwen3-32B"

    def test_env_var_datapilot_llm_provider_overrides_persisted_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
        (tmp_path / "llm_config.json").write_text(
            json.dumps(
                {
                    "active_provider": "openai_compatible",
                    "active_model": "Qwen/Qwen3-32B",
                    "endpoint_url": "https://persisted.trycloudflare.com/v1",
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("DATAPILOT_LLM_PROVIDER", "ollama")

        gw = ModelGateway()
        assert gw.config.active_provider == ProviderType.OLLAMA

    def test_corrupt_llm_config_logs_warning_and_never_crashes_startup(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
        monkeypatch.delenv("DATAPILOT_LLM_PROVIDER", raising=False)
        (tmp_path / "llm_config.json").write_text("{corrupt json!!!", encoding="utf-8")

        with caplog.at_level(logging.WARNING):
            gw = ModelGateway()

        assert gw.config.active_provider == ProviderType.OLLAMA
        assert any("Failed to load persisted LLM config" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 4. Keyless Remote Qwen vs Public Cloud API Key Enforcement tests
# ---------------------------------------------------------------------------

class TestKeylessRemoteLlmPolicy:
    def test_public_cloud_still_enforces_api_key_missing_even_with_keyless_flag(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr(network_policy_manager, "_policy_file_override", tmp_path / "net_policy.json")
        network_policy_manager.update_policy({"allow_cloud_llm": True})
        monkeypatch.setenv("DATAPILOT_ALLOW_KEYLESS_REMOTE_LLM", "1")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        for public_url in ("https://api.openai.com/v1", "https://openrouter.ai/api/v1"):
            adapter = OpenAICompatibleAdapter(endpoint_url=public_url, api_key="")
            err = ollama_service._ensure_external_llm_allowed(
                adapter,
                endpoint_url=public_url,
                provider_type=ProviderType.OPENAI_COMPATIBLE,
                api_key="",
            )
            assert err is not None, f"Public cloud URL {public_url} must require an API key"
            assert err[0] == "API_KEY_MISSING"

    def test_remote_tunnel_allows_keyless_only_when_opted_in_or_placeholder_key(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr(network_policy_manager, "_policy_file_override", tmp_path / "net_policy.json")
        network_policy_manager.update_policy({"allow_cloud_llm": True})
        monkeypatch.delenv("DATAPILOT_ALLOW_KEYLESS_REMOTE_LLM", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        tunnel_url = "https://qwen-server.trycloudflare.com/v1"
        keyless_adapter = OpenAICompatibleAdapter(endpoint_url=tunnel_url, api_key="")

        # Without DATAPILOT_ALLOW_KEYLESS_REMOTE_LLM or key -> API_KEY_MISSING
        err_default = ollama_service._ensure_external_llm_allowed(
            keyless_adapter,
            endpoint_url=tunnel_url,
            provider_type=ProviderType.OPENAI_COMPATIBLE,
            api_key="",
        )
        assert err_default is not None
        assert err_default[0] == "API_KEY_MISSING"

        # With placeholder key like "kaggle-direct" -> allowed
        placeholder_adapter = OpenAICompatibleAdapter(endpoint_url=tunnel_url, api_key="kaggle-direct")
        err_placeholder = ollama_service._ensure_external_llm_allowed(
            placeholder_adapter,
            endpoint_url=tunnel_url,
            provider_type=ProviderType.OPENAI_COMPATIBLE,
            api_key="kaggle-direct",
        )
        assert err_placeholder is None

        # With DATAPILOT_ALLOW_KEYLESS_REMOTE_LLM=1 -> keyless self-hosted tunnel allowed
        monkeypatch.setenv("DATAPILOT_ALLOW_KEYLESS_REMOTE_LLM", "1")
        err_keyless = ollama_service._ensure_external_llm_allowed(
            keyless_adapter,
            endpoint_url=tunnel_url,
            provider_type=ProviderType.OPENAI_COMPATIBLE,
            api_key="",
        )
        assert err_keyless is None


# ---------------------------------------------------------------------------
# 5. Electron startup guard tests (electron/main.cjs)
# ---------------------------------------------------------------------------

class TestElectronOllamaStartupGuard:
    def _run_electron_startup_probe(self, tmp_path: Path, env_overrides: Dict[str, Optional[str]]) -> Dict[str, Any]:
        node_exe = shutil.which("node")
        assert node_exe is not None, "node executable is required for Electron startup check"

        main_cjs = Path(__file__).resolve().parent.parent / "electron" / "main.cjs"
        script = r"""
const Module = require('module');
const path = require('path');

const userDataDir = process.env.TEST_ELECTRON_USER_DATA;
const spawnedCalls = [];
const execCalls = [];

const origLoad = Module._load;
Module._load = function(request, parent, isMain) {
  if (request === 'electron') {
    const noop = () => {};
    return {
      app: {
        isPackaged: false,
        requestSingleInstanceLock: () => false,
        quit: noop,
        getPath: () => userDataDir,
        commandLine: { appendSwitch: noop },
        on: noop,
        whenReady: () => Promise.resolve(),
      },
      BrowserWindow: function() {},
      ipcMain: { on: noop, handle: noop },
      shell: { openExternal: noop, openPath: noop, showItemInFolder: noop },
      dialog: { showOpenDialog: noop, showSaveDialog: noop },
      screen: { getPrimaryDisplay: () => ({ workAreaSize: { width: 1280, height: 800 } }) },
      desktopCapturer: { getSources: async () => [] },
      Menu: { setApplicationMenu: noop },
    };
  }
  if (request === 'child_process') {
    const actual = origLoad.call(this, request, parent, isMain);
    return {
      ...actual,
      spawn: (...args) => {
        spawnedCalls.push(args);
        return { unref: () => {}, on: () => {}, stdout: { on: () => {} }, stderr: { on: () => {} } };
      },
      execSync: (cmd, ...rest) => {
        execCalls.push(cmd);
        if (String(cmd).includes('tasklist')) return 'INFO: No tasks are running';
        return '';
      },
    };
  }
  return origLoad.call(this, request, parent, isMain);
};

const mod = require(process.env.TEST_MAIN_CJS);
const provider = mod.__llmStartupTest.resolveConfiguredLlmProvider();
const startedOllama = mod.__llmStartupTest.ensureOllamaRunning();
console.log(JSON.stringify({ provider, startedOllama, spawnedCalls, execCalls }));
"""
        env = {
            **{k: v for k, v in __import__("os").environ.items()},
            "TEST_ELECTRON_USER_DATA": str(tmp_path / "userdata"),
            "TEST_MAIN_CJS": str(main_cjs),
        }
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v

        proc = subprocess.run(
            [node_exe, "-e", script],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_electron_skips_ollama_when_llm_config_sets_openai_compatible(self, tmp_path: Path):
        backend_data = tmp_path / "userdata" / "backend-data"
        backend_data.mkdir(parents=True)
        (backend_data / "llm_config.json").write_text(
            json.dumps({"active_provider": "openai_compatible", "active_model": "Qwen/Qwen3-32B"}),
            encoding="utf-8",
        )
        res = self._run_electron_startup_probe(
            tmp_path,
            {"DATAPILOT_LLM_PROVIDER": None, "DATAPILOT_DATA_DIR": None, "APPDATA": str(tmp_path)},
        )
        assert res["provider"] == "openai_compatible"
        assert res["startedOllama"] is False
        assert res["spawnedCalls"] == []
        assert res["execCalls"] == []

    def test_electron_skips_ollama_when_env_overrides_provider(self, tmp_path: Path):
        res = self._run_electron_startup_probe(
            tmp_path,
            {"DATAPILOT_LLM_PROVIDER": "openai_compatible", "DATAPILOT_DATA_DIR": None},
        )
        assert res["provider"] == "openai_compatible"
        assert res["startedOllama"] is False
        assert res["spawnedCalls"] == []
        assert res["execCalls"] == []

    def test_electron_handles_corrupt_llm_config_and_defaults_to_ollama(self, tmp_path: Path):
        dot_dp = tmp_path / ".datapilot"
        dot_dp.mkdir(parents=True)
        (dot_dp / "llm_config.json").write_text("{broken", encoding="utf-8")

        res = self._run_electron_startup_probe(
            tmp_path,
            {"DATAPILOT_LLM_PROVIDER": None, "DATAPILOT_DATA_DIR": None, "APPDATA": str(tmp_path)},
        )
        assert res["provider"] == "ollama"
        assert res["startedOllama"] is True


# ---------------------------------------------------------------------------
# 6. /health endpoint readiness when remote openai_compatible is active
# ---------------------------------------------------------------------------

class TestHealthEndpointActiveProviderReadiness:
    def test_health_reports_planner_not_ready_when_openai_compatible_unreachable(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
        monkeypatch.delenv("DATAPILOT_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("OLLAMA_MODEL", raising=False)
        monkeypatch.setattr(network_policy_manager, "_policy_file_override", tmp_path / "net_policy.json")
        network_policy_manager.update_policy({"allow_cloud_llm": True})

        model_gateway.set_active_provider(
            ProviderType.OPENAI_COMPATIBLE,
            model="Qwen/Qwen3-32B",
            endpoint_url="https://unreachable-qwen.trycloudflare.com",
            api_key="kaggle-direct",
            verify_health=False,
        )

        client = TestClient(app)

        # Unreachable remote Qwen: ollama_service.verify_ready() returns ready=True (policy only),
        # so /health MUST rely on model_gateway_stat.is_available (False) and NOT report ready!
        with patch("urllib.request.urlopen", side_effect=ConnectionRefusedError("remote qwen unreachable")):
            for path in ("/health", "/api/v2/health"):
                resp = client.get(path)
                assert resp.status_code == 200
                data = resp.json()
                assert data["status"] == "unavailable"
                assert data["intent_planner_ready"] is False
                assert data["ollama_ready"] is False
                assert data["model_ready"] is False
                assert data["configured_model"] == "Qwen/Qwen3-32B"
                assert data["model_gateway_status"]["active_provider"] == "openai_compatible"
                assert data["model_gateway_status"]["is_available"] is False

        # Reachable remote Qwen: /health reports online and ready=True
        with patch(
            "urllib.request.urlopen",
            return_value=_MockHTTPResponse({"data": [{"id": "Qwen/Qwen3-32B"}]}),
        ):
            resp_ok = client.get("/health")
            assert resp_ok.status_code == 200
            data_ok = resp_ok.json()
            assert data_ok["status"] == "online"
            assert data_ok["intent_planner_ready"] is True
            assert data_ok["ollama_ready"] is True
            assert data_ok["model_ready"] is True
            assert data_ok["model_gateway_status"]["is_available"] is True
