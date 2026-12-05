"""
Tests for:
1. Image binary inspection (`inspect_binary` + `read_file` + grounded copilot summary)
2. `enable_thinking` forwarding in `ollama_service._build_cloud_request` and cloud chat flows
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
from PIL import Image

from backend.agent import tools as workspace_tools
from backend.agent.copilot_agent import CopilotReActAgent
from backend.agent.copilot_tools import CopilotToolContext
from backend.agent.file_content import inspect_binary
from backend.agent.network_policy import network_policy_manager
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.intelligence.model_gateway import (
    AnthropicAdapter,
    OpenAICompatibleAdapter,
    ProviderType,
    model_gateway,
)
from backend.intelligence.ollama_service import OllamaRequest, ollama_service


class _MockSSEResponse:
    def __init__(self, lines: List[str], status: int = 200) -> None:
        self._lines = [f"{line}\n".encode("utf-8") for line in lines]
        self.status = status
        self.code = status

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        return b"".join(self._lines)

    def __enter__(self) -> "_MockSSEResponse":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass


@pytest.fixture(autouse=True)
def _isolated_state():
    old_roots = workspace_registry.get_authorized_workspaces()
    old_active = workspace_registry.get_active_workspace()
    old_policy = workspace_registry.get_policy()
    old_full = workspace_registry.get_full_access()
    model_gateway.reset()
    workspace_registry.clear()
    yield
    model_gateway.reset()
    workspace_registry.clear()
    for root in old_roots:
        if Path(root).is_dir():
            workspace_registry.authorize_workspace(root)
    if old_active and Path(old_active).is_dir():
        workspace_registry.set_active_workspace(old_active)
    workspace_registry.set_policy(old_policy)
    workspace_registry.set_expanded_filesystem_scope(old_full)


# ---------------------------------------------------------------------------
# 1. Image binary inspection & read_file summary tests
# ---------------------------------------------------------------------------

class TestImageBinaryInspection:
    @pytest.mark.parametrize(
        ("ext", "pil_fmt", "mode", "size"),
        [
            (".png", "PNG", "RGBA", (64, 32)),
            (".jpg", "JPEG", "RGB", (48, 24)),
            (".jpeg", "JPEG", "RGB", (20, 10)),
            (".webp", "WEBP", "RGB", (32, 16)),
            (".gif", "GIF", "P", (24, 24)),
            (".bmp", "BMP", "RGB", (16, 12)),
        ],
    )
    def test_inspect_binary_attaches_image_metadata_for_supported_extensions(
        self,
        tmp_path: Path,
        ext: str,
        pil_fmt: str,
        mode: str,
        size: tuple[int, int],
    ):
        target = tmp_path / f"sample{ext}"
        img = Image.new(mode, size)
        img.save(target, format=pil_fmt)

        result = inspect_binary(str(target))

        assert result["ok"] is True
        assert result["status"] == "BINARY"
        assert result["size_bytes"] == target.stat().st_size
        assert isinstance(result["mime_type"], str) and result["mime_type"].startswith("image/")
        assert isinstance(result["hex_preview"], str) and len(result["hex_preview"]) > 0
        assert isinstance(result["ascii_preview"], str) and len(result["ascii_preview"]) > 0

        img_meta = result.get("image_metadata")
        assert isinstance(img_meta, dict)
        assert img_meta["format"] == pil_fmt
        assert img_meta["width"] == size[0]
        assert img_meta["height"] == size[1]
        assert isinstance(img_meta["mode"], str) and len(img_meta["mode"]) > 0

    @pytest.mark.parametrize(
        ("filename", "payload"),
        [
            ("corrupt-header.png", b"\x89PNG\r\n\x1a\n\x00corrupt-ihdr-bytes"),
            ("garbage.png", b"not-a-valid-png-payload"),
            ("empty.png", b""),
        ],
    )
    def test_inspect_binary_safely_handles_corrupt_png_without_crashing(
        self,
        tmp_path: Path,
        filename: str,
        payload: bytes,
    ):
        target = tmp_path / filename
        target.write_bytes(payload)

        result = inspect_binary(str(target))

        assert result["ok"] is True
        assert result["status"] == "BINARY"
        assert result["mime_type"] == "image/png"
        assert result["size_bytes"] == len(payload)
        assert "hex_preview" in result
        assert "ascii_preview" in result
        assert "image_metadata" not in result

    def test_read_file_on_real_and_corrupt_png(self, tmp_path: Path):
        workspace_registry.authorize_workspace(str(tmp_path))
        workspace_registry.set_active_workspace(str(tmp_path))
        workspace_registry.set_access_state(AgentPolicy.AUTO_EDIT, False)

        real_png = tmp_path / "chart.png"
        Image.new("RGBA", (120, 80), color=(10, 20, 30, 255)).save(real_png, format="PNG")

        real_res = workspace_tools.read_file(str(real_png), workspace_path=str(tmp_path))
        assert real_res.success is True
        assert isinstance(real_res.output, dict)
        assert real_res.output["status"] == "BINARY"
        assert real_res.output["image_metadata"] == {
            "format": "PNG",
            "width": 120,
            "height": 80,
            "mode": "RGBA",
        }
        summary = real_res.output.get("summary")
        assert isinstance(summary, str)
        assert "PNG" in summary
        assert "120x80" in summary
        assert "RGBA" in summary
        assert real_res.metadata.get("summary") == summary
        assert real_res.metadata.get("image_metadata") == real_res.output["image_metadata"]

        corrupt_png = tmp_path / "broken.png"
        corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\n\x00corrupt-data")

        corrupt_res = workspace_tools.read_file(str(corrupt_png), workspace_path=str(tmp_path))
        assert corrupt_res.success is True
        assert isinstance(corrupt_res.output, dict)
        assert corrupt_res.output["status"] == "BINARY"
        assert corrupt_res.output["mime_type"] == "image/png"
        assert "image_metadata" not in corrupt_res.output

    def test_copilot_read_file_on_png_returns_image_summary_instead_of_hex_preview(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        real_png = tmp_path / "plot.png"
        Image.new("RGB", (64, 48), color=(255, 0, 0)).save(real_png, format="PNG")
        corrupt_png = tmp_path / "broken.png"
        corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\n\x00corrupt")

        workspace_registry.authorize_workspace(str(tmp_path))
        workspace_registry.set_active_workspace(str(tmp_path))
        workspace_registry.set_access_state(AgentPolicy.AUTO_EDIT, False)

        def _read_then_finish(target_name: str):
            def _stream(request):
                if any(msg.get("role") == "tool" for msg in (request.messages or [])):
                    yield {
                        "type": "message",
                        "message": {"role": "assistant", "content": "Done.", "tool_calls": []},
                        "content": "Done.",
                        "tool_calls": [],
                        "metrics": {"model_used": "qwen2.5:7b-instruct"},
                    }
                    return
                call = {
                    "id": f"read-{target_name}",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": target_name}},
                }
                yield {
                    "type": "message",
                    "message": {"role": "assistant", "content": "", "tool_calls": [call]},
                    "content": "",
                    "tool_calls": [call],
                    "metrics": {"model_used": "qwen2.5:7b-instruct"},
                }

            return _stream

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _read_then_finish("plot.png"))
        events_real = list(
            CopilotReActAgent(max_turns=2).run_stream(
                query="Read plot.png and tell me its format and dimensions",
                ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="read-real-png"),
            )
        )
        final_real = next(ev for ev in events_real if ev.get("type") == "final")
        assert final_real["status"] == "SUCCEEDED"
        assert "PNG" in final_real["answer"]
        assert "64x48" in final_real["answer"]
        assert "Hex preview:" not in final_real["answer"]

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _read_then_finish("broken.png"))
        events_corrupt = list(
            CopilotReActAgent(max_turns=2).run_stream(
                query="Read broken.png",
                ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="read-corrupt-png"),
            )
        )
        final_corrupt = next(ev for ev in events_corrupt if ev.get("type") == "final")
        assert final_corrupt["status"] == "SUCCEEDED"
        assert "Hex preview:" in final_corrupt["answer"]


# ---------------------------------------------------------------------------
# 2. enable_thinking forwarding tests in ollama_service._build_cloud_request
# ---------------------------------------------------------------------------

class TestEnableThinkingForwarding:
    def test_forwards_enable_thinking_for_self_hosted_openai_compatible_endpoints(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        for endpoint in (
            "https://example.ngrok-free.dev/v1",
            "https://my-qwen.trycloudflare.com/v1",
            "http://127.0.0.1:8000/v1",
        ):
            adapter = OpenAICompatibleAdapter(
                endpoint_url=endpoint,
                api_key="kaggle-direct",
                default_model="Qwen/Qwen3-8B",
            )
            url_false, _, payload_false = ollama_service._build_cloud_request(
                ProviderType.OPENAI_COMPATIBLE,
                adapter,
                "Qwen/Qwen3-8B",
                [{"role": "user", "content": "hi"}],
                think=False,
            )
            assert url_false.endswith("/chat/completions")
            assert payload_false.get("enable_thinking") is False

            _, _, payload_true = ollama_service._build_cloud_request(
                ProviderType.OPENAI_COMPATIBLE,
                adapter,
                "Qwen/Qwen3-8B",
                [{"role": "user", "content": "hi"}],
                think=True,
            )
            assert payload_true.get("enable_thinking") is True

            _, _, payload_none = ollama_service._build_cloud_request(
                ProviderType.OPENAI_COMPATIBLE,
                adapter,
                "Qwen/Qwen3-8B",
                [{"role": "user", "content": "hi"}],
                think=None,
            )
            assert "enable_thinking" not in payload_none

    @pytest.mark.parametrize(
        "public_endpoint",
        [
            "https://api.openai.com/v1",
            "https://openrouter.ai/api/v1",
            "https://api.anthropic.com/v1",
        ],
    )
    def test_omits_enable_thinking_for_public_third_party_apis(
        self,
        monkeypatch: pytest.MonkeyPatch,
        public_endpoint: str,
    ):
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        adapter = OpenAICompatibleAdapter(
            endpoint_url=public_endpoint,
            api_key="sk-test",
            default_model="gpt-4o",
        )
        for think_val in (False, True, None):
            _, _, payload = ollama_service._build_cloud_request(
                ProviderType.OPENAI_COMPATIBLE,
                adapter,
                "gpt-4o",
                [{"role": "user", "content": "hi"}],
                think=think_val,
            )
            assert "enable_thinking" not in payload

    def test_omits_enable_thinking_for_anthropic_provider_type(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
        adapter = AnthropicAdapter(
            endpoint_url="https://api.anthropic.com/v1",
            api_key="sk-ant-test",
            default_model="claude-3-5-sonnet-latest",
        )
        _, _, payload = ollama_service._build_cloud_request(
            ProviderType.ANTHROPIC,
            adapter,
            "claude-3-5-sonnet-latest",
            [{"role": "user", "content": "hi"}],
            think=False,
        )
        assert "enable_thinking" not in payload

    def test_chat_with_tools_stream_forwards_request_think_only_to_private_remote_qwen(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr(network_policy_manager, "_policy_file_override", tmp_path / "net_policy.json")
        network_policy_manager.update_policy({"allow_cloud_llm": True})
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)

        captured_bodies: List[Dict[str, Any]] = []

        def _fake_urlopen(req: Any, *_args: Any, **_kwargs: Any):
            captured_bodies.append(json.loads(req.data.decode("utf-8")))
            return _MockSSEResponse([
                'data: {"choices":[{"delta":{"content":"ok"}}]}',
                "data: [DONE]",
            ])

        # 1. Remote ngrok Qwen server receives enable_thinking: False
        model_gateway.set_active_provider(
            ProviderType.OPENAI_COMPATIBLE,
            model="Qwen/Qwen3-8B",
            endpoint_url="https://example.ngrok-free.dev/v1",
            api_key="kaggle-direct",
            verify_health=False,
        )
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            events = list(
                ollama_service.chat_with_tools_stream(
                    OllamaRequest(prompt="hello", model="Qwen/Qwen3-8B", think=False)
                )
            )
        assert any(ev.get("type") == "message" and ev.get("content") == "ok" for ev in events)
        assert captured_bodies[-1].get("enable_thinking") is False

        # 2. Public OpenAI endpoint omits enable_thinking even with think=False
        model_gateway.set_active_provider(
            ProviderType.OPENAI_COMPATIBLE,
            model="gpt-4o",
            endpoint_url="https://api.openai.com/v1",
            api_key="sk-test",
            verify_health=False,
        )
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            events_openai = list(
                ollama_service.chat_with_tools_stream(
                    OllamaRequest(prompt="hello", model="gpt-4o", think=False)
                )
            )
        assert any(ev.get("type") == "message" and ev.get("content") == "ok" for ev in events_openai)
        assert "enable_thinking" not in captured_bodies[-1]
