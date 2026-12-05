from __future__ import annotations

import time
import inspect
from dataclasses import asdict

from backend.agent.copilot_tools import (
    COPILOT_TOOL_CATALOG,
    get_copilot_tool_spec,
    is_destructive_tool_call,
    validate_and_execute_copilot_tool,
    CopilotToolContext,
)
from backend.agent.copilot_agent import CopilotReActAgent
from backend.intelligence.ollama_service import ollama_service
from backend.desktop.service import DesktopService
from backend.api.desktop import InspectRequest, inspect_desktop_window
from backend.desktop.contracts import Bounds, DesktopObservation, DesktopWindowRef
from backend.intelligence.ollama_service import OllamaService


DESKTOP_TOOLS = {
    "list_desktop_windows",
    "inspect_desktop_window",
    "capture_desktop_window",
    "interact_desktop_element",
    "interact_desktop_pointer",
    "wait_for_desktop_state",
}


def test_desktop_tool_catalog_is_generic_and_high_risk_actions_are_gated():
    assert DESKTOP_TOOLS <= set(COPILOT_TOOL_CATALOG)
    for name in {"capture_desktop_window", "interact_desktop_element", "interact_desktop_pointer"}:
        assert get_copilot_tool_spec(name).side_effect_level == "mutating"
        assert is_destructive_tool_call(name) is True
    descriptions = " ".join(COPILOT_TOOL_CATALOG[name].description.lower() for name in DESKTOP_TOOLS)
    assert "excel" not in descriptions
    assert "chrome" not in descriptions
    assert "power bi" not in descriptions


def test_capture_tool_fails_closed_without_bound_approval():
    observation = {"observation_id": "obs", "revision": 0, "window": {}}
    result, artifacts = validate_and_execute_copilot_tool(
        "capture_desktop_window",
        {"observation": observation},
        {"model": "text-only"},
    )
    assert result["ok"] is False
    assert result["error_code"] == "DESKTOP_APPROVAL_REQUIRED"
    assert artifacts == {}


def test_desktop_service_requires_approval_for_unknown_or_external_effect(monkeypatch, tmp_path):
    service = DesktopService(state_path=tmp_path / "desktop-runs.json")
    monkeypatch.setattr(service.broker, "request", lambda method, params: {"method": method})
    target = DesktopWindowRef(
        hwnd=10, pid=20, process_started_at=time.time() - 1,
        executable_path=r"C:\Program Files\Example\app.exe",
        executable_sha256=None,
        title_snapshot="Example", bounds=Bounds(0, 0, 800, 600),
        monitor_id="m1", dpi_x=96, dpi_y=96, integrity_level="medium",
    )
    observation = DesktopObservation(
        observation_id="obs", revision=0, window=target,
        tree_hash="a" * 64, observed_at=time.time(),
    )
    service._observations["obs"] = (
        "run-1", observation,
        [{"automation_id": "submit", "control_type": "Button", "password": False}],
    )
    action = {
        "action_id": "act", "observation_id": "obs", "observation_revision": 0,
        "target": asdict(target), "kind": "invoke", "effect": "external",
        "selector": {"automation_id": "submit", "control_type": "Button"},
        "postcondition": {"tree_changed": True},
    }
    try:
        service.interact(action, run_id="run-1", approval_verified=False)
    except PermissionError as exc:
        assert "exact bound approval" in str(exc)
    else:
        raise AssertionError("external action executed without approval")
    monkeypatch.setattr(service.broker, "request", lambda method, params: {
        "method": method,
        "postcondition_met": True,
        "after_observation": {**asdict(observation), "observation_id": "obs-2", "tree_hash": "b" * 64},
    })
    try:
        assert service.interact(action, run_id="run-1", approval_verified=True)["method"] == "interact"
    finally:
        service.close_run("run-1")


def test_model_vision_capability_fails_closed_when_metadata_is_unavailable(monkeypatch):
    service = OllamaService()

    def unavailable(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr("urllib.request.urlopen", unavailable)
    assert service.model_supports_vision("any-model") is False


def test_only_vision_models_receive_local_capture_bytes(tmp_path, monkeypatch):
    capture = tmp_path / "capture.png"
    capture.write_bytes(b"small-png")
    seen = []

    def fake_stream(request):
        seen.append(request.messages)
        yield {"type": "message", "content": "done", "message": {"role": "assistant", "content": "done"}}

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream)
    monkeypatch.setattr(ollama_service, "model_supports_vision", lambda _model=None: True)
    list(CopilotReActAgent(max_turns=1).run_stream(
        "inspect this window",
        ctx=CopilotToolContext(mode="act", screen_capture_path=str(capture)),
        model="vision-test",
    ))
    assert any(message.get("images") for message in seen[-1])

    monkeypatch.setattr(ollama_service, "model_supports_vision", lambda _model=None: False)
    list(CopilotReActAgent(max_turns=1).run_stream(
        "inspect this window",
        ctx=CopilotToolContext(mode="act", screen_capture_path=str(capture)),
        model="text-test",
    ))
    assert not any(message.get("images") for message in seen[-1])


def test_api_and_copilot_forward_actual_run_id_to_shared_service(monkeypatch):
    calls = []

    class FakeService:
        def inspect(self, target, *, run_id):
            calls.append((target, run_id))
            return {"observation": {"observation_id": "safe"}, "elements": []}

    shared = FakeService()
    monkeypatch.setattr("backend.api.desktop.desktop_service", shared)
    monkeypatch.setattr("backend.desktop.service.desktop_service", shared)

    assert inspect_desktop_window(InspectRequest(target={"hwnd": 1}, run_id="api-run"))["observation"]
    observation, _ = validate_and_execute_copilot_tool(
        "inspect_desktop_window", {"target": {"hwnd": 2}}, {"task_id": "copilot-run"}
    )
    assert observation["ok"] is True
    assert calls == [({"hwnd": 1}, "api-run"), ({"hwnd": 2}, "copilot-run")]


def test_registered_desktop_handlers_do_not_reach_broker_directly():
    import backend.agent.copilot_tools as tools

    source = "\n".join(inspect.getsource(getattr(tools, name)) for name in (
        "_handle_list_desktop_windows",
        "_handle_inspect_desktop_window",
        "_handle_capture_desktop_window",
        "_handle_interact_desktop_element",
        "_handle_wait_for_desktop_state",
    ))
    assert "DesktopBroker" not in source
    assert "backend.desktop.service" in source
