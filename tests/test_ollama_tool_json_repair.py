"""Adversarial tests for grammar-constrained tool-call JSON repair."""

from __future__ import annotations

import json
import urllib.request

import pytest

from backend.intelligence import ollama_service as service_module
from backend.intelligence.ollama_service import OllamaRequest, ollama_service

TOOL_SCHEMA = [{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}]


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize(
    "content",
    [
        '{"tool": "read_file", "arguments": {"path": "a.txt"',
        "```json\n{broken",
        "<tool_call>{bad json}</tool_call>",
        '{"rows": 3}',
        '["not", "an", "envelope"]',
    ],
)
def test_broken_tool_output_detected(content):
    assert ollama_service._looks_like_broken_tool_output(content) is True


@pytest.mark.parametrize(
    "content",
    [
        "",
        "Here is your answer in plain prose.",
        '{"answer": "42"}',
        '{"response": "done"}',
    ],
)
def test_valid_output_not_flagged(content):
    assert ollama_service._looks_like_broken_tool_output(content) is False


def test_repair_accepts_only_live_tool_names(monkeypatch):
    body = {"message": {"content": json.dumps({
        "tool_calls": [
            {"name": "read_file", "arguments": {"path": "a.txt"}},
            {"name": "rm_rf_everything", "arguments": {}},
        ]
    })}}
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeResponse(body))

    calls, answer = ollama_service._repair_tool_json(
        model="fake-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOL_SCHEMA,
        broken_content="{bad",
        timeout_sec=5,
    )
    assert [c["function"]["name"] for c in calls] == ["read_file"]
    assert calls[0]["function"]["arguments"] == {"path": "a.txt"}
    assert answer == ""


def test_repair_returns_answer_when_no_tool_calls(monkeypatch):
    body = {"message": {"content": json.dumps({"answer": "nothing to do"})}}
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeResponse(body))

    calls, answer = ollama_service._repair_tool_json(
        model="fake-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOL_SCHEMA,
        broken_content="{bad",
        timeout_sec=5,
    )
    assert calls == []
    assert answer == "nothing to do"


def test_repair_survives_garbage_json(monkeypatch):
    body = {"message": {"content": "not json at all"}}
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeResponse(body))

    calls, answer = ollama_service._repair_tool_json(
        model="fake-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOL_SCHEMA,
        broken_content="{bad",
        timeout_sec=5,
    )
    assert calls == [] and answer == ""


def test_repair_network_failure_fails_closed(monkeypatch):
    def _boom(req, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    calls, answer = ollama_service._repair_tool_json(
        model="fake-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOL_SCHEMA,
        broken_content="{bad",
        timeout_sec=1,
    )
    assert calls == [] and answer == ""


def test_chat_with_tools_repairs_malformed_tool_envelope(monkeypatch):
    responses = [
        {"message": {"content": '{"tool": "read_file", "arguments": {"path": "a.txt"'}},
        {"message": {"content": json.dumps({"tool_calls": [{"name": "read_file", "arguments": {"path": "a.txt"}}]})}},
    ]
    calls = {"n": 0}

    def _urlopen(req, timeout=None):
        payload = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return _FakeResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen)

    request = OllamaRequest(
        prompt="read a.txt",
        messages=[{"role": "user", "content": "read a.txt"}],
        tools=TOOL_SCHEMA,
        model="fake-model",
        timeout_sec=5,
    )
    result = ollama_service.chat_with_tools(request)
    assert result.success is True
    assert calls["n"] == 2
    assert [c["function"]["name"] for c in result.tool_calls] == ["read_file"]
    assert result.tool_calls[0]["function"]["arguments"] == {"path": "a.txt"}
