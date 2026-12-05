from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.agent.copilot_agent import CopilotReActAgent
from backend.agent.copilot_agent import copilot_react_agent
from backend.agent.permissions import workspace_registry
from backend.main import app
from backend.core.run_events import RunExecutionManager
from backend.core.run_events import run_execution_manager
from backend.intelligence.ollama_service import ollama_service


def _payload() -> dict:
    return {
        "query": "continue safely",
        "mode": "act",
        "model": "local-test",
        "dataset_version": "v1",
        "workspace_fingerprint": "policy-a",
        "agent_state": {
            "next_turn": 2,
            "messages": [
                {"role": "system", "content": "safe"},
                {"role": "user", "content": "continue safely"},
                {"role": "tool", "name": "already_done", "tool_call_id": "call-1", "content": "{\"ok\":true}"},
            ],
            "executed_tool_logs": [{"id": "call-1", "tool": "already_done", "ok": True}],
        },
    }


def test_resume_checkpoint_survives_manager_restart_and_has_one_owner(tmp_path):
    manager = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    public = manager.save_resume_checkpoint("run-1", _payload())

    restarted = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    claim = restarted.claim_resume(
        "run-1",
        checkpoint_id=public["checkpoint_id"],
        idempotency_key="resume-once",
        expected_dataset_version="v1",
        expected_workspace_fingerprint="policy-a",
    )
    assert claim["checkpoint"]["payload"]["agent_state"]["next_turn"] == 2
    with pytest.raises(RuntimeError, match="already owned"):
        restarted.claim_resume(
            "run-1",
            checkpoint_id=public["checkpoint_id"],
            idempotency_key="racing-owner",
        )

    assert restarted.finish_resume("run-1", claim["owner_id"], consumed=True)["status"] == "consumed"
    with pytest.raises(RuntimeError, match="not paused"):
        restarted.claim_resume("run-1", checkpoint_id=public["checkpoint_id"], idempotency_key="replay")


def test_resume_checkpoint_rejects_tamper_and_stale_fingerprints(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    manager = RunExecutionManager(checkpoint_dir=checkpoint_dir)
    public = manager.save_resume_checkpoint("run-2", _payload())
    with pytest.raises(ValueError, match="Dataset version changed"):
        manager.claim_resume(
            "run-2",
            checkpoint_id=public["checkpoint_id"],
            idempotency_key="stale",
            expected_dataset_version="v2",
        )

    path = checkpoint_dir / "run-2.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["payload"]["query"] = "tampered"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        manager.load_resume_checkpoint("run-2", public["checkpoint_id"])


def test_agent_resume_uses_prior_tool_result_without_replaying_it(monkeypatch):
    captured = []

    def fake_stream(request):
        captured.append(request)
        yield {
            "type": "message",
            "content": "continued",
            "message": {"role": "assistant", "content": "continued"},
            "metrics": {"model_used": "local-test"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream)
    events = list(CopilotReActAgent(max_turns=3).run_stream(
        "continue safely",
        mode="act",
        model="local-test",
        resume_checkpoint=_payload()["agent_state"],
    ))

    assert captured
    assert any(m.get("tool_call_id") == "call-1" for m in captured[0].messages)
    assert not any(event.get("type") in {"tool_call", "tool_result"} for event in events)
    assert events[-1]["result"]["response"] == "continued"


def test_resume_endpoint_streams_same_run_and_consumes_checkpoint(tmp_path, monkeypatch):
    import hashlib

    old_dir = run_execution_manager._checkpoint_dir
    run_execution_manager._checkpoint_dir = tmp_path / "global-checkpoints"
    policy_snapshot = {
        "workspace": None,
        "authorized": workspace_registry.get_authorized_workspaces(),
        "policy": str(getattr(workspace_registry, "policy", "review")),
    }
    fingerprint = hashlib.sha256(json.dumps(policy_snapshot, sort_keys=True, default=str).encode()).hexdigest()
    run_id = "resume-api-run"
    public = run_execution_manager.save_resume_checkpoint(run_id, {
        **_payload(),
        "workspace_path": None,
        "workspace_fingerprint": fingerprint,
        "history": [],
        "context": {},
        "context_references": [],
        "dataset_id": None,
    })

    def fake_run_stream(*_args, **kwargs):
        assert kwargs["resume_checkpoint"]["executed_tool_logs"][0]["id"] == "call-1"
        yield {"type": "final", "status": "SUCCEEDED", "decision": "converse", "response": "resumed", "model_used": "local-test"}

    monkeypatch.setattr(copilot_react_agent, "run_stream", fake_run_stream)
    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/runs/{run_id}/resume",
                json={"checkpoint_id": public["checkpoint_id"], "idempotency_key": "resume-api-once"},
            )
        assert response.status_code == 200
        assert '"run_id": "resume-api-run"' in response.text
        assert run_execution_manager.load_resume_checkpoint(run_id)["status"] == "consumed"
    finally:
        run_execution_manager._checkpoint_dir = old_dir
