from __future__ import annotations

import json

import pytest

import backend.agent.copilot_agent as copilot_module
from backend.agent.copilot_agent import CopilotReActAgent
from backend.agent.file_effects import FileEffectCoordinator
from backend.agent.permissions import workspace_registry
from backend.core.run_events import RunExecutionManager
from backend.intelligence.ollama_service import ollama_service


def _payload() -> dict:
    return {
        "query": "continue",
        "mode": "act",
        "dataset_version": "v1",
        "workspace_fingerprint": "policy-a",
        "agent_state": {
            "next_turn": 1,
            "messages": [
                {"role": "system", "content": "safe"},
                {"role": "user", "content": "continue"},
            ],
            "executed_tool_logs": [],
        },
    }


def _claim(manager: RunExecutionManager, run_id: str, checkpoint_id: str) -> dict:
    return manager.claim_resume(
        run_id,
        checkpoint_id=checkpoint_id,
        idempotency_key="resume-once",
        expected_dataset_version="v1",
        expected_workspace_fingerprint="policy-a",
    )


def test_crash_before_dispatch_returns_checkpoint_to_paused(tmp_path):
    directory = tmp_path / "checkpoints"
    manager = RunExecutionManager(checkpoint_dir=directory)
    public = manager.save_resume_checkpoint("run-before", _payload())
    _claim(manager, "run-before", public["checkpoint_id"])

    restarted = RunExecutionManager(checkpoint_dir=directory)
    assert restarted.load_resume_checkpoint("run-before")["status"] == "paused"


def test_uncertain_consequential_dispatch_requires_attention_after_restart(tmp_path):
    directory = tmp_path / "checkpoints"
    manager = RunExecutionManager(checkpoint_dir=directory)
    public = manager.save_resume_checkpoint("run-uncertain", _payload())
    owner = _claim(manager, "run-uncertain", public["checkpoint_id"])["owner_id"]
    manager.prepare_tool_dispatch(
        "run-uncertain",
        owner,
        tool_call_id="call-1",
        tool_name="edit_file",
        arguments={"path": "x.txt", "content": "changed"},
        effect_class="consequential",
        idempotency_key="stable-key",
    )

    restarted = RunExecutionManager(checkpoint_dir=directory)
    recovered = restarted.load_resume_checkpoint("run-uncertain")
    assert recovered["status"] == "needs_attention"
    assert recovered["recovery"]["code"] == "TOOL_OUTCOME_UNCERTAIN"
    assert recovered["recovery"]["tool_calls"][0]["tool_call_id"] == "call-1"
    with pytest.raises(RuntimeError, match="not paused"):
        restarted.claim_resume(
            "run-uncertain",
            checkpoint_id=public["checkpoint_id"],
            idempotency_key="unsafe-retry",
        )


def test_changed_call_identity_and_tampered_ledger_fail_closed(tmp_path):
    directory = tmp_path / "checkpoints"
    manager = RunExecutionManager(checkpoint_dir=directory)
    public = manager.save_resume_checkpoint("run-tamper", _payload())
    owner = _claim(manager, "run-tamper", public["checkpoint_id"])["owner_id"]
    manager.prepare_tool_dispatch(
        "run-tamper",
        owner,
        tool_call_id="call-1",
        tool_name="edit_file",
        arguments={"path": "x.txt", "content": "one"},
        effect_class="consequential",
        idempotency_key="stable-key",
    )
    with pytest.raises(ValueError, match="identity changed"):
        manager.prepare_tool_dispatch(
            "run-tamper",
            owner,
            tool_call_id="call-1",
            tool_name="edit_file",
            arguments={"path": "x.txt", "content": "two"},
            effect_class="consequential",
            idempotency_key="stable-key",
        )

    path = directory / "run-tamper.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["tool_outcomes"]["call-1"]["tool_name"] = "delete_file"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="ledger integrity"):
        manager.load_resume_checkpoint("run-tamper")
    restarted = RunExecutionManager(checkpoint_dir=directory)
    with pytest.raises(ValueError, match="ledger integrity"):
        restarted.load_resume_checkpoint("run-tamper")


def test_committed_result_is_injected_after_crash_without_reexecution(tmp_path, monkeypatch):
    directory = tmp_path / "checkpoints"
    manager = RunExecutionManager(checkpoint_dir=directory)
    public = manager.save_resume_checkpoint("run-commit", _payload())
    claim = _claim(manager, "run-commit", public["checkpoint_id"])
    owner = claim["owner_id"]
    invocations = {"count": 0}

    def fake_execute(_name, _arguments, _context):
        invocations["count"] += 1
        return {"ok": True, "summary": "edited once", "effect_id": "effect-1"}, {}

    monkeypatch.setattr(copilot_module, "validate_and_execute_copilot_tool", fake_execute)

    def before(**kwargs):
        return manager.prepare_tool_dispatch("run-commit", owner, **kwargs)

    def commit_then_crash(**kwargs):
        manager.commit_tool_outcome("run-commit", owner, **kwargs)
        raise RuntimeError("simulated crash after outcome write")

    with pytest.raises(RuntimeError, match="simulated crash"):
        list(CopilotReActAgent(max_turns=1).run_stream(
            "continue",
            mode="act",
            approved_tool_calls=[{
                "id": "call-1",
                "name": "edit_file",
                "arguments": {"path": "x.txt", "content": "changed"},
            }],
            task_id="run-commit",
            resume_checkpoint=claim["checkpoint"]["payload"]["agent_state"],
            before_tool_dispatch=before,
            after_tool_dispatch=commit_then_crash,
        ))
    assert invocations["count"] == 1

    restarted = RunExecutionManager(checkpoint_dir=directory)
    assert restarted.load_resume_checkpoint("run-commit")["status"] == "paused"
    recovered_claim = restarted.claim_resume(
        "run-commit",
        checkpoint_id=public["checkpoint_id"],
        idempotency_key="resume-after-crash",
        expected_dataset_version="v1",
        expected_workspace_fingerprint="policy-a",
    )
    state = recovered_claim["checkpoint"]["payload"]["agent_state"]
    assert state["executed_tool_logs"][0]["id"] == "call-1"
    assert state["executed_tool_logs"][0]["recovered"] is True

    def final_stream(_request):
        yield {
            "type": "message",
            "content": "continued safely",
            "message": {"role": "assistant", "content": "continued safely"},
            "metrics": {"model_used": "local-test"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", final_stream)
    events = list(CopilotReActAgent(max_turns=1).run_stream(
        "continue",
        mode="act",
        model="local-test",
        task_id="run-commit",
        resume_checkpoint=state,
    ))
    assert invocations["count"] == 1
    assert not any(item.get("type") == "tool_call" for item in events)


def test_failed_resume_with_dispatching_consequential_call_is_not_reopened(tmp_path):
    manager = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    public = manager.save_resume_checkpoint("run-fail", _payload())
    owner = _claim(manager, "run-fail", public["checkpoint_id"])["owner_id"]
    manager.prepare_tool_dispatch(
        "run-fail",
        owner,
        tool_call_id="call-1",
        tool_name="move_file",
        arguments={"source": "a", "destination": "b"},
        effect_class="consequential",
        idempotency_key="move-once",
    )
    result = manager.finish_resume("run-fail", owner, consumed=False)
    assert result["status"] == "needs_attention"
    assert manager.load_resume_checkpoint("run-fail")["status"] == "needs_attention"


def test_run_undo_dispatches_file_effects_to_durable_coordinator(tmp_path, monkeypatch, request):
    workspace_registry.clear()
    request.addfinalizer(workspace_registry.clear)
    workspace_registry.authorize_workspace(str(tmp_path))
    state_root = tmp_path / ".datapilot"
    workspace_file = tmp_path / "report.txt"
    workspace_file.write_text("before", encoding="utf-8")
    coordinator = FileEffectCoordinator(state_root)
    prepared = coordinator.prepare(
        "edit",
        workspace_file,
        run_id="run-undo-file",
        tool_call_id="call-edit",
        canonical_args_hash="args-hash",
        idempotency_key="edit-once",
    )
    workspace_file.write_text("after", encoding="utf-8")
    coordinator.commit(prepared)

    manager = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    monkeypatch.setattr(manager, "_effect_db_for_run", lambda _run_id: state_root / "effects.db")
    assert manager.effect_summary("run-undo-file")["undo_available"] is True
    result = manager.undo_run_effects("run-undo-file")
    assert result["ok"] is True
    assert workspace_file.read_text(encoding="utf-8") == "before"
    assert result["restored"][0]["effect_id"] == prepared.effect_id
