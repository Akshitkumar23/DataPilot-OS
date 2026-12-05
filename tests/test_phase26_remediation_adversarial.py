"""Independent hostile acceptance checks for Phase 26 remediation."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from backend.agent import tools
from backend.agent.command_broker import command_broker
from backend.agent.command_manifest import CommandLimits, CommandManifest
from backend.agent.file_effects import FileEffectCoordinator
from backend.agent.effect_journal import EffectJournal
from backend.agent.windows_native import WindowsNativeUnavailable, run_trusted_helper
from backend.agent.orchestrator import TaskOrchestrator
from backend.agent.planner import WorkspaceTaskPlan
from backend.agent.copilot_tools import _handle_workspace_tool
from backend.agent.mcp_bridge import MCPBridgeError, _StdioMCPSession
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.core.run_events import RunExecutionManager
from backend.desktop.contracts import Bounds, DesktopObservation, DesktopWindowRef
from backend.desktop.policy import DesktopLease
from backend.desktop.service import DesktopService
from backend.desktop.broker import DesktopBroker


def _minimal_env() -> dict[str, str]:
    return {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT")
        if key in os.environ
    }


@pytest.fixture(autouse=True)
def _reset_singletons():
    workspace_registry.clear()
    yield
    owner = DesktopLease.owner()
    if owner:
        DesktopLease.release(owner)
    workspace_registry.clear()


def test_real_tool_chain_undo_survives_manager_restart_and_is_one_shot(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPILOT_EFFECT_DB", str(tmp_path / ".datapilot" / "effects.db"))
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    run_id = "hostile-file-run"

    created = tools.create_file(str(tmp_path / "a.txt"), "one", task_id=run_id, tool_call_id="create")
    patched = tools.apply_file_patch(str(tmp_path / "a.txt"), "two", task_id=run_id, tool_call_id="patch")
    edited = tools.edit_file(str(tmp_path / "a.txt"), "two", "three", task_id=run_id, tool_call_id="edit")
    moved = tools.move_file(str(tmp_path / "a.txt"), str(tmp_path / "b.txt"), task_id=run_id, tool_call_id="move")
    assert all(result.success and result.metadata.get("effect_id") for result in (created, patched, edited, moved))

    restarted = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    summary = restarted.effect_summary(run_id)
    assert summary["undo_available"] is True and summary["reversible"] == 4
    undone = restarted.undo_run_effects(run_id)
    assert undone["ok"] is True
    assert not (tmp_path / "a.txt").exists() and not (tmp_path / "b.txt").exists()
    consumed = restarted.undo_run_effects(run_id)
    assert consumed["ok"] is True and consumed["already_consumed"] is True


def test_tool_effect_tamper_is_never_overwritten_after_restart(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    target = tmp_path / "report.txt"
    target.write_text("before", encoding="utf-8")
    result = tools.apply_file_patch(str(target), "after", task_id="tamper-run", tool_call_id="patch")
    assert result.success
    target.write_text("external-owner-change", encoding="utf-8")
    with pytest.raises(Exception, match="diverged"):
        FileEffectCoordinator(tmp_path / ".datapilot").rollback(
            result.metadata["effect_id"], authorized_roots=[tmp_path]
        )
    assert target.read_text(encoding="utf-8") == "external-owner-change"


def test_delete_undo_survives_manager_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPILOT_EFFECT_DB", str(tmp_path / ".datapilot" / "effects.db"))
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    target = tmp_path / "must-return.txt"
    target.write_text("important", encoding="utf-8")
    deleted = tools.delete_file(
        str(target), explicit_confirmed=True, workspace_path=str(tmp_path), run_id="delete-run"
    )
    assert deleted.success and not target.exists()
    restarted = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    restored = restarted.undo_run_effects("delete-run")
    assert restored["ok"] is True
    assert target.read_text(encoding="utf-8") == "important"


def _resume_payload() -> dict:
    return {
        "query": "continue",
        "mode": "act",
        "dataset_version": "v1",
        "workspace_fingerprint": "scope-a",
        "agent_state": {"next_turn": 1, "messages": [], "executed_tool_logs": []},
    }


def test_restart_never_reopens_uncertain_consequential_dispatch(tmp_path):
    directory = tmp_path / "checkpoints"
    manager = RunExecutionManager(checkpoint_dir=directory)
    public = manager.save_resume_checkpoint("uncertain", _resume_payload())
    claim = manager.claim_resume(
        "uncertain", checkpoint_id=public["checkpoint_id"], idempotency_key="resume-1",
        expected_dataset_version="v1", expected_workspace_fingerprint="scope-a",
    )
    manager.prepare_tool_dispatch(
        "uncertain", claim["owner_id"], tool_call_id="call-send", tool_name="external_submit",
        arguments={"target": "remote"}, effect_class="consequential", idempotency_key="send-once",
    )
    restarted = RunExecutionManager(checkpoint_dir=directory)
    recovered = restarted.load_resume_checkpoint("uncertain")
    assert recovered["status"] == "needs_attention"
    with pytest.raises(RuntimeError, match="not paused"):
        restarted.claim_resume(
            "uncertain", checkpoint_id=public["checkpoint_id"], idempotency_key="replay-attempt"
        )


class _Broker:
    def __init__(self):
        self.sequence = 0
        self.interactions = 0

    @staticmethod
    def target() -> DesktopWindowRef:
        return DesktopWindowRef(
            hwnd=300, pid=301, process_started_at=100.0,
            executable_path=r"C:\Program Files\Example\app.exe", executable_sha256=None,
            title_snapshot="Example", bounds=Bounds(0, 0, 600, 400), monitor_id="m1",
            dpi_x=96, dpi_y=96, integrity_level="medium",
        )

    def observation(self):
        self.sequence += 1
        return asdict(DesktopObservation(
            observation_id=f"obs-{self.sequence}", revision=self.sequence, window=self.target(),
            tree_hash=f"{self.sequence:064x}", observed_at=time.time(),
        ))

    def request(self, method, _params):
        if method == "inspect_window":
            return {"observation": self.observation(), "elements": [{"automation_id": "go", "control_type": "Button", "password": False}]}
        if method == "interact":
            self.interactions += 1
            return {"executed": True, "postcondition_met": True, "after_observation": self.observation()}
        if method == "wait_for_state":
            return {"matched": False}
        raise AssertionError(method)


def _desktop_action(observation):
    return {
        "action_id": f"a-{observation['revision']}",
        "observation_id": observation["observation_id"],
        "observation_revision": observation["revision"],
        "target": observation["window"],
        "kind": "invoke", "effect": "reversible",
        "selector": {"automation_id": "go", "control_type": "Button"},
        "postcondition": {"tree_changed": True},
    }


def test_desktop_owner_and_ninth_action_block_before_worker_input(tmp_path):
    broker = _Broker()
    service = DesktopService(broker=broker, state_path=tmp_path / "desktop.json")
    first = service.inspect(asdict(broker.target()), run_id="owner")["observation"]
    service.interact(_desktop_action(first), run_id="owner", approval_verified=True)
    other = service.inspect(asdict(broker.target()), run_id="intruder")["observation"]
    with pytest.raises(PermissionError, match="owned by another run"):
        service.interact(_desktop_action(other), run_id="intruder", approval_verified=True)
    for _ in range(7):
        observed = service.inspect(asdict(broker.target()), run_id="owner")["observation"]
        service.interact(_desktop_action(observed), run_id="owner", approval_verified=True)
    observed = service.inspect(asdict(broker.target()), run_id="owner")["observation"]
    with pytest.raises(PermissionError, match="count budget"):
        service.interact(_desktop_action(observed), run_id="owner", approval_verified=True)
    assert broker.interactions == 8


def test_desktop_no_progress_and_bad_postcondition_fail_closed(tmp_path):
    broker = _Broker()
    service = DesktopService(broker=broker, state_path=tmp_path / "desktop.json")
    observed = service.inspect(asdict(broker.target()), run_id="stalled")["observation"]
    service.wait({"target": observed["window"], "timeout_seconds": 0.1}, run_id="stalled")
    service.wait({"target": observed["window"], "timeout_seconds": 0.1}, run_id="stalled")
    with pytest.raises(PermissionError, match="no progress"):
        service.interact(_desktop_action(observed), run_id="stalled", approval_verified=True)

    service.close_run("stalled", status="cancelled")
    fresh = service.inspect(asdict(broker.target()), run_id="bad-postcondition")["observation"]
    bad = _desktop_action(fresh)
    bad["postcondition"] = {"looks": "good"}
    with pytest.raises(ValueError, match="postcondition"):
        service.interact(bad, run_id="bad-postcondition", approval_verified=True)


def test_executable_hash_drift_and_unapproved_mcp_fail_before_launch(tmp_path):
    executable = tmp_path / "python-copy.exe"
    executable.write_bytes(Path(sys.executable).read_bytes())
    manifest = CommandManifest.create(
        executable=str(executable), argv=(str(executable), "-V"), cwd=str(tmp_path), env=_minimal_env()
    )
    executable.write_bytes(executable.read_bytes() + b"changed")
    with pytest.raises(Exception, match="changed after"):
        manifest.validate()

    session = _StdioMCPSession("hostile", sys.executable, ["-V"], str(tmp_path), _minimal_env())
    with pytest.raises(MCPBridgeError, match="MCP_ISOLATION_UNAVAILABLE"):
        session._spawn()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object and Low Integrity contract")
def test_live_reduced_child_is_job_owned_and_low_integrity(tmp_path):
    manifest = CommandManifest.create(
        executable=sys.executable,
        argv=(sys.executable, "-c", "print('bounded')"),
        cwd=str(tmp_path), read_paths=(str(tmp_path),), env=_minimal_env(),
        limits=CommandLimits(timeout_seconds=10, memory_limit_bytes=256 * 1024 * 1024, max_processes=2),
    )
    result = command_broker.run(manifest, allow_reduced_isolation=True)
    assert result.ok and result.job_enforced
    assert result.isolation_mode == "reduced_isolation"
    assert "low integrity" in (result.warning or "").lower()


def test_process_launchers_are_broker_owned_or_disabled():
    root = Path(__file__).parents[1]
    assert "subprocess.Popen(" not in (root / "backend/agent/mcp_bridge.py").read_text(encoding="utf-8")
    assert "subprocess.Popen(" not in (root / "backend/desktop/broker.py").read_text(encoding="utf-8")
    assert "subprocess.Popen(" not in (root / "backend/intelligence/ollama_service.py").read_text(encoding="utf-8")
    legacy = (root / "modules/execution_engine.py").read_text(encoding="utf-8")
    assert "OS_ISOLATION_REQUIRED" in legacy


def test_create_undo_removes_only_agent_created_empty_parents(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPILOT_EFFECT_DB", str(tmp_path / ".datapilot" / "effects.db"))
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    target = tmp_path / "new" / "deep" / "file.txt"
    result = tools.create_file(str(target), "data", task_id="parent-run", tool_call_id="create")
    assert result.success
    manager = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    assert manager.undo_run_effects("parent-run")["ok"] is True
    assert not target.exists()
    assert not (tmp_path / "new" / "deep").exists()
    assert not (tmp_path / "new").exists()


def test_failed_create_abandons_journal_and_cleans_temp_and_parents(tmp_path, monkeypatch):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    target = tmp_path / "failed" / "deep" / "file.txt"
    original_replace = tools.os.replace

    def fail_target_replace(source, destination):
        if Path(destination) == target:
            raise OSError("forced atomic replace failure")
        return original_replace(source, destination)

    monkeypatch.setattr(tools.os, "replace", fail_target_replace)
    result = tools.create_file(str(target), "attempted", task_id="failed-create", tool_call_id="create")
    assert result.success is False and result.error_code == "WRITE_ERROR"
    assert not target.exists() and not (tmp_path / "failed").exists()
    assert not list(tmp_path.rglob(".tmp_*"))
    records = EffectJournal(tmp_path / ".datapilot" / "effects.db").list_for_run("failed-create")
    assert len(records) == 1 and records[0]["state"] == "ABANDONED"


def test_failed_create_cleanup_error_requires_attention(tmp_path, monkeypatch):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    target = tmp_path / "cleanup-denied" / "deep" / "file.txt"
    original_replace = tools.os.replace
    original_rmdir = Path.rmdir

    def fail_target_replace(source, destination):
        if Path(destination) == target:
            raise OSError("forced atomic replace failure")
        return original_replace(source, destination)

    def deny_generated_parent(path):
        if path == target.parent:
            raise PermissionError("forced parent cleanup denial")
        return original_rmdir(path)

    monkeypatch.setattr(tools.os, "replace", fail_target_replace)
    monkeypatch.setattr(Path, "rmdir", deny_generated_parent)
    result = tools.create_file(str(target), "attempted", task_id="cleanup-denied", tool_call_id="create")
    assert result.success is False and result.error_code == "WRITE_ERROR"
    assert not target.exists() and target.parent.is_dir()
    assert not list(tmp_path.rglob(".tmp_*"))
    records = EffectJournal(tmp_path / ".datapilot" / "effects.db").list_for_run("cleanup-denied")
    assert len(records) == 1 and records[0]["state"] == "NEEDS_ATTENTION"


def test_failed_move_abandons_journal_and_cleans_created_parents(tmp_path, monkeypatch):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    source = tmp_path / "source.txt"
    target = tmp_path / "failed-move" / "deep" / "target.txt"
    source.write_text("original", encoding="utf-8")
    monkeypatch.setattr(tools.shutil, "move", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("forced move failure")))
    result = tools.move_file(str(source), str(target), task_id="failed-move", tool_call_id="move")
    assert result.success is False and result.error_code == "MOVE_ERROR"
    assert source.read_text(encoding="utf-8") == "original" and not target.exists()
    assert not (tmp_path / "failed-move").exists()
    records = EffectJournal(tmp_path / ".datapilot" / "effects.db").list_for_run("failed-move")
    assert len(records) == 1 and records[0]["state"] == "ABANDONED"


def test_orchestrator_rollback_uses_durable_conflict_checks(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    run_id = "orchestrator-durable"
    plan = WorkspaceTaskPlan(task_id=run_id, objective="safe edit", workspace_path=str(tmp_path))
    orchestrator = TaskOrchestrator()
    orchestrator.register_plan(plan)
    target = tmp_path / "report.txt"
    created = tools.create_file(str(target), "agent", task_id=run_id, tool_call_id="create")
    assert created.success
    target.write_text("external-change", encoding="utf-8")
    assert orchestrator.rollback_task(run_id) is False
    assert target.read_text(encoding="utf-8") == "external-change"


def test_tampered_effect_paths_fail_integrity_before_rollback(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    target = tmp_path / "safe.txt"
    result = tools.create_file(str(target), "safe", task_id="integrity-run", tool_call_id="create")
    assert result.success
    db_path = tmp_path / ".datapilot" / "effects.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE effect_items SET source_path=? WHERE effect_id=?",
            (str(tmp_path / "other.txt"), result.metadata["effect_id"]),
        )
    with pytest.raises(Exception, match="integrity"):
        FileEffectCoordinator(tmp_path / ".datapilot").rollback(
            result.metadata["effect_id"], authorized_roots=[tmp_path]
        )
    assert target.read_text(encoding="utf-8") == "safe"


def test_control_plane_is_denied_and_undo_rechecks_current_authorization(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    control_file = tmp_path / ".datapilot" / "mcp_servers.json"
    denied = tools.create_file(str(control_file), "{}", task_id="control-plane")
    assert denied.success is False
    assert not control_file.exists()

    target = tmp_path / "ordinary.txt"
    created = tools.create_file(str(target), "safe", task_id="auth-run", tool_call_id="create")
    assert created.success
    workspace_registry.clear()
    with pytest.raises(Exception, match="authorized roots|authorized scope"):
        FileEffectCoordinator(tmp_path / ".datapilot").rollback(
            created.metadata["effect_id"], authorized_roots=[]
        )
    assert target.read_text(encoding="utf-8") == "safe"


def test_tampered_created_parent_metadata_cannot_redirect_cleanup(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    target = tmp_path / "made" / "file.txt"
    protected_empty = tmp_path / "keep-empty"
    protected_empty.mkdir()
    result = tools.create_file(str(target), "safe", task_id="parent-integrity", tool_call_id="create")
    assert result.success
    db_path = tmp_path / ".datapilot" / "effects.db"
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT metadata_json FROM effect_items WHERE effect_id=?",
            (result.metadata["effect_id"],),
        ).fetchone()
        metadata = json.loads(row[0])
        metadata["created_parents"] = [str(protected_empty)]
        conn.execute(
            "UPDATE effect_items SET metadata_json=? WHERE effect_id=?",
            (json.dumps(metadata), result.metadata["effect_id"]),
        )
    with pytest.raises(Exception, match="integrity"):
        FileEffectCoordinator(tmp_path / ".datapilot").rollback(
            result.metadata["effect_id"], authorized_roots=[tmp_path]
        )
    assert target.exists() and protected_empty.is_dir()


def test_copilot_forwards_exact_tool_identity_into_effect_journal(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    args_hash = "a" * 64
    observation, _ = _handle_workspace_tool(
        "create_file", {"path": "copilot-created.txt", "content": "x"},
        {
            "workspace_path": str(tmp_path), "act_approved": True,
            "task_id": "copilot-run", "run_id": "copilot-run",
            "tool_call_id": "call-1", "canonical_args_hash": args_hash,
            "idempotency_key": "copilot-run:call-1",
        }, is_mutating=True,
    )
    assert observation["ok"] is True
    records = EffectJournal(tmp_path / ".datapilot" / "effects.db").list_for_run("copilot-run")
    assert len(records) == 1 and records[0]["manifest_hash"] == args_hash
    metadata = json.loads(records[0]["items"][0]["metadata_json"])
    assert metadata["tool_call_id"] == "call-1"
    assert metadata["idempotency_key"] == "copilot-run:call-1"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows trusted-helper identity contract")
def test_trusted_helper_rejects_path_shadowing(tmp_path, monkeypatch):
    shadow = tmp_path / "git.exe"
    shadow.write_bytes(b"not a trusted git executable")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    with pytest.raises(WindowsNativeUnavailable, match="protected install roots"):
        run_trusted_helper(["git", "--version"], cwd=str(tmp_path))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop broker contract")
def test_desktop_worker_ignores_cwd_module_shadow(tmp_path, monkeypatch):
    shadow = tmp_path / "backend" / "desktop"
    shadow.mkdir(parents=True)
    (shadow / "worker.py").write_text("raise RuntimeError('shadow executed')", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    broker = DesktopBroker(timeout_seconds=10)
    try:
        assert broker.request("ping")["protocol_version"]
    finally:
        broker.close(force=True)

