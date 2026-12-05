"""Requirement-driven hostile checks for Phase 26 trust boundaries.

These tests intentionally use public contracts rather than mirroring private
branches.  They exercise seams where an otherwise-correct subsystem can be
misused by stale, forged, concurrent, or over-budget input.
"""

from __future__ import annotations

import dataclasses
import asyncio
import json
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException

from backend.agent.command_manifest import CommandManifest, CommandManifestError
from backend.agent.effect_journal import EffectJournal
from backend.agent.permissions import (
    AgentPolicy,
    BoundApproval,
    CapabilityGrant,
    CapabilityType,
    PermissionDeniedError,
    WorkspaceRegistry,
    hash_tool_arguments,
)
from backend.agent.quarantine import QuarantineError, QuarantineManager
from backend.agent.windows_sandbox import SandboxUnavailableError
from backend.core.dataset_access import MaterializationBudgetExceeded, MaterializationPolicy
from backend.core.dataset_handle import DatasetHandle, source_fingerprint
from backend.core.run_events import RunExecutionManager
from backend.desktop.capture import CaptureError, CaptureGrantRegistry, TargetCaptureService
from backend.desktop.contracts import (
    ActionKind,
    Bounds,
    DesktopAction,
    DesktopObservation,
    DesktopSelector,
    DesktopWindowRef,
    EffectClass,
)
from backend.desktop.policy import DesktopPolicy, PolicyDecision
from backend.desktop.uia import UIAAdapter
from backend.api.desktop import InteractRequest, interact_desktop_element
from backend.api.production import ProductionExecuteRequest, execute_production


def _window(**changes) -> DesktopWindowRef:
    values = {
        "hwnd": 101,
        "pid": 202,
        "process_started_at": time.time() - 10,
        "executable_path": r"C:\Program Files\Example\app.exe",
        "executable_sha256": "a" * 64,
        "title_snapshot": "Document",
        "bounds": Bounds(100, 50, 900, 650),
        "monitor_id": "display-2",
        "dpi_x": 144,
        "dpi_y": 144,
        "integrity_level": "medium",
    }
    values.update(changes)
    return DesktopWindowRef(**values)


def _observation(target: DesktopWindowRef | None = None, **changes) -> DesktopObservation:
    values = {
        "observation_id": "obs-hostile",
        "revision": 7,
        "window": target or _window(),
        "tree_hash": "b" * 64,
        "observed_at": time.time(),
    }
    values.update(changes)
    return DesktopObservation(**values)


def _action(observation: DesktopObservation, **changes) -> DesktopAction:
    values = {
        "action_id": "act-hostile",
        "observation_id": observation.observation_id,
        "observation_revision": observation.revision,
        "target": observation.window,
        "kind": ActionKind.SET_VALUE,
        "effect": EffectClass.REVERSIBLE,
        "selector": DesktopSelector(automation_id="field", control_type="Edit"),
        "value": "new value",
        "postcondition": {"value": "new value"},
    }
    values.update(changes)
    return DesktopAction(**values)


@pytest.mark.parametrize("bad_payload", ["[]", "null", "{broken-json"])
def test_permission_state_corruption_never_enables_autonomy(tmp_path, monkeypatch, bad_payload):
    monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path))
    (tmp_path / "agent_access.json").write_text(bad_payload, encoding="utf-8")
    registry = WorkspaceRegistry()
    registry.load_settings()
    assert registry.get_policy() is AgentPolicy.REVIEW
    assert registry.get_expanded_filesystem_scope() is False
    assert registry.get_network_enabled() is False
    assert list(tmp_path.glob("agent_access.json.corrupt-*"))


def test_approval_is_bound_to_exact_arguments_and_is_one_use(tmp_path):
    registry = WorkspaceRegistry()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "allowed.txt"
    forged = workspace / "forged.txt"
    grant = registry.register_capability_grant(
        CapabilityGrant(
            grant_id="write-workspace",
            task_id="task-1",
            capability=CapabilityType.WRITE,
            scope_path=str(workspace),
        )
    )
    exact_args = {"path": str(target), "content": "approved"}
    registry.register_bound_approval(
        BoundApproval(
            token="approval-once",
            task_id="task-1",
            plan_version="v1",
            tool_id="write_file",
            arguments_hash=hash_tool_arguments(exact_args),
            grant_ids=(grant.grant_id,),
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=1),
        )
    )
    with pytest.raises(PermissionDeniedError) as mismatch:
        registry.authorize_tool_call(
            task_id="task-1",
            plan_version="v1",
            tool_id="write_file",
            normalized_args={**exact_args, "path": str(forged)},
            grant_ids=(grant.grant_id,),
            approval_token="approval-once",
        )
    assert mismatch.value.code == "APPROVAL_BINDING_MISMATCH"
    registry.authorize_tool_call(
        task_id="task-1",
        plan_version="v1",
        tool_id="write_file",
        normalized_args=exact_args,
        grant_ids=(grant.grant_id,),
        approval_token="approval-once",
    )
    with pytest.raises(PermissionDeniedError) as replay:
        registry.authorize_tool_call(
            task_id="task-1",
            plan_version="v1",
            tool_id="write_file",
            normalized_args=exact_args,
            grant_ids=(grant.grant_id,),
            approval_token="approval-once",
        )
    assert replay.value.code == "INVALID_APPROVAL"


def test_command_manifest_rejects_secret_environment_and_fake_network_scope(tmp_path):
    kwargs = dict(executable=sys.executable, argv=(sys.executable,), cwd=str(tmp_path))
    with pytest.raises(CommandManifestError, match="non-allowlisted"):
        CommandManifest.create(**kwargs, env={"OPENAI_API_KEY": "secret"})
    with pytest.raises(CommandManifestError, match="Domains cannot"):
        CommandManifest.create(**kwargs, network="none", allowed_domains=("example.com",))
    with pytest.raises(CommandManifestError, match="explicit domain"):
        CommandManifest.create(**kwargs, network="brokered", allowed_domains=())


def test_concurrent_restore_never_overwrites_or_duplicates_payload(tmp_path):
    source = tmp_path / "workspace" / "important.txt"
    source.parent.mkdir()
    source.write_text("only-copy", encoding="utf-8")
    journal = EffectJournal(tmp_path / "state" / "effects.db")
    quarantine = QuarantineManager(tmp_path / "state" / "trash", journal)
    effect_id = quarantine.quarantine(source, task_id="delete")['effect_id']
    barrier = threading.Barrier(2)
    outcomes: list[str] = []

    def restore() -> None:
        barrier.wait()
        try:
            quarantine.restore(effect_id, authorized_roots=[tmp_path / "workspace"])
            outcomes.append("restored")
        except (QuarantineError, FileNotFoundError, OSError, RuntimeError):
            outcomes.append("rejected")

    first = threading.Thread(target=restore)
    second = threading.Thread(target=restore)
    first.start()
    second.start()
    first.join()
    second.join()
    assert outcomes.count("restored") == 1
    assert outcomes.count("rejected") == 1
    assert source.read_text(encoding="utf-8") == "only-copy"


def test_tampered_checkpoint_cannot_win_resume_race(tmp_path):
    manager = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    public = manager.save_resume_checkpoint(
        "run-hostile",
        {
            "query": "continue",
            "mode": "act",
            "dataset_version": "v1",
            "workspace_fingerprint": "workspace-a",
            "agent_state": {"next_turn": 2, "messages": [], "executed_tool_logs": [{"id": "done-1"}]},
        },
    )
    path = tmp_path / "checkpoints" / "run-hostile.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["payload"]["agent_state"]["executed_tool_logs"] = []
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        manager.claim_resume(
            "run-hostile",
            checkpoint_id=public["checkpoint_id"],
            idempotency_key="attacker",
        )


def test_non_reversible_effect_remains_non_undoable_after_restart(tmp_path):
    run_id = "run-external"
    journal = EffectJournal(tmp_path / ".datapilot" / "effects.db")
    effect = journal.prepare(task_id=run_id, run_id=run_id, tool_name="publish", effect_class="non_reversible")
    for state in ("APPLIED", "VERIFIED", "COMMITTED"):
        journal.transition(effect, state)
    manager = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    manager.start_run(run_id, query="publish", mode="act")
    manager.emit_event(run_id, "run_started", status="running", payload={"workspace_path": str(tmp_path)})
    restarted = RunExecutionManager(checkpoint_dir=tmp_path / "checkpoints")
    restarted.start_run(run_id, query="publish", mode="act")
    restarted.emit_event(run_id, "run_started", status="running", payload={"workspace_path": str(tmp_path)})
    assert restarted.effect_summary(run_id)["undo_available"] is False
    assert restarted.undo_run_effects(run_id)["error_code"] == "UNDO_UNAVAILABLE"


@pytest.mark.parametrize(
    "observation_changes,evaluate_changes",
    [
        ({"secure_desktop": True}, {}),
        ({"locked_desktop": True}, {}),
        ({"window": _window(elevated=True)}, {}),
        ({}, {"selector_match_count": 2}),
        ({}, {"password_field": True}),
        ({}, {"foreground_identity_matches": False}),
    ],
)
def test_desktop_mutation_refuses_unsafe_or_ambiguous_surface(observation_changes, evaluate_changes):
    observation = _observation(**observation_changes)
    result = DesktopPolicy().evaluate(_action(observation), observation, mode="act", **evaluate_changes)
    assert result.decision is PolicyDecision.REFUSE


def test_same_title_and_hwnd_do_not_authorize_reused_process():
    observed = _observation()
    reused = dataclasses.replace(
        observed.window,
        process_started_at=observed.window.process_started_at + 5,
        title_snapshot=observed.window.title_snapshot,
    )
    stale_action = dataclasses.replace(_action(observed), target=reused)
    assert DesktopPolicy().evaluate(stale_action, observed, mode="act").decision is PolicyDecision.REFUSE


def test_capture_grant_is_consumed_even_when_provider_is_unavailable():
    observation = _observation()
    registry = CaptureGrantRegistry(secret=b"phase26-hostile-secret" * 2)
    grant = registry.issue(observation, approval_id="exact-approval")
    with pytest.raises(CaptureError, match="capture_unavailable"):
        TargetCaptureService(registry).capture(grant, observation)
    with pytest.raises(CaptureError, match="already consumed"):
        TargetCaptureService(registry).capture(grant, observation)


def test_materialization_budget_fails_before_any_loader(monkeypatch):
    monkeypatch.setattr("backend.core.dataset_access.available_memory_bytes", lambda: 128)
    policy = MaterializationPolicy(configured_limit_bytes=1024, reserve_bytes=64)
    with pytest.raises(MaterializationBudgetExceeded) as rejected:
        policy.admit(65, reason="hostile oversized source")
    assert rejected.value.max_bytes == 64
    assert "MATERIALIZATION_APPROVAL_REQUIRED" in str(rejected.value)


def test_source_replacement_invalidates_handle(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("value\n1\n", encoding="utf-8")
    handle = DatasetHandle(
        dataset_id="source-1",
        source_path=str(source),
        format="csv",
        fingerprint=source_fingerprint(str(source)),
        estimated_materialized_bytes=10_000_000,
    )
    time.sleep(0.002)
    source.write_text("value\n999999\n", encoding="utf-8")
    assert handle.validate_source() is False


def test_direct_desktop_api_rejects_forged_approval_before_worker(monkeypatch):
    observation = _observation()
    action = dataclasses.asdict(_action(observation, effect=EffectClass.EXTERNAL, consequential=True))
    called = False

    def forbidden(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("desktop worker must not receive an unapproved action")

    monkeypatch.setattr("backend.api.desktop.desktop_service.interact", forbidden)
    with pytest.raises(HTTPException) as rejected:
        interact_desktop_element(
            InteractRequest(
                action=action,
                run_id="forged-run",
                approval_id="arbitrary-nonempty-string",
                mode="act",
            )
        )
    assert rejected.value.status_code == 409
    assert called is False


def test_consequential_reversible_desktop_action_still_needs_confirmation():
    observation = _observation()
    action = _action(observation, consequential=True)
    decision = DesktopPolicy().evaluate(action, observation, mode="act")
    assert decision.decision is PolicyDecision.CONFIRM
    assert decision.requires_strong_approval is True


def test_compressed_parquet_is_never_admitted_from_file_size_alone(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from backend.api.datasets import connect_local_dataset, dataset_loader

    source = tmp_path / "compressed.parquet"
    frame = pd.DataFrame({"value": ["repeated-value"] * 50_000})
    frame.to_parquet(source, compression="gzip")

    def forbidden_loader(*_args, **_kwargs):
        raise AssertionError("compressed Parquet must stay source-backed at connect time")

    monkeypatch.setattr(dataset_loader, "load", forbidden_loader)
    entry, _preview, response = connect_local_dataset(str(source))
    assert entry.storage_mode == "source_backed"
    assert response["estimated_materialized_bytes"] >= int(frame.memory_usage(deep=True).sum())


def test_ordinary_command_approval_does_not_imply_reduced_isolation(tmp_path, monkeypatch):
    from backend.agent import tools
    from backend.agent.permissions import workspace_registry

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.REVIEW)
    workspace_registry.register_approval_token("ordinary-command-approval")
    seen: list[bool] = []

    def unavailable(_manifest, *, allow_reduced_isolation):
        seen.append(allow_reduced_isolation)
        raise SandboxUnavailableError("explicit reduced-isolation approval is required")

    monkeypatch.setattr(tools.command_broker, "run", unavailable)
    result = tools.execute_command(
        command=sys.executable,
        args=[sys.executable, "--version"],
        cwd=str(tmp_path),
        approval_token="ordinary-command-approval",
    )
    assert result.success is False
    assert result.error_code == "REDUCED_ISOLATION_APPROVAL_REQUIRED"
    assert seen == [False]
    workspace_registry.clear()


def test_uia_inspection_treats_missing_patterns_as_capability_absence():
    class Rect:
        left, top, right, bottom = 0, 0, 100, 50

    class Info:
        rectangle = Rect()
        runtime_id = (1,)
        automation_id = "root"
        control_type = "Window"
        name = "Example"
        class_name = "Window"
        framework_id = "Win32"
        enabled = True
        is_password = False

    class Wrapper:
        element_info = Info()

        def __getattr__(self, name):
            if name.startswith("iface_"):
                raise RuntimeError("pattern is unavailable")
            raise AttributeError(name)

    record = UIAAdapter._element_record(Wrapper())
    assert record["patterns"] == []
    assert record["automation_id"] == "root"


def test_legacy_generated_code_execution_cannot_be_enabled_by_environment(monkeypatch):
    monkeypatch.setenv("DATAPILOT_ENABLE_LEGACY_PRODUCTION_EXECUTION", "1")
    request = ProductionExecuteRequest(
        workflow_id="hostile-workflow",
        production_dataset_id="hostile-dataset",
        user_approved=True,
    )
    with pytest.raises(HTTPException) as rejected:
        asyncio.run(execute_production(request))
    assert rejected.value.status_code == 403
    assert rejected.value.detail["code"] == "LEGACY_PRODUCTION_EXECUTION_DISABLED"

