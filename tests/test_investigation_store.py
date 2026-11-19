from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from backend.persistence.investigation_store import (
    ApprovalUnavailable,
    InvestigationStore,
    InvestigationStoreError,
    Phase16MigrationError,
    VersionConflict,
)


def _planned_store(tmp_path):
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    investigation_id = store.create_investigation(
        {"objective": "Measure churn", "path": "C:/data.csv"}, idempotency_key="create-1"
    )
    version = store.append_plan_version(
        investigation_id,
        {"steps": [{"step_id": "profile"}, {"step_id": "report", "depends_on": ["profile"]}]},
        expected_version=0,
        idempotency_key="plan-1",
    )
    return store, investigation_id, version


def test_state_survives_restart_and_resumes_with_checkpoint_and_artifact(tmp_path):
    store, investigation_id, version = _planned_store(tmp_path)
    task_id = store.create_task_run(investigation_id, version, idempotency_key="task-1")
    first_cursor = store.append_event(
        task_id, "started", {"worker": 1}, idempotency_key="event-1", expected_version=0, task_status="running"
    )
    store.record_checkpoint(task_id, {"next_step": "report"}, idempotency_key="checkpoint-1")
    store.record_artifact(task_id, "profile", "C:/output/profile.json", idempotency_key="artifact-1")

    reopened = InvestigationStore(tmp_path / "investigations.sqlite3")
    resumed = reopened.resume_task(task_id)

    assert resumed["status"] == "running"
    assert resumed["version"] == 1
    assert resumed["checkpoint"]["state"] == {"next_step": "report"}
    assert resumed["artifacts"][0]["uri"] == "C:/output/profile.json"
    assert reopened.list_events_after(task_id, first_cursor - 1)[0]["payload"] == {"worker": 1}


def test_idempotency_prevents_duplicate_effects(tmp_path):
    store, investigation_id, version = _planned_store(tmp_path)
    assert store.create_investigation({"ignored": True}, idempotency_key="create-1") == investigation_id
    assert store.append_plan_version(
        investigation_id, {"steps": []}, expected_version=999, idempotency_key="plan-1"
    ) == version
    task_id = store.create_task_run(investigation_id, version, idempotency_key="task-1")
    assert store.create_task_run(investigation_id, version, idempotency_key="task-1") == task_id
    cursor = store.append_event(task_id, "once", {}, idempotency_key="event-1")
    assert store.append_event(task_id, "ignored", {"x": 1}, idempotency_key="event-1") == cursor
    assert len(store.list_events_after(task_id)) == 1


def test_concurrent_stale_plan_update_fails_closed(tmp_path):
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    investigation_id = store.create_investigation({"objective": "x"}, idempotency_key="create")

    def append(key):
        second = InvestigationStore(tmp_path / "investigations.sqlite3")
        try:
            return second.append_plan_version(
                investigation_id, {"steps": []}, expected_version=0, idempotency_key=key
            )
        except VersionConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(append, ["plan-a", "plan-b"]))
    assert sorted(results, key=str) == [1, "conflict"]


def test_approval_is_expiring_and_one_use(tmp_path):
    store, investigation_id, version = _planned_store(tmp_path)
    task_id = store.create_task_run(investigation_id, version, idempotency_key="task-1")
    grant_id = store.record_grant(
        investigation_id, "read", "C:/data.csv", idempotency_key="grant-1", fingerprint="abc"
    )
    future = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    approval_id = store.record_approval(
        task_id, version, "read_file", "args-hash", [grant_id], future, idempotency_key="approval-1"
    )
    consumed = store.consume_approval(approval_id)
    assert consumed["grant_ids"] == [grant_id]
    with pytest.raises(ApprovalUnavailable):
        store.consume_approval(approval_id)

    expired_id = store.record_approval(
        task_id,
        version,
        "read_file",
        "other-hash",
        [grant_id],
        (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
        idempotency_key="approval-expired",
    )
    with pytest.raises(ApprovalUnavailable):
        store.consume_approval(expired_id)


@pytest.mark.parametrize(
    ("override", "value"),
    [
        ("task_id", "other-task"),
        ("plan_version", 99),
        ("tool_id", "delete_file"),
        ("normalized_args_hash", "b" * 64),
        ("grant_ids", ["other-grant"]),
    ],
)
def test_bound_approval_mismatch_does_not_burn_token(tmp_path, override, value):
    store, investigation_id, version = _planned_store(tmp_path)
    task_id = store.create_task_run(investigation_id, version, idempotency_key="task-bound")
    grant_id = store.record_grant(investigation_id, "read", "C:/data.csv", idempotency_key="grant-bound")
    approval_id = store.record_approval(
        task_id,
        version,
        "read_file",
        "a" * 64,
        [grant_id],
        (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
        idempotency_key="approval-bound",
    )
    binding = {
        "task_id": task_id,
        "plan_version": version,
        "tool_id": "read_file",
        "normalized_args_hash": "a" * 64,
        "grant_ids": [grant_id],
    }
    binding[override] = value
    with pytest.raises(ApprovalUnavailable, match="exact tool call"):
        store.consume_bound_approval(approval_id, **binding)

    consumed = store.consume_bound_approval(
        approval_id,
        task_id=task_id,
        plan_version=version,
        tool_id="read_file",
        normalized_args_hash="a" * 64,
        grant_ids=[grant_id],
    )
    assert consumed["consumed_at"]
    with pytest.raises(ApprovalUnavailable, match="already consumed"):
        store.consume_bound_approval(
            approval_id,
            task_id=task_id,
            plan_version=version,
            tool_id="read_file",
            normalized_args_hash="a" * 64,
            grant_ids=[grant_id],
        )


def test_plan_validation_is_transactional(tmp_path):
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    investigation_id = store.create_investigation({"objective": "x"}, idempotency_key="create")
    with pytest.raises(InvestigationStoreError, match="Unknown step dependency"):
        store.append_plan_version(
            investigation_id,
            {"steps": [{"step_id": "report", "depends_on": ["missing"]}]},
            expected_version=0,
            idempotency_key="bad-plan",
        )
    assert store.get_plan_version(investigation_id, 1) is None
    assert store.append_plan_version(
        investigation_id, {"steps": []}, expected_version=0, idempotency_key="good-plan"
    ) == 1


def test_phase16_migration_validates_before_writing_and_is_repeatable(tmp_path):
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    records = {
        "wf-1": {
            "workflow_id": "wf-1",
            "session_id": "s-1",
            "user_query": "profile this",
            "dataset_ids": ["d-1"],
            "intent": {"plan_id": "p-1", "steps": [{"step_id": "profile"}]},
        }
    }
    assert store.migrate_phase16_records(records) == 1
    assert store.migrate_phase16_records(records) == 1
    assert store.get_plan_version("wf-1", 1)["plan"]["plan_id"] == "p-1"

    with pytest.raises(Phase16MigrationError):
        store.migrate_phase16_records([{"workflow_id": "wf-bad", "intent": None}])
    assert store.get_plan_version("wf-bad", 1) is None


def test_corrupt_database_is_reported_instead_of_ignored(tmp_path):
    database = tmp_path / "corrupt.sqlite3"
    database.write_bytes(b"not a sqlite database")
    with pytest.raises(InvestigationStoreError, match="database"):
        InvestigationStore(database)


def test_non_json_input_fails_explicitly(tmp_path):
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    with pytest.raises(InvestigationStoreError, match="JSON serializable"):
        store.create_investigation({"bad": object()}, idempotency_key="bad-json")
