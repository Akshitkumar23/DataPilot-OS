from __future__ import annotations

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from backend.persistence.investigation_store import (
    InvestigationStore,
    InvestigationStoreError,
    VersionConflict,
)


def _state(stage: str, *, marker: str = "α") -> dict:
    return {
        "schema_version": "investigation.lifecycle.v1",
        "current_stage": stage,
        "marker": marker,
        "nodes": [],
        "evidence": [],
    }


def _store(tmp_path, name: str = "lifecycle.sqlite3"):
    store = InvestigationStore(tmp_path / name)
    investigation_id = store.create_investigation(
        {"objective": "Explain conversion"}, idempotency_key=f"create:{name}"
    )
    return store, investigation_id


def test_first_snapshot_is_canonical_and_survives_restart(tmp_path):
    store, investigation_id = _store(tmp_path)
    payload = _state("decision_contract")

    first = store.append_investigation_state(
        investigation_id, payload, expected_revision=0, idempotency_key="state:1"
    )

    assert list(first) == [
        "id",
        "investigation_id",
        "revision",
        "schema_version",
        "state_hash",
        "payload",
        "idempotency_key",
        "created_at",
    ]
    assert first["revision"] == 1
    assert first["payload"] == payload
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert first["state_hash"] == hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    reopened = InvestigationStore(tmp_path / "lifecycle.sqlite3")
    assert reopened.get_investigation_state(investigation_id) == first
    assert reopened.get_investigation_state(investigation_id, 1) == first


def test_state_append_is_idempotent_and_optimistically_versioned(tmp_path):
    store, investigation_id = _store(tmp_path)
    payload = _state("decision_contract")
    first = store.append_investigation_state(
        investigation_id, payload, expected_revision=0, idempotency_key="state:1"
    )
    assert store.append_investigation_state(
        investigation_id, payload, expected_revision=999, idempotency_key="state:1"
    ) == first

    with pytest.raises(InvestigationStoreError, match="idempotency key conflicts"):
        store.append_investigation_state(
            investigation_id,
            _state("authorization_discovery"),
            expected_revision=1,
            idempotency_key="state:1",
        )
    with pytest.raises(VersionConflict):
        store.append_investigation_state(
            investigation_id, _state("authorization_discovery"), expected_revision=0, idempotency_key="state:2"
        )
    assert store.get_investigation_state(investigation_id) == first


def test_concurrent_snapshot_writers_allow_exactly_one_revision(tmp_path):
    store, investigation_id = _store(tmp_path)
    store.append_investigation_state(
        investigation_id, _state("decision_contract"), expected_revision=0, idempotency_key="state:1"
    )

    def append(marker: str):
        contender = InvestigationStore(tmp_path / "lifecycle.sqlite3")
        try:
            return contender.append_investigation_state(
                investigation_id,
                _state("authorization_discovery", marker=marker),
                expected_revision=1,
                idempotency_key=f"state:{marker}",
            )["revision"]
        except VersionConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(append, ["a", "b"]))
    assert sorted(results, key=str) == [2, "conflict"]


def test_transition_requires_same_investigation_consecutive_snapshots(tmp_path):
    store, investigation_id = _store(tmp_path)
    store.append_investigation_state(
        investigation_id, _state("decision_contract"), expected_revision=0, idempotency_key="state:1"
    )
    store.append_investigation_state(
        investigation_id,
        _state("authorization_discovery"),
        expected_revision=1,
        idempotency_key="state:2",
    )

    transition = store.transition_investigation_state(
        investigation_id,
        from_revision=1,
        to_revision=2,
        from_stage="decision_contract",
        to_stage="authorization_discovery",
        reason="Objective accepted",
        invalidated_node_ids=["old-node"],
        invalidated_evidence_ids=["old-evidence"],
        idempotency_key="transition:1",
    )
    assert list(transition) == [
        "id",
        "investigation_id",
        "from_revision",
        "to_revision",
        "from_stage",
        "to_stage",
        "reason",
        "invalidated_node_ids",
        "invalidated_evidence_ids",
        "idempotency_key",
        "created_at",
    ]
    assert transition["invalidated_node_ids"] == ["old-node"]
    assert store.transition_investigation_state(
        investigation_id,
        from_revision=1,
        to_revision=2,
        from_stage="decision_contract",
        to_stage="authorization_discovery",
        reason="Objective accepted",
        invalidated_node_ids=["old-node"],
        invalidated_evidence_ids=["old-evidence"],
        idempotency_key="transition:1",
    ) == transition
    assert store.list_investigation_transitions(investigation_id) == [transition]

    other_store, other_id = _store(tmp_path, "other.sqlite3")
    other_store.append_investigation_state(
        other_id, _state("decision_contract"), expected_revision=0, idempotency_key="other:1"
    )
    with pytest.raises(InvestigationStoreError, match="do not exist"):
        store.transition_investigation_state(
            other_id,
            from_revision=1,
            to_revision=2,
            from_stage="decision_contract",
            to_stage="authorization_discovery",
            reason="cross database",
            invalidated_node_ids=[],
            invalidated_evidence_ids=[],
            idempotency_key="cross",
        )


def test_transition_idempotency_conflict_and_invalid_shape_fail_closed(tmp_path):
    store, investigation_id = _store(tmp_path)
    for revision, stage in enumerate(("decision_contract", "authorization_discovery")):
        store.append_investigation_state(
            investigation_id,
            _state(stage),
            expected_revision=revision,
            idempotency_key=f"state:{revision + 1}",
        )
    store.transition_investigation_state(
        investigation_id,
        from_revision=1,
        to_revision=2,
        from_stage="decision_contract",
        to_stage="authorization_discovery",
        reason="advance",
        invalidated_node_ids=[],
        invalidated_evidence_ids=[],
        idempotency_key="transition:1",
    )
    with pytest.raises(InvestigationStoreError, match="idempotency key conflicts"):
        store.transition_investigation_state(
            investigation_id,
            from_revision=1,
            to_revision=2,
            from_stage="decision_contract",
            to_stage="schema_semantics",
            reason="different",
            invalidated_node_ids=[],
            invalidated_evidence_ids=[],
            idempotency_key="transition:1",
        )
    with pytest.raises(InvestigationStoreError, match="consecutive"):
        store.transition_investigation_state(
            investigation_id,
            from_revision=1,
            to_revision=3,
            from_stage="decision_contract",
            to_stage="schema_semantics",
            reason="skip",
            invalidated_node_ids=[],
            invalidated_evidence_ids=[],
            idempotency_key="transition:skip",
        )


@pytest.mark.parametrize(
    "payload",
    [
        ["not-an-object"],
        {"schema_version": "wrong"},
        {"schema_version": "investigation.lifecycle.v1", "bad": object()},
    ],
)
def test_invalid_lifecycle_payload_fails_explicitly(tmp_path, payload):
    store, investigation_id = _store(tmp_path)
    with pytest.raises(InvestigationStoreError):
        store.append_investigation_state(
            investigation_id, payload, expected_revision=0, idempotency_key="bad"
        )


def test_corrupt_snapshot_and_transition_json_are_reported(tmp_path):
    store, investigation_id = _store(tmp_path)
    store.append_investigation_state(
        investigation_id, _state("decision_contract"), expected_revision=0, idempotency_key="state:1"
    )
    store.append_investigation_state(
        investigation_id,
        _state("authorization_discovery"),
        expected_revision=1,
        idempotency_key="state:2",
    )
    transition = store.transition_investigation_state(
        investigation_id,
        from_revision=1,
        to_revision=2,
        from_stage="decision_contract",
        to_stage="authorization_discovery",
        reason="advance",
        invalidated_node_ids=[],
        invalidated_evidence_ids=[],
        idempotency_key="transition:1",
    )

    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            "UPDATE investigation_state_versions SET payload_json = ? WHERE investigation_id = ? AND revision = 2",
            ("not-json", investigation_id),
        )
    with pytest.raises(InvestigationStoreError, match="Stored JSON is corrupt"):
        store.get_investigation_state(investigation_id)

    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            "UPDATE investigation_transitions SET invalidated_node_ids_json = ? WHERE id = ?",
            ('{"not":"a-list"}', transition["id"]),
        )
    with pytest.raises(InvestigationStoreError, match="node IDs are corrupt"):
        store.list_investigation_transitions(investigation_id)


def test_version_one_database_migrates_without_losing_investigation(tmp_path):
    database = tmp_path / "legacy.sqlite3"
    migration_path = (
        Path(__file__).parents[1]
        / "backend"
        / "persistence"
        / "migrations"
        / "001_investigation_store.sql"
    )
    with sqlite3.connect(database) as connection:
        connection.executescript(migration_path.read_text(encoding="utf-8"))
        connection.execute("PRAGMA user_version = 1")
        connection.execute(
            "INSERT INTO investigations VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("inv_legacy", "{}", "draft", 0, "legacy", "2026-01-01", "2026-01-01"),
        )

    store = InvestigationStore(database)
    record = store.append_investigation_state(
        "inv_legacy", _state("decision_contract"), expected_revision=0, idempotency_key="state:1"
    )
    assert record["revision"] == 1
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2


def test_atomic_transition_commits_snapshot_and_transition_together(tmp_path):
    store, investigation_id = _store(tmp_path)
    store.append_investigation_state(
        investigation_id, _state("decision_contract"), expected_revision=0, idempotency_key="state:1"
    )

    committed = store.commit_investigation_transition(
        investigation_id,
        _state("authorization_discovery"),
        expected_revision=1,
        from_stage="decision_contract",
        to_stage="authorization_discovery",
        reason="source approved",
        invalidated_node_ids=[],
        invalidated_evidence_ids=[],
        idempotency_key="commit:1",
    )

    assert committed["state"]["revision"] == 2
    assert committed["transition"]["to_revision"] == 2
    assert store.commit_investigation_transition(
        investigation_id,
        _state("authorization_discovery"),
        expected_revision=1,
        from_stage="decision_contract",
        to_stage="authorization_discovery",
        reason="source approved",
        invalidated_node_ids=[],
        invalidated_evidence_ids=[],
        idempotency_key="commit:1",
    ) == committed

    reopened = InvestigationStore(tmp_path / "lifecycle.sqlite3")
    assert reopened.get_investigation_state(investigation_id) == committed["state"]
    assert reopened.list_investigation_transitions(investigation_id) == [committed["transition"]]


def test_atomic_transition_rolls_back_snapshot_when_transition_insert_fails(tmp_path):
    store, investigation_id = _store(tmp_path)
    original = store.append_investigation_state(
        investigation_id, _state("decision_contract"), expected_revision=0, idempotency_key="state:1"
    )
    with sqlite3.connect(store.db_path) as connection:
        connection.executescript(
            """
            CREATE TRIGGER reject_test_transition
            BEFORE INSERT ON investigation_transitions
            BEGIN
                SELECT RAISE(ABORT, 'forced transition failure');
            END;
            """
        )

    with pytest.raises(InvestigationStoreError, match="forced transition failure"):
        store.commit_investigation_transition(
            investigation_id,
            _state("authorization_discovery"),
            expected_revision=1,
            from_stage="decision_contract",
            to_stage="authorization_discovery",
            reason="source approved",
            invalidated_node_ids=[],
            invalidated_evidence_ids=[],
            idempotency_key="commit:rollback",
        )

    assert store.get_investigation_state(investigation_id) == original
    assert store.list_investigation_transitions(investigation_id) == []


def test_atomic_transition_rejects_state_stage_mismatch_without_writing(tmp_path):
    store, investigation_id = _store(tmp_path)
    original = store.append_investigation_state(
        investigation_id, _state("decision_contract"), expected_revision=0, idempotency_key="state:1"
    )
    with pytest.raises(InvestigationStoreError, match="destination stage"):
        store.commit_investigation_transition(
            investigation_id,
            _state("schema_semantics"),
            expected_revision=1,
            from_stage="decision_contract",
            to_stage="authorization_discovery",
            reason="mismatched state",
            invalidated_node_ids=[],
            invalidated_evidence_ids=[],
            idempotency_key="commit:mismatch",
        )
    assert store.get_investigation_state(investigation_id) == original


def _task_for_evidence(store, investigation_id):
    version = store.append_plan_version(
        investigation_id,
        {"steps": [{"step_id": "profile"}]},
        expected_version=0,
        idempotency_key="evidence-plan",
    )
    return store.create_task_run(investigation_id, version, idempotency_key="evidence-task")


def test_evidence_payload_is_hash_verified_and_retrievable_after_restart(tmp_path):
    store, investigation_id = _store(tmp_path)
    task_id = _task_for_evidence(store, investigation_id)
    payload = {
        "dataset_fingerprint": "sha256:abc",
        "operation_id": "profile",
        "result": {"rows": 42, "columns": ["âge", "revenue"]},
    }
    recorded = store.record_evidence_artifact(
        task_id, "measurement_audit", payload, idempotency_key="evidence:1"
    )

    assert recorded["payload"] == payload
    assert recorded["uri"].startswith("sqlite://artifacts/")
    reopened = InvestigationStore(tmp_path / "lifecycle.sqlite3")
    assert reopened.get_artifact(recorded["artifact_id"]) == recorded
    assert reopened.get_evidence(recorded["artifact_id"]) == recorded
    assert reopened.record_evidence_artifact(
        task_id, "measurement_audit", payload, idempotency_key="evidence:1"
    ) == recorded


def test_evidence_idempotency_conflict_and_corruption_fail_closed(tmp_path):
    store, investigation_id = _store(tmp_path)
    task_id = _task_for_evidence(store, investigation_id)
    recorded = store.record_evidence_artifact(
        task_id, "quality_gate", {"passed": True}, idempotency_key="evidence:1"
    )
    with pytest.raises(InvestigationStoreError, match="idempotency key conflicts"):
        store.record_evidence_artifact(
            task_id, "quality_gate", {"passed": False}, idempotency_key="evidence:1"
        )

    with sqlite3.connect(store.db_path) as connection:
        metadata = json.loads(
            connection.execute(
                "SELECT metadata_json FROM artifacts WHERE artifact_id = ?", (recorded["artifact_id"],)
            ).fetchone()[0]
        )
        metadata["payload"]["passed"] = False
        connection.execute(
            "UPDATE artifacts SET metadata_json = ? WHERE artifact_id = ?",
            (json.dumps(metadata), recorded["artifact_id"]),
        )
    with pytest.raises(InvestigationStoreError, match="hash does not match"):
        store.get_evidence(recorded["artifact_id"])
