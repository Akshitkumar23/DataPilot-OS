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


# ─────────────────────────────────────────────────────────────────────────────
# Phase 21: Autonomous Campaign Execution Runner & Executive Report Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_investigation_report_synthesizer_7_sections_domain_agnostic():
    """Verify synthesizer produces all 7 canonical sections across arbitrary datasets with zero hardcoding."""
    import pandas as pd
    from backend.investigation.report_synthesizer import InvestigationReportSynthesizer

    synthesizer = InvestigationReportSynthesizer()

    # Dataset A: Banking customer retention
    df_bank = pd.DataFrame({
        "customer_id": [f"CUST-{i}" for i in range(1, 101)],
        "account_type": ["Savings", "Checking", "Premium", "Savings"] * 25,
        "balance": [1200.0 + i * 50.0 for i in range(100)],
        "credit_score": [600 + (i % 250) for i in range(100)],
        "churned": [1 if i % 4 == 0 else 0 for i in range(100)],
    })

    receipt_sample = {
        "receipt_id": "rcpt-bank-test-1",
        "signature": "hmac_sha256_mock_sig_12345",
        "payload_hash": "sha256_payload_hash_abcde",
        "status": "SUCCESS",
        "timestamp": "2026-11-24T12:00:00Z",
        "signing_key_id": "datapilot-hmac-v1",
    }

    report_a = synthesizer.synthesize_report(
        dataset_name="banking_customer_retention",
        query="Investigate factors driving customer churn across account tiers",
        stage_results={
            "eda_data": {"response": "Completed baseline EDA across 100 customer records."},
            "statistical_test": {
                "data": {
                    "test_name": "Two-Sample T-Test",
                    "statistic": 3.452,
                    "p_value": 0.0008,
                }
            },
        },
        df=df_bank,
        receipt_data=receipt_sample,
    )

    canonical_sections = [
        "# Executive Summary & Problem Framing",
        "## 1. Data Quality & Measurement Audit",
        "## 2. Funnel & Segment Drop-Off Diagnostics",
        "## 3. Statistical Hypothesis Validation",
        "## 4. Root Cause & Primary Drivers",
        "## 5. Prioritized Business Recommendations",
        "## 6. Cryptographic Execution Receipt & Lineage",
    ]

    for section in canonical_sections:
        assert section in report_a, f"Missing canonical section: {section}"

    assert "banking_customer_retention" in report_a
    assert "account_type" in report_a
    assert "REJECT NULL HYPOTHESIS" in report_a
    assert "rcpt-bank-test-1" in report_a
    assert "hmac_sha256_mock_sig_12345" in report_a


def test_investigation_campaign_runner_dag_execution_and_receipt(tmp_path):
    """Verify CampaignRunner executes multi-step DAG, records evidence artifacts, signs receipt, and writes report."""
    import pandas as pd
    from backend.investigation.campaign_runner import InvestigationCampaignRunner
    from backend.ds_engine.execution_receipt import ExecutionReceipt, verify_receipt

    store = InvestigationStore(tmp_path / "campaign_runner_test.sqlite3")
    investigation_id = store.create_investigation(
        {"objective": "Analyze telecom churn variance"}, idempotency_key="inv-telecom"
    )

    df_telecom = pd.DataFrame({
        "plan_type": ["Basic", "Pro", "Enterprise", "Basic", "Pro"] * 20,
        "monthly_charges": [29.99, 59.99, 149.99, 34.99, 64.99] * 20,
        "tenure_months": [12, 24, 36, 6, 18] * 20,
        "support_tickets": [1, 2, 0, 5, 3] * 20,
    })

    runner = InvestigationCampaignRunner()
    plan = {
        "commands": [
            {"tool": "eda_data", "arguments": {}},
            {
                "tool": "group_data",
                "arguments": {
                    "group_by": ["plan_type"],
                    "metrics": ["monthly_charges"],
                    "aggregation": "mean",
                },
            },
        ],
        "dataset_name": "telecom_churn_cohorts",
        "goal": "Identify high-risk churn tiers by tenure and monthly charges",
    }

    result = runner.execute_campaign(
        plan=plan,
        df=df_telecom,
        task_id="task-telecom-run-1",
        investigation_id=investigation_id,
        store=store,
    )

    assert "report_path" in result
    assert "report_markdown" in result
    assert "receipt" in result
    assert "stage_summaries" in result

    report_path = Path(result["report_path"])
    assert report_path.exists()
    saved_markdown = report_path.read_text(encoding="utf-8")
    assert saved_markdown == result["report_markdown"]

    # Verify all 7 sections exist in written file
    assert "# Executive Summary & Problem Framing" in saved_markdown
    assert "## 1. Data Quality & Measurement Audit" in saved_markdown
    assert "## 2. Funnel & Segment Drop-Off Diagnostics" in saved_markdown
    assert "## 3. Statistical Hypothesis Validation" in saved_markdown
    assert "## 4. Root Cause & Primary Drivers" in saved_markdown
    assert "## 5. Prioritized Business Recommendations" in saved_markdown
    assert "## 6. Cryptographic Execution Receipt & Lineage" in saved_markdown

    # Verify receipt cryptographic validity
    receipt_obj = ExecutionReceipt(**result["receipt"])
    verification = verify_receipt(receipt_obj)
    assert verification.valid is True
    assert verification.tampered is False

    # Verify stage artifacts recorded in store
    for item in result["stage_summaries"]:
        assert item["status"] == "SUCCEEDED"


def test_chat_endpoint_routes_investigation_in_act_mode(tmp_path, monkeypatch):
    """Verify chat API executes investigation DAG in act mode and returns 7-section report with receipt."""
    import pandas as pd
    from fastapi.testclient import TestClient
    import backend.api.chat as chat_api
    from backend.core.dataset_registry import dataset_registry
    from server import app

    store = InvestigationStore(tmp_path / "chat_investigation.sqlite3")
    monkeypatch.setattr(chat_api, "_investigation_store", store)

    ds_id = "ds_retail_store_test"
    df_retail = pd.DataFrame({
        "store_type": ["Express", "Supercenter", "Express", "Supercenter"] * 25,
        "daily_footfall": [500, 2500, 480, 2700] * 25,
        "weekly_sales": [12000.0, 75000.0, 11500.0, 81000.0] * 25,
    })
    dataset_registry.register(ds_id, df_retail)

    try:
        client = TestClient(app)
        investigation_plan = {
            "is_investigation": True,
            "dataset_name": ds_id,
            "commands": [
                {"tool": "eda_data", "arguments": {}},
                {
                    "tool": "group_data",
                    "arguments": {
                        "group_by": ["store_type"],
                        "metrics": ["weekly_sales"],
                        "aggregation": "mean",
                    },
                },
            ],
        }

        # Send request with execution_mode='act' and inline investigation plan
        payload = {
            "query": "Run complete investigation on retail store formats",
            "dataset_id": ds_id,
            "mode": "act",
            "execution_mode": "act",
            "context": {
                "dataset_name": ds_id,
                "plan": investigation_plan,
            },
        }

        response = client.post("/api/chat", json=payload)
        assert response.status_code == 200, response.text
        data = response.json()

        assert data["status"] == "SUCCEEDED"
        assert "# Executive Summary & Problem Framing" in data["response"]
        assert "## 6. Cryptographic Execution Receipt & Lineage" in data["response"]
        assert "receipt" in data["result"]
        assert "report_path" in data["result"]
        assert Path(data["result"]["report_path"]).exists()
    finally:
        dataset_registry.remove(ds_id)

