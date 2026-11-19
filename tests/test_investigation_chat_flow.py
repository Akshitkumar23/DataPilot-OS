from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import backend.api.chat as chat_api
import backend.api.agent as agent_api
from backend.core.dataset_registry import dataset_registry
from backend.ds_engine.analysis_decision import AnalysisDecision
from backend.ds_engine.analysis_spec_v3 import (
    AnalysisMode,
    AnalysisObjective,
    AnalysisOperationV3,
    AnalysisSpecV3,
    DatasetBindingV3,
)
from backend.investigation.contracts import DecisionContract, InvestigationStage, InvestigationState, StageStatus
from backend.investigation.orchestrator import InvestigationLifecycleOrchestrator, InvestigationPause
from backend.persistence.investigation_store import InvestigationStore
from modules.models.execution_result import CanonicalQueryResponse
from server import app


@pytest.fixture()
def lifecycle_client(tmp_path, monkeypatch):
    store = InvestigationStore(tmp_path / "lifecycle.sqlite3")
    monkeypatch.setattr(chat_api, "_investigation_store", store)
    monkeypatch.setattr(agent_api, "_investigation_store", store)
    dataset_id = "phase18-chat-data"
    dataset_registry.register(dataset_id, pd.DataFrame({"segment": ["a", "b", "a"], "value": [10.0, 20.0, 30.0]}))
    yield TestClient(app), store, dataset_id
    dataset_registry.remove(dataset_id)


def _plan_payload():
    return {
        "primary_intent": "DATA_PROFILING",
        "execution_plan": [{
            "step_number": 1,
            "step_name": "Profile data",
            "description": "Produce a deterministic profile.",
            "action_type": "eda_data",
            "parameters": {"columns": ["value"]},
            "requires_dataset": True,
            "side_effect_level": "read_only",
            "expected_artifacts": ["table"],
        }],
    }


def _success_response(**kwargs):
    return CanonicalQueryResponse(
        request_id=kwargs.get("request_id", "req-lifecycle"),
        status="SUCCEEDED",
        phase="SUCCEEDED",
        plan={"primary_intent": "DATA_PROFILING"},
        result={"response": "Profile completed", "rows": 3},
    )


def test_plan_persists_full_lifecycle_without_execution(lifecycle_client, monkeypatch):
    client, store, dataset_id = lifecycle_client
    calls = []
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_: _plan_payload())
    monkeypatch.setattr(chat_api.QueryOrchestrator, "process_validated_plan", staticmethod(lambda **kwargs: calls.append(kwargs)), raising=False)

    response = client.post("/api/chat", json={"query": "profile value", "dataset_id": dataset_id, "mode": "plan"})
    assert response.status_code == 200, response.text
    plan = response.json()["plan"]
    assert calls == []
    assert len(plan["investigation_lifecycle"]["nodes"]) == 14
    record = store.get_investigation_state(plan["plan_id"])
    assert record["revision"] == 1
    assert record["payload"]["current_stage"] == "decision_contract"


def test_act_records_evidence_and_restart_reads_latest_revision(lifecycle_client, monkeypatch):
    client, store, dataset_id = lifecycle_client
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_: _plan_payload())
    monkeypatch.setattr(chat_api.QueryOrchestrator, "process_validated_plan", staticmethod(_success_response), raising=False)
    planned = client.post("/api/chat", json={"query": "profile value", "dataset_id": dataset_id, "mode": "plan"}).json()
    plan = planned["plan"]

    acted = client.post("/api/chat", json={
        "query": "profile value", "dataset_id": dataset_id, "mode": "act",
        "plan_id": plan["plan_id"], "plan_version": plan["plan_version"], "approval": True,
    })
    assert acted.status_code == 200, acted.text
    lifecycle = acted.json()["result"]["investigation_lifecycle"]
    assert lifecycle["current_stage"] == "reproduction_monitoring"
    assert lifecycle["evidence_ids"]
    restarted = InvestigationStore(store.db_path)
    latest = restarted.get_investigation_state(plan["plan_id"])
    assert latest["revision"] == lifecycle["revision"]
    assert latest["payload"]["evidence"][0]["artifact_id"]


def test_ambiguous_semantics_pause_before_executor(lifecycle_client, monkeypatch):
    client, store, dataset_id = lifecycle_client
    calls = []
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_: _plan_payload())
    monkeypatch.setattr(chat_api.QueryOrchestrator, "process_validated_plan", staticmethod(lambda **kwargs: calls.append(kwargs)), raising=False)
    contracts = {"semantic_mappings": [{
        "mapping_id": "m1", "concept": "business value", "columns": ["value"], "role": "metric",
        "status": "proposed", "confidence": 0.5, "ambiguity_candidates": ["segment"],
    }]}
    planned = client.post("/api/chat", json={
        "query": "profile value", "dataset_id": dataset_id, "mode": "plan",
        "context": {"investigation_contracts": contracts},
    }).json()["plan"]
    acted = client.post("/api/chat", json={
        "query": "profile value", "dataset_id": dataset_id, "mode": "act",
        "plan_id": planned["plan_id"], "plan_version": planned["plan_version"], "approval": True,
    })
    assert acted.status_code == 200, acted.text
    assert acted.json()["status"] == "NEEDS_CLARIFICATION"
    assert acted.json()["result"]["stage"] == "schema_semantics"
    assert calls == []
    latest = store.get_investigation_state(planned["plan_id"])
    assert latest["payload"]["nodes"][2]["status"] == "awaiting_input"


def test_fingerprint_drift_fails_closed_without_new_revision(tmp_path):
    store = InvestigationStore(tmp_path / "drift.sqlite3")
    investigation_id = store.create_investigation({"goal": "test"}, idempotency_key="inv", investigation_id="inv-drift")
    state = InvestigationState.new(
        investigation_id=investigation_id,
        decision=DecisionContract(objective="Test", decision="Decide", success_criteria=["Verified"]),
        source_fingerprints={"dataset": "fingerprint-a"},
    )
    orchestrator = InvestigationLifecycleOrchestrator(store)
    orchestrator.persist_initial(state, idempotency_key="initial")
    spec = AnalysisSpecV3(
        decision=AnalysisDecision.EXECUTE,
        dataset=DatasetBindingV3(dataset_id="dataset", fingerprint="fingerprint-a"),
        objective=AnalysisObjective.DESCRIBE,
        analysis_mode=AnalysisMode.DESCRIPTIVE,
        operations=[AnalysisOperationV3(operation_id="op-1", tool="eda_data", arguments={"columns": ["value"]})],
        raw_query="profile",
    )
    with pytest.raises(InvestigationPause, match="fingerprint changed"):
        orchestrator.prepare_act(
            investigation_id=investigation_id,
            current_fingerprint="fingerprint-b",
            df=pd.DataFrame({"value": [1]}),
            spec=spec,
            request_id="drift",
            task_id="task-unused",
        )
    assert store.get_investigation_state(investigation_id)["revision"] == 1


def test_ml_operation_never_inherits_optional_skip_gate():
    plan = {"commands": [{"tool": "train_model", "arguments": {
        "target_column": "target", "feature_columns": ["feature"],
        "prediction_context": "prospective_prediction",
    }}]}
    spec = InvestigationLifecycleOrchestrator.build_analysis_spec(
        plan, dataset_id="dataset", fingerprint="fp", raw_query="predict target"
    )
    state = InvestigationLifecycleOrchestrator.create_state(
        investigation_id="inv-ml",
        query="predict target",
        dataset_id="dataset",
        fingerprint="fp",
        spec=spec,
    )
    gate = state.node_for(InvestigationStage.ML_GATE).gate
    assert gate.outcome.value == "clarify"
    assert "explicit decision use" in gate.reason
