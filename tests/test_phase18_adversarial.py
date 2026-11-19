from __future__ import annotations

import sqlite3

import pandas as pd
import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient

import backend.api.agent as agent_api
import backend.api.chat as chat_api
from backend.core.dataset_registry import dataset_registry
from backend.ds_engine.analysis_decision import AnalysisDecision
from backend.ds_engine.analysis_spec_v3 import (
    AnalysisMode,
    AnalysisObjective,
    AnalysisOperationV3,
    AnalysisSpecV3,
    DatasetBindingV3,
)

from backend.investigation.contracts import (
    Claim,
    ClaimType,
    DecisionContract,
    EvidenceRef,
    GateOutcome,
    InvestigationStage,
    InvestigationState,
    MappingStatus,
    MetricContract,
    SemanticMapping,
    StageStatus,
    QualityContract,
    QualityRule,
    QualityRuleType,
)
from backend.investigation.engine_adapters import InvestigationEngineAdapters
from backend.investigation.state_machine import (
    TransitionReason,
    TransitionRequest,
    TransitionStatus,
    apply_transition,
    compute_action_hash,
    validate_claim,
)
from backend.persistence.investigation_store import (
    InvestigationStore,
    InvestigationStoreError,
    VersionConflict,
)
from server import app


def _state(*, investigation_id: str = "inv-adversarial", fingerprint: str = "sha256:source-a") -> InvestigationState:
    return InvestigationState.new(
        investigation_id=investigation_id,
        decision=DecisionContract(
            objective="ग्राहक परिणाम को evidence से समझें",
            decision="Choose the next measurable action",
            success_criteria=["Every claim cites deterministic evidence"],
            constraints=["No unsupported causal claim"],
        ),
        source_fingerprints={"source": fingerprint},
    )


def _evidence(
    evidence_id: str,
    *,
    investigation_id: str = "inv-adversarial",
    fingerprint: str = "sha256:source-a",
    operation_id: str = "profile",
) -> EvidenceRef:
    return EvidenceRef(
        evidence_id=evidence_id,
        investigation_id=investigation_id,
        dataset_fingerprint=fingerprint,
        operation_id=operation_id,
    )


def _set_stage(state: InvestigationState, stage: InvestigationStage) -> InvestigationState:
    target_index = list(InvestigationStage).index(stage)
    state.current_stage = stage
    state.nodes = [
        node.model_copy(update={"status": StageStatus.SATISFIED})
        if list(InvestigationStage).index(node.stage) <= target_index
        and node.stage not in (InvestigationStage.ML_GATE, InvestigationStage.CAUSAL_GATE)
        else node
        for node in state.nodes
    ]
    return InvestigationState.model_validate(state.model_dump(mode="json"))


def _transition(
    state: InvestigationState,
    *,
    to_stage: InvestigationStage,
    reason: TransitionReason,
    evidence_ids: list[str] | None = None,
) -> TransitionRequest:
    partial = TransitionRequest(
        expected_revision=state.revision,
        to_stage=to_stage,
        reason=reason,
        evidence_ids=evidence_ids or [],
        action_hash="caller-value-must-not-control-policy",
        idempotency_key=f"{state.revision}:{reason.value}:{to_stage.value}",
    )
    return partial.model_copy(update={"action_hash": compute_action_hash(partial)})


def _store(tmp_path):
    store = InvestigationStore(tmp_path / "phase18-adversarial.sqlite3")
    investigation_id = store.create_investigation(
        {"objective": "Unicode Ω investigation"}, idempotency_key="create:phase18"
    )
    return store, investigation_id


@pytest.fixture()
def lifecycle_client(tmp_path, monkeypatch):
    store = InvestigationStore(tmp_path / "phase18-public.sqlite3")
    monkeypatch.setattr(chat_api, "_investigation_store", store)
    monkeypatch.setattr(agent_api, "_investigation_store", store)
    dataset_id = "phase18-adversarial-data"
    dataset_registry.register(
        dataset_id,
        pd.DataFrame({"customer": ["a", "b", "c"], "value": [1.0, 2.0, 3.0]}),
    )
    yield TestClient(app), store, dataset_id
    dataset_registry.remove(dataset_id)


def _plan_payload():
    return {
        "primary_intent": "DATA_PROFILING",
        "execution_plan": [
            {
                "step_number": 1,
                "step_name": "Profile value",
                "description": "Compute a deterministic profile",
                "action_type": "eda_data",
                "parameters": {"columns": ["value"]},
                "requires_dataset": True,
                "side_effect_level": "read_only",
                "expected_artifacts": ["table"],
            }
        ],
    }


def _spec(*, fingerprint: str = "sha256:source-a", tool: str = "eda_data") -> AnalysisSpecV3:
    return AnalysisSpecV3(
        decision=AnalysisDecision.EXECUTE,
        dataset=DatasetBindingV3(dataset_id="source", fingerprint=fingerprint),
        objective=AnalysisObjective.DESCRIBE,
        analysis_mode=AnalysisMode.DESCRIPTIVE,
        operations=[AnalysisOperationV3(operation_id="op-1", tool=tool, arguments={"columns": ["value"]})],
        raw_query="profile value",
    )


def test_lifecycle_is_generic_and_optional_modeling_does_not_run_by_default():
    state = _state()
    assert len(state.nodes) == 14
    assert [node.stage for node in state.nodes] == list(InvestigationStage)
    for stage in (InvestigationStage.ML_GATE, InvestigationStage.CAUSAL_GATE):
        node = state.node_for(stage)
        assert node.status is StageStatus.SKIPPED
        assert node.gate and node.gate.outcome is GateOutcome.SKIP


def test_ambiguous_semantics_cannot_be_disguised_as_confirmed():
    with pytest.raises(ValidationError, match="ambiguity"):
        SemanticMapping(
            mapping_id="customer",
            concept="customer identity",
            columns=["customer_id"],
            role="entity",
            status=MappingStatus.CONFIRMED,
            confidence=1.0,
            ambiguity_candidates=["account_id", "household_id"],
        )


def test_unknown_dependency_and_cycle_fail_before_execution():
    state = _state()
    state.nodes[1].dependencies = ["not-a-node"]
    with pytest.raises(ValidationError, match="unknown dependencies"):
        InvestigationState.model_validate(state.model_dump(mode="json"))

    state = _state()
    state.nodes[0].dependencies = [state.nodes[1].node_id]
    with pytest.raises(ValidationError, match="acyclic"):
        InvestigationState.model_validate(state.model_dump(mode="json"))


def test_foreign_investigation_or_changed_fingerprint_evidence_cannot_enter_state():
    state = _state()
    for evidence in (
        _evidence("foreign-owner", investigation_id="inv-other"),
        _evidence("foreign-source", fingerprint="sha256:changed"),
    ):
        payload = state.model_dump(mode="json")
        payload["evidence"] = [evidence.model_dump(mode="json")]
        with pytest.raises(ValidationError):
            InvestigationState.model_validate(payload)


def test_metric_change_rolls_back_and_invalidates_all_downstream_evidence():
    state = _set_stage(_state(), InvestigationStage.DECISION_PACKAGE)
    state.metric_contracts = [
        MetricContract(
            metric_id="conversion",
            name="Conversion",
            grain="customer",
            population="eligible visitors",
            denominator="eligible visitors in window",
            time_window="30 days",
            unit="ratio",
            operation_id="aggregate:conversion",
            confirmed=True,
        )
    ]
    evidence = _evidence("decision-evidence", operation_id="aggregate:conversion")
    state.evidence = [evidence]
    state.node_for(InvestigationStage.DESCRIPTIVE_BASELINE).evidence_ids = [evidence.evidence_id]
    state.node_for(InvestigationStage.DECISION_PACKAGE).evidence_ids = [evidence.evidence_id]
    state = InvestigationState.model_validate(state.model_dump(mode="json"))

    result = apply_transition(
        state,
        _transition(
            state,
            to_stage=InvestigationStage.METRIC_CONTRACT,
            reason=TransitionReason.METRIC_CHANGED,
        ),
    )

    assert result.state.current_stage is InvestigationStage.METRIC_CONTRACT
    assert "decision-evidence" in result.invalidated_evidence_ids
    assert result.state.evidence[0].valid is False
    assert result.state.node_for(InvestigationStage.DESCRIPTIVE_BASELINE).status is StageStatus.INVALIDATED


def test_leakage_forces_journey_rollback_and_removes_model_evidence():
    state = _set_stage(_state(), InvestigationStage.DECISION_PACKAGE)
    state.evidence = [_evidence("model-score", operation_id="supervised_model")]
    state.node_for(InvestigationStage.ML_GATE).status = StageStatus.SATISFIED
    state.node_for(InvestigationStage.ML_GATE).evidence_ids = ["model-score"]
    state = InvestigationState.model_validate(state.model_dump(mode="json"))

    result = apply_transition(
        state,
        _transition(
            state,
            to_stage=InvestigationStage.ENTITY_JOURNEY,
            reason=TransitionReason.LEAKAGE_DETECTED,
        ),
    )

    assert result.state.current_stage is InvestigationStage.ENTITY_JOURNEY
    assert "model-score" in result.invalidated_evidence_ids
    assert result.state.node_for(InvestigationStage.ML_GATE).status is StageStatus.INVALIDATED


@pytest.mark.parametrize(
    ("claim_type", "text"),
    [
        (ClaimType.CAUSAL, "The campaign caused the increase"),
        (ClaimType.DESCRIPTIVE, "The campaign leads to higher conversion"),
        (ClaimType.PREDICTIVE, "This predicts next month's outcome"),
    ],
)
def test_claim_strength_cannot_bypass_skipped_ml_or_causal_gates(claim_type, text):
    state = _state()
    state.evidence = [_evidence("descriptive")]
    claim = Claim(
        claim_id="claim",
        text=text,
        claim_type=claim_type,
        evidence_ids=["descriptive"],
    )
    with pytest.raises(ValueError, match="gate"):
        validate_claim(state, claim)


def test_stale_revision_and_unchanged_replan_stop_instead_of_looping():
    state = _set_stage(_state(), InvestigationStage.DECISION_CONTRACT)
    request = _transition(
        state,
        to_stage=InvestigationStage.AUTHORIZATION_DISCOVERY,
        reason=TransitionReason.FORWARD_GATE_SATISFIED,
    )
    applied = apply_transition(state, request)
    with pytest.raises(ValueError, match="Stale"):
        apply_transition(applied.state, request)

    repeated = _transition(
        applied.state,
        to_stage=InvestigationStage.DECISION_CONTRACT,
        reason=TransitionReason.USER_REVISION,
    )
    first = apply_transition(applied.state, repeated)
    again = apply_transition(first.state, repeated.model_copy(update={"expected_revision": first.state.revision}))
    assert again.status is TransitionStatus.NO_PROGRESS
    assert again.state.revision == first.state.revision


def test_malformed_extreme_and_unknown_contract_fields_are_rejected():
    with pytest.raises(ValidationError):
        DecisionContract(
            objective="x" * 10_001,
            decision="valid",
            success_criteria=["valid"],
        )
    with pytest.raises(ValidationError):
        DecisionContract(
            objective="valid",
            decision="valid",
            success_criteria=["valid"],
            llm_computed_answer=9.99e307,
        )


def test_store_rejects_stale_parallel_write_and_recovers_latest_after_restart(tmp_path):
    store, investigation_id = _store(tmp_path)
    state = _state(investigation_id=investigation_id).model_dump(mode="json")
    first = store.append_investigation_state(
        investigation_id, state, expected_revision=0, idempotency_key="state:1"
    )
    changed = dict(state, revision=1, current_stage="authorization_discovery")
    second = store.append_investigation_state(
        investigation_id, changed, expected_revision=1, idempotency_key="state:2"
    )
    with pytest.raises(VersionConflict):
        store.append_investigation_state(
            investigation_id, dict(changed, current_stage="schema_semantics"),
            expected_revision=1, idempotency_key="stale",
        )
    reopened = InvestigationStore(tmp_path / "phase18-adversarial.sqlite3")
    assert reopened.get_investigation_state(investigation_id) == second
    assert reopened.get_investigation_state(investigation_id, 1) == first


def test_store_idempotency_does_not_duplicate_revision_or_transition(tmp_path):
    store, investigation_id = _store(tmp_path)
    payload = _state(investigation_id=investigation_id).model_dump(mode="json")
    first = store.append_investigation_state(
        investigation_id, payload, expected_revision=0, idempotency_key="same-state"
    )
    assert store.append_investigation_state(
        investigation_id, payload, expected_revision=999, idempotency_key="same-state"
    ) == first
    assert store.get_investigation_state(investigation_id)["revision"] == 1


def test_corrupt_persisted_json_is_surfaced_not_silently_replaced(tmp_path):
    store, investigation_id = _store(tmp_path)
    payload = _state(investigation_id=investigation_id).model_dump(mode="json")
    record = store.append_investigation_state(
        investigation_id, payload, expected_revision=0, idempotency_key="corrupt-me"
    )
    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            "UPDATE investigation_state_versions SET payload_json = ? WHERE id = ?",
            ("{not-json", record["id"]),
        )
    with pytest.raises(InvestigationStoreError, match="corrupt"):
        store.get_investigation_state(investigation_id)


def test_adapter_rejects_unknown_tool_and_foreign_fingerprint_before_computation():
    state = _state()
    with pytest.raises(ValueError, match="Unknown registered"):
        InvestigationEngineAdapters.validate_analysis_spec(_spec(tool="llm_magic_number"), state)
    with pytest.raises(ValueError, match="fingerprint"):
        InvestigationEngineAdapters.evidence(
            state=state,
            spec=_spec(fingerprint="sha256:other"),
            operation_id="op-1",
            artifact_id="artifact",
        )


def test_blocking_quality_rule_prevents_gate_satisfaction():
    state = _state().model_copy(
        update={
            "quality_contracts": [
                QualityContract(
                    contract_id="required-customer",
                    confirmed=True,
                    rules=[
                        QualityRule(
                            rule_id="customer-required",
                            rule_type=QualityRuleType.REQUIRED,
                            columns=["customer"],
                            blocks_progress=True,
                        )
                    ],
                )
            ]
        }
    )
    result = InvestigationEngineAdapters.evaluate(
        InvestigationStage.DATA_QUALITY,
        state=state,
        df=pd.DataFrame({"customer": ["a", None]}),
    )
    assert result.satisfied is False
    assert any("customer-required" in item for item in result.blockers)


def test_home_copilot_plan_is_non_executing_and_persists_all_stages(lifecycle_client, monkeypatch):
    client, store, dataset_id = lifecycle_client
    executed: list[dict] = []
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_: _plan_payload())
    monkeypatch.setattr(
        chat_api.QueryOrchestrator,
        "process_validated_plan",
        staticmethod(lambda **kwargs: executed.append(kwargs)),
        raising=False,
    )
    response = client.post(
        "/api/chat",
        json={"query": "profile value", "dataset_id": dataset_id, "mode": "plan"},
    )
    assert response.status_code == 200, response.text
    plan = response.json()["plan"]
    assert executed == []
    assert len(plan["investigation_lifecycle"]["nodes"]) == 14
    assert store.get_investigation_state(plan["plan_id"])["revision"] == 1


def test_ambiguous_semantics_pause_act_before_any_analytical_executor(lifecycle_client, monkeypatch):
    client, _, dataset_id = lifecycle_client
    executed: list[dict] = []
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_: _plan_payload())
    monkeypatch.setattr(
        chat_api.QueryOrchestrator,
        "process_validated_plan",
        staticmethod(lambda **kwargs: executed.append(kwargs)),
        raising=False,
    )
    planned = client.post(
        "/api/chat",
        json={
            "query": "profile business value",
            "dataset_id": dataset_id,
            "mode": "plan",
            "context": {
                "investigation_contracts": {
                    "semantic_mappings": [
                        {
                            "mapping_id": "value",
                            "concept": "business value",
                            "columns": ["value"],
                            "role": "metric",
                            "status": "proposed",
                            "confidence": 0.5,
                            "ambiguity_candidates": ["customer"],
                        }
                    ]
                }
            },
        },
    ).json()["plan"]
    acted = client.post(
        "/api/chat",
        json={
            "query": "profile business value",
            "dataset_id": dataset_id,
            "mode": "act",
            "plan_id": planned["plan_id"],
            "plan_version": planned["plan_version"],
            "approval": True,
        },
    )
    assert acted.status_code == 200, acted.text
    assert acted.json()["status"] == "NEEDS_CLARIFICATION"
    assert acted.json()["result"]["stage"] == "schema_semantics"
    assert executed == []
