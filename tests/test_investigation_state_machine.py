from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.investigation.contracts import (
    Claim,
    ClaimType,
    DecisionContract,
    EvidenceRef,
    GateDecision,
    GateKind,
    GateOutcome,
    InvestigationStage,
    InvestigationState,
    LifecycleNode,
    MappingStatus,
    QualityRule,
    QualityRuleType,
    SemanticMapping,
    StageStatus,
)
from backend.investigation.state_machine import (
    TransitionReason,
    TransitionRequest,
    TransitionStatus,
    apply_transition,
    compute_action_hash,
    validate_claim,
)


def _state(*, revision_budget: int = 100) -> InvestigationState:
    return InvestigationState.new(
        investigation_id="investigation-α",
        decision=DecisionContract(
            objective="समझें कि ग्राहक क्यों छोड़ते हैं",
            decision="Retention intervention चुनें",
            success_criteria=["Evidence-linked decision"],
        ),
        source_fingerprints={"customers": "sha256:abc"},
        revision_budget=revision_budget,
    )


def _satisfy_through(state: InvestigationState, stage: InvestigationStage) -> InvestigationState:
    limit = list(InvestigationStage).index(stage)
    state.nodes = [
        node.model_copy(update={"status": StageStatus.SATISFIED})
        if list(InvestigationStage).index(node.stage) <= limit
        and node.stage not in (InvestigationStage.ML_GATE, InvestigationStage.CAUSAL_GATE)
        else node
        for node in state.nodes
    ]
    return state


def _evidence(evidence_id: str, operation_id: str = "profile") -> EvidenceRef:
    return EvidenceRef(
        evidence_id=evidence_id,
        investigation_id="investigation-α",
        dataset_fingerprint="sha256:abc",
        operation_id=operation_id,
    )


def test_new_state_has_all_stages_and_optional_gates_skip():
    state = _state()
    assert [node.stage for node in state.nodes] == list(InvestigationStage)
    assert state.node_for(InvestigationStage.DECISION_CONTRACT).status == StageStatus.READY
    assert state.node_for(InvestigationStage.ML_GATE).status == StageStatus.SKIPPED
    assert state.node_for(InvestigationStage.CAUSAL_GATE).status == StageStatus.SKIPPED
    assert state.node_for(InvestigationStage.ML_GATE).gate.outcome == GateOutcome.SKIP


def test_contracts_forbid_unknown_and_malformed_values():
    with pytest.raises(ValidationError):
        DecisionContract(
            objective="valid",
            decision="valid",
            success_criteria=["ok"],
            invented=True,
        )
    with pytest.raises(ValidationError):
        SemanticMapping(
            mapping_id="map",
            concept="revenue",
            columns=["amount"],
            role="metric",
            confidence=2.0,
        )
    with pytest.raises(ValidationError):
        QualityRule(
            rule_id="range",
            rule_type=QualityRuleType.RANGE,
            columns=["age"],
        )
    with pytest.raises(ValidationError):
        DecisionContract(
            objective="x" * 10_001,
            decision="valid",
            success_criteria=["ok"],
        )


def test_confirmed_mapping_cannot_remain_ambiguous():
    with pytest.raises(ValidationError, match="ambiguity"):
        SemanticMapping(
            mapping_id="map",
            concept="customer",
            columns=["customer_id"],
            role="entity",
            status=MappingStatus.CONFIRMED,
            confidence=0.9,
            ambiguity_candidates=["account_id"],
        )


def test_unknown_dependency_cycle_and_foreign_evidence_fail_closed():
    state = _state()
    state.nodes[1].dependencies = ["missing"]
    with pytest.raises(ValidationError, match="unknown dependencies"):
        InvestigationState.model_validate(state.model_dump(mode="json"))

    state = _state()
    state.nodes[0].dependencies = [state.nodes[1].node_id]
    with pytest.raises(ValidationError, match="acyclic"):
        InvestigationState.model_validate(state.model_dump(mode="json"))

    state = _state()
    payload = state.model_dump(mode="json")
    payload["evidence"] = [
        {
            "evidence_id": "foreign",
            "investigation_id": "someone-else",
            "dataset_fingerprint": "sha256:abc",
            "operation_id": "profile",
        }
    ]
    with pytest.raises(ValidationError, match="Foreign-investigation"):
        InvestigationState.model_validate(payload)


def test_forward_requires_satisfied_prior_gates():
    state = _state()
    request = TransitionRequest(
        expected_revision=0,
        to_stage=InvestigationStage.AUTHORIZATION_DISCOVERY,
        reason=TransitionReason.FORWARD_GATE_SATISFIED,
        action_hash="action-1",
        idempotency_key="idempotency-1",
    )
    with pytest.raises(ValueError, match="must be satisfied"):
        apply_transition(state, request)

    state.node_for(InvestigationStage.DECISION_CONTRACT).status = StageStatus.SATISFIED
    result = apply_transition(state, request)
    assert result.status == TransitionStatus.APPLIED
    assert result.state.current_stage == InvestigationStage.AUTHORIZATION_DISCOVERY
    assert result.state.revision == 1


def test_forward_operation_stage_requires_its_deterministic_evidence():
    state = _satisfy_through(_state(), InvestigationStage.MEASUREMENT_AUDIT)
    state.current_stage = InvestigationStage.MEASUREMENT_AUDIT
    node = state.node_for(InvestigationStage.MEASUREMENT_AUDIT)
    node.operation_ids = ["profile"]
    node.evidence_ids = ["profile-evidence"]
    state.evidence = [_evidence("profile-evidence")]
    state = InvestigationState.model_validate(state.model_dump(mode="json"))
    base = {
        "expected_revision": 0,
        "to_stage": InvestigationStage.DATA_QUALITY,
        "reason": TransitionReason.FORWARD_GATE_SATISFIED,
        "action_hash": "profile-complete",
        "idempotency_key": "profile-complete",
    }
    with pytest.raises(ValueError, match="requires deterministic evidence"):
        apply_transition(state, TransitionRequest(**base))
    result = apply_transition(
        state,
        TransitionRequest(**base, evidence_ids=["profile-evidence"]),
    )
    assert result.state.current_stage == InvestigationStage.DATA_QUALITY


@pytest.mark.parametrize(
    ("current", "target", "reason"),
    [
        (InvestigationStage.DECISION_PACKAGE, InvestigationStage.METRIC_CONTRACT, TransitionReason.METRIC_CHANGED),
        (InvestigationStage.ML_GATE, InvestigationStage.ENTITY_JOURNEY, TransitionReason.LEAKAGE_DETECTED),
        (
            InvestigationStage.REPRODUCTION_MONITORING,
            InvestigationStage.AUTHORIZATION_DISCOVERY,
            TransitionReason.SOURCE_FINGERPRINT_DRIFT,
        ),
    ],
)
def test_backward_rules_invalidate_downstream_evidence(current, target, reason):
    state = _satisfy_through(_state(), current)
    state.current_stage = current
    evidence = _evidence("downstream")
    state.evidence = [evidence]
    downstream = next(node for node in state.nodes if list(InvestigationStage).index(node.stage) > list(InvestigationStage).index(target))
    downstream.evidence_ids = [evidence.evidence_id]
    state.claims = [
        Claim(
            claim_id="claim",
            text="Observed association",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[evidence.evidence_id],
        )
    ]
    state = InvestigationState.model_validate(state.model_dump(mode="json"))

    result = apply_transition(
        state,
        TransitionRequest(
            expected_revision=0,
            to_stage=target,
            reason=reason,
            action_hash=f"rollback-{reason.value}",
            idempotency_key=f"idem-{reason.value}",
        ),
    )
    assert "downstream" in result.invalidated_evidence_ids
    assert not next(item for item in result.state.evidence if item.evidence_id == "downstream").valid
    assert result.state.claims == []
    assert result.state.node_for(target).status == StageStatus.READY


def test_wrong_backward_target_and_stale_revision_are_rejected():
    state = _satisfy_through(_state(), InvestigationStage.DECISION_PACKAGE)
    state.current_stage = InvestigationStage.DECISION_PACKAGE
    with pytest.raises(ValueError, match="cannot transition"):
        apply_transition(
            state,
            TransitionRequest(
                expected_revision=0,
                to_stage=InvestigationStage.DATA_QUALITY,
                reason=TransitionReason.METRIC_CHANGED,
                action_hash="bad-target",
                idempotency_key="bad-target",
            ),
        )
    with pytest.raises(ValueError, match="Stale"):
        apply_transition(
            state,
            TransitionRequest(
                expected_revision=99,
                to_stage=InvestigationStage.METRIC_CONTRACT,
                reason=TransitionReason.METRIC_CHANGED,
                action_hash="stale",
                idempotency_key="stale",
            ),
        )


def test_repeated_action_returns_no_progress_and_budget_stops():
    state = _state(revision_budget=1)
    repeated = TransitionRequest(
        expected_revision=0,
        to_stage=InvestigationStage.AUTHORIZATION_DISCOVERY,
        reason=TransitionReason.FORWARD_GATE_SATISFIED,
        action_hash="caller-value-is-not-trusted",
        idempotency_key="repeat",
    )
    state.last_action_hash = compute_action_hash(repeated)
    result = apply_transition(state, repeated)
    assert result.status == TransitionStatus.NO_PROGRESS
    state.revision = 1
    with pytest.raises(ValueError, match="budget exhausted"):
        apply_transition(
            state,
            TransitionRequest(
                expected_revision=1,
                to_stage=InvestigationStage.AUTHORIZATION_DISCOVERY,
                reason=TransitionReason.FORWARD_GATE_SATISFIED,
                action_hash="new-action",
                idempotency_key="new-action",
            ),
        )


@pytest.mark.parametrize(
    ("claim_type", "text", "error"),
    [
        (ClaimType.CAUSAL, "Treatment caused the outcome", "Causal claims"),
        (ClaimType.DESCRIPTIVE, "This factor leads to churn", "Causal claims"),
        (ClaimType.PREDICTIVE, "The model predicts churn", "Predictive claims"),
    ],
)
def test_claim_strength_requires_satisfied_gate(claim_type, text, error):
    state = _state()
    state.evidence = [_evidence("e1")]
    state = InvestigationState.model_validate(state.model_dump(mode="json"))
    claim = Claim(claim_id="claim", text=text, claim_type=claim_type, evidence_ids=["e1"])
    with pytest.raises(ValueError, match=error):
        validate_claim(state, claim)


def test_causal_claim_allowed_only_after_evidenced_proceed_gate():
    state = _state()
    evidence = _evidence("causal-evidence", "experiment")
    state.evidence = [evidence]
    node = state.node_for(InvestigationStage.CAUSAL_GATE)
    node.status = StageStatus.SATISFIED
    node.gate = GateDecision(
        kind=GateKind.CAUSAL,
        outcome=GateOutcome.PROCEED,
        required_inputs=["estimand", "assignment"],
        reason="Randomized assignment and validity checks passed.",
        evidence_ids=[evidence.evidence_id],
    )
    state = InvestigationState.model_validate(state.model_dump(mode="json"))
    validate_claim(
        state,
        Claim(
            claim_id="causal-claim",
            text="Treatment caused the measured effect",
            claim_type=ClaimType.CAUSAL,
            evidence_ids=[evidence.evidence_id],
        ),
    )
