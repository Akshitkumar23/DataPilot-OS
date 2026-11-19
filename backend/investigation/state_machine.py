"""Pure, deterministic lifecycle transition and claim policy."""

from __future__ import annotations

import re
import hashlib
import json
from enum import Enum
from typing import List, Literal

from pydantic import Field, model_validator

from backend.ds_engine.analysis_spec_v3 import AnalysisSpecV3
from backend.investigation.contracts import (
    Claim,
    ClaimType,
    EvidenceRef,
    GateOutcome,
    InvestigationStage,
    InvestigationState,
    LifecycleNode,
    STAGE_ORDER,
    StageStatus,
    StrictModel,
    Identifier,
    Text,
)


class TransitionReason(str, Enum):
    FORWARD_GATE_SATISFIED = "forward_gate_satisfied"
    SEMANTIC_AMBIGUITY = "semantic_ambiguity"
    JOIN_FAILURE = "join_failure"
    QUALITY_FAILURE = "quality_failure"
    METRIC_CHANGED = "metric_changed"
    LEAKAGE_DETECTED = "leakage_detected"
    STATISTICAL_ASSUMPTION_FAILED = "statistical_assumption_failed"
    ML_NOT_JUSTIFIED = "ml_not_justified"
    CAUSAL_DESIGN_UNSUPPORTED = "causal_design_unsupported"
    SOURCE_FINGERPRINT_DRIFT = "source_fingerprint_drift"
    USER_REVISION = "user_revision"


class TransitionStatus(str, Enum):
    APPLIED = "applied"
    NO_PROGRESS = "no_progress"


class TransitionRequest(StrictModel):
    expected_revision: int = Field(ge=0)
    to_stage: InvestigationStage
    reason: TransitionReason
    evidence_ids: List[Identifier] = Field(default_factory=list)
    action_hash: Identifier
    idempotency_key: Identifier


class TransitionResult(StrictModel):
    status: TransitionStatus
    state: InvestigationState
    invalidated_node_ids: List[str] = Field(default_factory=list)
    invalidated_evidence_ids: List[str] = Field(default_factory=list)


def compute_action_hash(request: TransitionRequest) -> str:
    payload = {
        "to_stage": request.to_stage.value,
        "reason": request.reason.value,
        "evidence_ids": sorted(request.evidence_ids),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


_BACKWARD_TARGETS = {
    TransitionReason.SEMANTIC_AMBIGUITY: {InvestigationStage.SCHEMA_SEMANTICS},
    TransitionReason.JOIN_FAILURE: {InvestigationStage.SCHEMA_SEMANTICS, InvestigationStage.PREPARATION},
    TransitionReason.QUALITY_FAILURE: {InvestigationStage.MEASUREMENT_AUDIT, InvestigationStage.DATA_QUALITY},
    TransitionReason.METRIC_CHANGED: {InvestigationStage.METRIC_CONTRACT},
    TransitionReason.LEAKAGE_DETECTED: {InvestigationStage.ENTITY_JOURNEY},
    TransitionReason.STATISTICAL_ASSUMPTION_FAILED: {
        InvestigationStage.METRIC_CONTRACT,
        InvestigationStage.DESCRIPTIVE_BASELINE,
    },
    TransitionReason.ML_NOT_JUSTIFIED: {InvestigationStage.DESCRIPTIVE_BASELINE},
    TransitionReason.CAUSAL_DESIGN_UNSUPPORTED: {InvestigationStage.STATISTICAL_ROOT_CAUSE},
    TransitionReason.SOURCE_FINGERPRINT_DRIFT: {InvestigationStage.AUTHORIZATION_DISCOVERY},
}


def _stage_index(stage: InvestigationStage) -> int:
    return STAGE_ORDER.index(stage)


def _replace_node(nodes: List[LifecycleNode], changed: LifecycleNode) -> List[LifecycleNode]:
    return [changed if node.node_id == changed.node_id else node for node in nodes]


def _validate_forward(state: InvestigationState, target_index: int, evidence_ids: List[str]) -> None:
    current_index = _stage_index(state.current_stage)
    if target_index <= current_index:
        raise ValueError("A forward transition must move to a later lifecycle stage.")
    for stage in STAGE_ORDER[:target_index]:
        status = state.node_for(stage).status
        if status not in (StageStatus.SATISFIED, StageStatus.SKIPPED):
            raise ValueError(f"Stage '{stage.value}' must be satisfied or skipped before advancing.")
    current = state.node_for(state.current_stage)
    if (current.operation_ids or current.required_outputs) and not evidence_ids:
        raise ValueError(f"Stage '{state.current_stage.value}' requires deterministic evidence before advancing.")
    if set(current.evidence_ids) - set(evidence_ids):
        raise ValueError("Forward transition must carry the current stage evidence.")


def _validate_backward(state: InvestigationState, request: TransitionRequest) -> None:
    if request.reason == TransitionReason.USER_REVISION:
        return
    allowed = _BACKWARD_TARGETS.get(request.reason)
    if not allowed or request.to_stage not in allowed:
        raise ValueError(f"Reason '{request.reason.value}' cannot transition to '{request.to_stage.value}'.")


def apply_transition(state: InvestigationState, request: TransitionRequest) -> TransitionResult:
    """Return a new state; never mutate the caller's state."""

    if request.expected_revision != state.revision:
        raise ValueError("Stale investigation revision.")
    if state.revision >= state.revision_budget:
        raise ValueError("Investigation revision budget exhausted.")
    canonical_action_hash = compute_action_hash(request)
    if canonical_action_hash == state.last_action_hash:
        return TransitionResult(status=TransitionStatus.NO_PROGRESS, state=state.model_copy(deep=True))

    known_evidence = {item.evidence_id: item for item in state.evidence}
    if set(request.evidence_ids) - known_evidence.keys():
        raise ValueError("Transition references unknown evidence.")
    if any(not known_evidence[item].valid for item in request.evidence_ids):
        raise ValueError("Transition cannot use invalidated evidence.")

    current_index = _stage_index(state.current_stage)
    target_index = _stage_index(request.to_stage)
    if target_index == current_index:
        raise ValueError("A transition must change lifecycle stage.")

    updated = state.model_copy(deep=True)
    invalidated_node_ids: List[str] = []
    invalidated_evidence_ids: List[str] = []

    if target_index > current_index:
        if request.reason != TransitionReason.FORWARD_GATE_SATISFIED:
            raise ValueError("Forward movement requires a satisfied deterministic gate.")
        _validate_forward(state, target_index, request.evidence_ids)
        target = updated.node_for(request.to_stage).model_copy(update={"status": StageStatus.READY})
        updated.nodes = _replace_node(updated.nodes, target)
    else:
        _validate_backward(state, request)
        target = updated.node_for(request.to_stage).model_copy(
            update={"status": StageStatus.READY, "evidence_ids": [], "blockers": []}
        )
        changed_nodes: List[LifecycleNode] = []
        evidence_to_invalidate: set[str] = set()
        for node in updated.nodes:
            if node.stage == request.to_stage:
                changed_nodes.append(target)
            elif _stage_index(node.stage) > target_index:
                evidence_to_invalidate.update(node.evidence_ids)
                invalidated_node_ids.append(node.node_id)
                changed_nodes.append(
                    node.model_copy(update={"status": StageStatus.INVALIDATED, "evidence_ids": []})
                )
            else:
                changed_nodes.append(node)
        invalidated_evidence_ids = sorted(evidence_to_invalidate)
        updated.nodes = changed_nodes
        updated.claims = [
            claim for claim in updated.claims if not (set(claim.evidence_ids) & evidence_to_invalidate)
        ]
        updated.evidence = [
            item.model_copy(
                update={"valid": False, "invalidation_reason": request.reason.value}
            )
            if item.evidence_id in evidence_to_invalidate
            else item
            for item in updated.evidence
        ]
        updated.invalidated_evidence_ids = sorted(
            set(updated.invalidated_evidence_ids) | evidence_to_invalidate
        )

    updated.current_stage = request.to_stage
    updated.revision += 1
    updated.last_action_hash = canonical_action_hash
    return TransitionResult(
        status=TransitionStatus.APPLIED,
        state=InvestigationState.model_validate(updated.model_dump(mode="json")),
        invalidated_node_ids=invalidated_node_ids,
        invalidated_evidence_ids=invalidated_evidence_ids,
    )


def validate_operation_references(node: LifecycleNode, spec: AnalysisSpecV3) -> None:
    """Ensure a lifecycle node references only operations from AnalysisSpecV3."""

    known = {operation.operation_id for operation in spec.operations}
    if set(node.operation_ids) - known:
        raise ValueError("Lifecycle node references unknown AnalysisSpecV3 operations.")


_CAUSAL_WORDS = re.compile(r"\b(caus(?:e|es|ed|al|ality)|effect of|leads? to)\b", re.IGNORECASE)
_PREDICTIVE_WORDS = re.compile(r"\b(predict(?:s|ed|ion)?|forecast(?:s|ed)?)\b", re.IGNORECASE)


def validate_claim(state: InvestigationState, claim: Claim) -> None:
    """Reject unsupported claim strength even when prose is mislabeled."""

    evidence = {item.evidence_id: item for item in state.evidence}
    if any(item not in evidence or not evidence[item].valid for item in claim.evidence_ids):
        raise ValueError("Claim requires valid investigation evidence.")
    ml_node = state.node_for(InvestigationStage.ML_GATE)
    causal_node = state.node_for(InvestigationStage.CAUSAL_GATE)
    predictive = claim.claim_type == ClaimType.PREDICTIVE or bool(_PREDICTIVE_WORDS.search(claim.text))
    causal = claim.claim_type == ClaimType.CAUSAL or bool(_CAUSAL_WORDS.search(claim.text))
    if predictive and not (
        ml_node.status == StageStatus.SATISFIED
        and ml_node.gate
        and ml_node.gate.outcome == GateOutcome.PROCEED
    ):
        raise ValueError("Predictive claims require a satisfied ML gate.")
    if causal and not (
        causal_node.status == StageStatus.SATISFIED
        and causal_node.gate
        and causal_node.gate.outcome == GateOutcome.PROCEED
    ):
        raise ValueError("Causal claims require a satisfied causal gate.")
