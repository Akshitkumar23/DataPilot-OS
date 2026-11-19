"""Deterministic lifecycle gates over validated investigation contracts."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import Field

from backend.ds_engine.analysis_spec_v3 import AnalysisSpecV3
from backend.ds_engine.feasibility_rules import FeasibilityRulesEngine
from backend.investigation.contracts import (
    EvidenceRef,
    GateDecision,
    GateKind,
    GateOutcome,
    InvestigationStage,
    InvestigationState,
    MappingStatus,
    QualityRuleType,
    RuleSeverity,
    StrictModel,
)


class GateEvaluation(StrictModel):
    stage: InvestigationStage
    satisfied: bool
    decision: Optional[GateDecision] = None
    evidence: List[EvidenceRef] = Field(default_factory=list)
    blockers: List[str] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)


def _block(stage: InvestigationStage, *messages: str, details: Optional[Dict[str, Any]] = None) -> GateEvaluation:
    return GateEvaluation(stage=stage, satisfied=False, blockers=list(messages), details=details or {})


def validate_semantics(state: InvestigationState, columns: List[str]) -> GateEvaluation:
    unknown = sorted({column for mapping in state.semantic_mappings for column in mapping.columns} - set(columns))
    ambiguous = [mapping.mapping_id for mapping in state.semantic_mappings if mapping.status != MappingStatus.CONFIRMED]
    if unknown or ambiguous:
        return _block(
            InvestigationStage.SCHEMA_SEMANTICS,
            *( ([f"Unknown mapped columns: {unknown}"] if unknown else []) +
               ([f"Unconfirmed semantic mappings: {ambiguous}"] if ambiguous else []) ),
            details={"unknown_columns": unknown, "unconfirmed_mapping_ids": ambiguous},
        )
    return GateEvaluation(stage=InvestigationStage.SCHEMA_SEMANTICS, satisfied=True)


def evaluate_quality(state: InvestigationState, df: pd.DataFrame) -> GateEvaluation:
    failures: List[Dict[str, Any]] = []
    for contract in state.quality_contracts:
        if not contract.confirmed:
            failures.append({"contract_id": contract.contract_id, "reason": "contract_not_confirmed", "blocker": True})
            continue
        for rule in contract.rules:
            missing_columns = [column for column in rule.columns if column not in df.columns]
            if missing_columns:
                failures.append({"rule_id": rule.rule_id, "reason": "columns_missing", "columns": missing_columns, "blocker": True})
                continue
            violated = False
            if rule.rule_type == QualityRuleType.REQUIRED:
                violated = bool(df[rule.columns].isna().any().any())
            elif rule.rule_type == QualityRuleType.UNIQUE:
                violated = bool(df.duplicated(subset=rule.columns, keep=False).any())
            elif rule.rule_type == QualityRuleType.RANGE:
                for column in rule.columns:
                    values = pd.to_numeric(df[column], errors="coerce").dropna()
                    if "min" in rule.parameters and bool((values < rule.parameters["min"]).any()):
                        violated = True
                    if "max" in rule.parameters and bool((values > rule.parameters["max"]).any()):
                        violated = True
            elif rule.rule_type == QualityRuleType.ALLOWED_VALUES:
                allowed = set(rule.parameters["values"])
                violated = bool((~df[rule.columns].isin(allowed)).any().any())
            elif rule.rule_type == QualityRuleType.REFERENTIAL:
                allowed = set(rule.parameters.get("reference_values", []))
                # A reference identifier without supplied reference values cannot be proven locally.
                violated = not allowed or bool((~df[rule.columns].isin(allowed)).any().any())
            if violated:
                failures.append({
                    "rule_id": rule.rule_id,
                    "reason": "rule_failed",
                    "blocker": bool(rule.blocks_progress or rule.severity == RuleSeverity.BLOCKER),
                })
    blockers = [item for item in failures if item["blocker"]]
    return GateEvaluation(
        stage=InvestigationStage.DATA_QUALITY,
        satisfied=not blockers,
        blockers=[f"Quality rule failed: {item.get('rule_id', item.get('contract_id'))}" for item in blockers],
        details={"failures": failures},
    )


def evaluate_metric_contracts(state: InvestigationState, spec: Optional[AnalysisSpecV3]) -> GateEvaluation:
    unconfirmed = [contract.metric_id for contract in state.metric_contracts if not contract.confirmed]
    operation_ids = {operation.operation_id for operation in spec.operations} if spec else set()
    unknown = [contract.metric_id for contract in state.metric_contracts if contract.operation_id not in operation_ids]
    if unconfirmed or unknown:
        return _block(
            InvestigationStage.METRIC_CONTRACT,
            *( ([f"Unconfirmed metrics: {unconfirmed}"] if unconfirmed else []) +
               ([f"Metrics reference unknown operations: {unknown}"] if unknown else []) ),
            details={"unconfirmed_metric_ids": unconfirmed, "unknown_operation_metric_ids": unknown},
        )
    return GateEvaluation(stage=InvestigationStage.METRIC_CONTRACT, satisfied=True)


def evaluate_ml_gate(
    state: InvestigationState,
    spec: Optional[AnalysisSpecV3],
    df: Optional[pd.DataFrame],
    evidence_ids: List[str],
) -> GateEvaluation:
    node = state.node_for(InvestigationStage.ML_GATE)
    if not node.gate or node.gate.outcome == GateOutcome.SKIP:
        return GateEvaluation(stage=InvestigationStage.ML_GATE, satisfied=True, decision=node.gate)
    if not spec:
        return _block(InvestigationStage.ML_GATE, "ML requires a validated AnalysisSpecV3.")
    ml_ops = [operation for operation in spec.operations if operation.tool == "train_model"]
    if len(ml_ops) != 1:
        return _block(InvestigationStage.ML_GATE, "ML proceed requires exactly one train_model operation.")
    result = FeasibilityRulesEngine.check_supervised_ml_contract("train_model", ml_ops[0].arguments, df)
    if result and not result.is_feasible:
        return _block(InvestigationStage.ML_GATE, result.error_message or result.error_code or "ML contract failed.")
    required = {"target_column", "feature_columns", "prediction_context", "baseline", "split_strategy", "evaluation_metric"}
    missing = sorted(required - set(ml_ops[0].arguments))
    if missing or not evidence_ids:
        return _block(InvestigationStage.ML_GATE, f"ML gate missing required inputs/evidence: {missing}")
    decision = GateDecision(
        kind=GateKind.ML,
        outcome=GateOutcome.PROCEED,
        required_inputs=sorted(required),
        reason="Validated deterministic ML contract and leakage assessment.",
        evidence_ids=evidence_ids,
    )
    return GateEvaluation(stage=InvestigationStage.ML_GATE, satisfied=True, decision=decision)


def evaluate_causal_gate(state: InvestigationState, evidence_ids: List[str]) -> GateEvaluation:
    node = state.node_for(InvestigationStage.CAUSAL_GATE)
    gate = node.gate
    if not gate or gate.outcome == GateOutcome.SKIP:
        return GateEvaluation(stage=InvestigationStage.CAUSAL_GATE, satisfied=True, decision=gate)
    required = {"estimand", "treatment", "outcome", "identification_strategy", "assumptions", "validity_checks", "guardrails"}
    missing = sorted(required - set(gate.required_inputs))
    if missing or not evidence_ids:
        decision = GateDecision(
            kind=GateKind.CAUSAL,
            outcome=GateOutcome.CLARIFY,
            required_inputs=gate.required_inputs,
            reason=f"Causal claim blocked; missing design inputs/evidence: {missing}",
            evidence_ids=[],
        )
        return GateEvaluation(
            stage=InvestigationStage.CAUSAL_GATE,
            satisfied=False,
            decision=decision,
            blockers=[decision.reason],
        )
    # Phase 18 validates a design contract only; it does not invent a causal estimator.
    decision = GateDecision(
        kind=GateKind.CAUSAL,
        outcome=GateOutcome.CLARIFY,
        required_inputs=gate.required_inputs,
        reason="Causal design is specified but no registered deterministic causal estimator is available.",
        evidence_ids=evidence_ids,
    )
    return GateEvaluation(stage=InvestigationStage.CAUSAL_GATE, satisfied=False, decision=decision, blockers=[decision.reason])
