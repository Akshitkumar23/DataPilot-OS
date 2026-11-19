from __future__ import annotations

import pandas as pd
import pytest

from backend.ds_engine.analysis_decision import AnalysisDecision
from backend.ds_engine.analysis_spec_v3 import (
    AnalysisMode,
    AnalysisObjective,
    AnalysisOperationV3,
    AnalysisSpecV3,
    DatasetBindingV3,
)
from backend.investigation.contracts import (
    DecisionContract,
    GateDecision,
    GateKind,
    GateOutcome,
    InvestigationStage,
    InvestigationState,
    MappingStatus,
    MetricContract,
    QualityContract,
    QualityRule,
    QualityRuleType,
    RuleSeverity,
    SemanticMapping,
)
from backend.investigation.engine_adapters import InvestigationEngineAdapters


def _state(fingerprint="fp-1"):
    return InvestigationState.new(
        investigation_id="inv-adapter",
        decision=DecisionContract(
            objective="Measure customer outcomes",
            decision="Choose the next action",
            success_criteria=["Evidence is reproducible"],
        ),
        source_fingerprints={"dataset-1": fingerprint},
    )


def _spec(fingerprint="fp-1", tool="eda_data", args=None):
    return AnalysisSpecV3(
        decision=AnalysisDecision.EXECUTE,
        dataset=DatasetBindingV3(dataset_id="dataset-1", fingerprint=fingerprint),
        objective=AnalysisObjective.DESCRIBE,
        analysis_mode=AnalysisMode.DESCRIPTIVE,
        operations=[AnalysisOperationV3(operation_id="op-1", tool=tool, arguments=args or {})],
        raw_query="summarize the dataset",
    )


def test_evidence_is_bound_to_registered_operation_and_fingerprint():
    state, spec = _state(), _spec()
    evidence = InvestigationEngineAdapters.evidence(state=state, spec=spec, operation_id="op-1", artifact_id="artifact-1")
    assert evidence.dataset_fingerprint == "fp-1"
    with pytest.raises(ValueError, match="fingerprint"):
        InvestigationEngineAdapters.evidence(state=state, spec=_spec("other"), operation_id="op-1", artifact_id="x")
    with pytest.raises(ValueError, match="artifact_id"):
        InvestigationEngineAdapters.evidence(state=state, spec=spec, operation_id="op-1")


def test_unknown_tool_and_model_supplied_unbound_evidence_fail():
    with pytest.raises(ValueError, match="Unknown registered"):
        InvestigationEngineAdapters.validate_analysis_spec(_spec(tool="invented_magic_tool"), _state())


def test_semantic_and_metric_ambiguity_block_progress():
    state = _state().model_copy(update={
        "semantic_mappings": [SemanticMapping(
            mapping_id="map-1", concept="revenue", columns=["amount"], role="metric",
            confidence=0.6, status=MappingStatus.PROPOSED, ambiguity_candidates=["net_amount"],
        )],
        "metric_contracts": [MetricContract(
            metric_id="metric-1", name="Revenue", grain="row", population="all rows",
            denominator="all rows", time_window="all time", unit="currency", operation_id="missing", confirmed=False,
        )],
    })
    df = pd.DataFrame({"amount": [1, 2], "net_amount": [1, 2]})
    profile = InvestigationEngineAdapters.profile(df, "sales")
    assert not InvestigationEngineAdapters.evaluate(InvestigationStage.SCHEMA_SEMANTICS, state=state, profile=profile).satisfied
    assert not InvestigationEngineAdapters.evaluate(InvestigationStage.METRIC_CONTRACT, state=state, spec=_spec()).satisfied


def test_quality_contract_blocks_and_warns_deterministically():
    state = _state().model_copy(update={"quality_contracts": [QualityContract(
        contract_id="quality-1", confirmed=True, rules=[
            QualityRule(rule_id="required", rule_type=QualityRuleType.REQUIRED, columns=["id"]),
            QualityRule(rule_id="range", rule_type=QualityRuleType.RANGE, columns=["value"], parameters={"min": 0}, severity=RuleSeverity.WARNING, blocks_progress=False),
        ],
    )]})
    result = InvestigationEngineAdapters.evaluate(
        InvestigationStage.DATA_QUALITY,
        state=state,
        df=pd.DataFrame({"id": [1, None], "value": [-1, 2]}),
    )
    assert not result.satisfied
    assert any("required" in blocker for blocker in result.blockers)
    assert len(result.details["failures"]) == 2


def test_ml_defaults_skip_and_proceed_requires_full_contract_and_evidence():
    state = _state()
    skipped = InvestigationEngineAdapters.evaluate(InvestigationStage.ML_GATE, state=state)
    assert skipped.satisfied and skipped.decision.outcome == GateOutcome.SKIP

    ml_node = state.node_for(InvestigationStage.ML_GATE).model_copy(update={
        "gate": GateDecision(kind=GateKind.ML, outcome=GateOutcome.CLARIFY, reason="Need ML contract"),
    })
    state = state.model_copy(update={"nodes": [ml_node if n.stage == InvestigationStage.ML_GATE else n for n in state.nodes]})
    spec = _spec(tool="train_model", args={
        "target_column": "target", "feature_columns": ["feature"],
        "prediction_context": "prospective_prediction", "baseline": "majority",
        "split_strategy": "stratified_holdout", "evaluation_metric": "balanced_accuracy",
    })
    result = InvestigationEngineAdapters.evaluate(
        InvestigationStage.ML_GATE, state=state, spec=spec,
        df=pd.DataFrame({"feature": range(40), "target": [0, 1] * 20}), evidence_ids=["leakage-check"],
    )
    assert result.satisfied and result.decision.outcome == GateOutcome.PROCEED


def test_causal_gate_never_claims_success_without_registered_estimator():
    state = _state()
    causal_node = state.node_for(InvestigationStage.CAUSAL_GATE).model_copy(update={
        "gate": GateDecision(
            kind=GateKind.CAUSAL, outcome=GateOutcome.CLARIFY, reason="Review causal design",
            required_inputs=["estimand", "treatment", "outcome", "identification_strategy", "assumptions", "validity_checks", "guardrails"],
        )
    })
    state = state.model_copy(update={"nodes": [causal_node if n.stage == InvestigationStage.CAUSAL_GATE else n for n in state.nodes]})
    result = InvestigationEngineAdapters.evaluate(InvestigationStage.CAUSAL_GATE, state=state, evidence_ids=["design-review"])
    assert not result.satisfied
    assert result.decision.outcome == GateOutcome.CLARIFY
    assert "no registered deterministic causal estimator" in result.decision.reason
