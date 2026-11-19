"""Thin lifecycle adapters around DataPilot's registered deterministic engines."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from backend.ds_engine.analysis_spec_v3 import AnalysisSpecV3
from backend.ds_engine.dataset_profiler import DatasetProfile, DatasetProfiler
from backend.ds_engine.feasibility_rules import FeasibilityRulesEngine
from backend.investigation.contracts import EvidenceRef, InvestigationStage, InvestigationState
from backend.investigation.gates import (
    GateEvaluation,
    evaluate_causal_gate,
    evaluate_metric_contracts,
    evaluate_ml_gate,
    evaluate_quality,
    validate_semantics,
)
from modules.capability_registry import capability_registry


class InvestigationEngineAdapters:
    """Validate lifecycle inputs and normalize existing engine evidence."""

    @staticmethod
    def profile(df: pd.DataFrame, dataset_name: str) -> DatasetProfile:
        return DatasetProfiler.profile(df, dataset_name=dataset_name, use_cache=False)

    @staticmethod
    def validate_analysis_spec(spec: AnalysisSpecV3, state: InvestigationState) -> None:
        if not spec.dataset or spec.dataset.fingerprint not in set(state.source_fingerprints.values()):
            raise ValueError("AnalysisSpecV3 dataset fingerprint is not bound to this investigation.")
        for operation in spec.operations:
            if capability_registry.get_tool_spec(operation.tool) is None:
                raise ValueError(f"Unknown registered analytical tool: {operation.tool}")
        operation_ids = {operation.operation_id for operation in spec.operations}
        for node in state.nodes:
            if set(node.operation_ids) - operation_ids:
                raise ValueError(f"Lifecycle node '{node.node_id}' references an unknown operation.")

    @staticmethod
    def evidence(
        *,
        state: InvestigationState,
        spec: AnalysisSpecV3,
        operation_id: str,
        artifact_id: Optional[str] = None,
        tool_call_id: Optional[str] = None,
        uncertainty: Optional[str] = None,
        limitations: Optional[List[str]] = None,
    ) -> EvidenceRef:
        InvestigationEngineAdapters.validate_analysis_spec(spec, state)
        operation_ids = {operation.operation_id for operation in spec.operations}
        if operation_id not in operation_ids:
            raise ValueError("Evidence operation is not present in the validated AnalysisSpecV3.")
        if not artifact_id and not tool_call_id:
            raise ValueError("Deterministic evidence requires an artifact_id or tool_call_id.")
        return EvidenceRef(
            evidence_id=f"evidence:{state.investigation_id}:{operation_id}:{artifact_id or tool_call_id}",
            investigation_id=state.investigation_id,
            artifact_id=artifact_id,
            tool_call_id=tool_call_id,
            dataset_fingerprint=spec.dataset.fingerprint,
            operation_id=operation_id,
            uncertainty=uncertainty,
            limitations=limitations or [],
        )

    @staticmethod
    def evaluate(
        stage: InvestigationStage,
        *,
        state: InvestigationState,
        spec: Optional[AnalysisSpecV3] = None,
        df: Optional[pd.DataFrame] = None,
        profile: Optional[DatasetProfile] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> GateEvaluation:
        evidence_ids = evidence_ids or []
        if spec:
            InvestigationEngineAdapters.validate_analysis_spec(spec, state)
        if stage == InvestigationStage.DECISION_CONTRACT:
            return GateEvaluation(stage=stage, satisfied=bool(state.decision.success_criteria))
        if stage == InvestigationStage.AUTHORIZATION_DISCOVERY:
            return GateEvaluation(stage=stage, satisfied=bool(state.source_fingerprints))
        if stage == InvestigationStage.SCHEMA_SEMANTICS:
            columns = list(profile.columns) if profile else (list(df.columns) if df is not None else [])
            return validate_semantics(state, columns)
        if stage == InvestigationStage.MEASUREMENT_AUDIT:
            if not profile:
                return GateEvaluation(stage=stage, satisfied=False, blockers=["A deterministic dataset profile is required."])
            return GateEvaluation(stage=stage, satisfied=True, details={"profile_fingerprint": profile.fingerprint})
        if stage == InvestigationStage.DATA_QUALITY:
            if df is None:
                return GateEvaluation(stage=stage, satisfied=False, blockers=["Data quality evaluation requires a dataset."])
            return evaluate_quality(state, df)
        if stage == InvestigationStage.PREPARATION:
            return GateEvaluation(stage=stage, satisfied=True, details={"evidence_ids": evidence_ids})
        if stage == InvestigationStage.ENTITY_JOURNEY:
            invalid = [item.contract_id for item in state.journey_contracts if not item.confirmed]
            return GateEvaluation(stage=stage, satisfied=not invalid, blockers=[f"Unconfirmed journey contracts: {invalid}"] if invalid else [])
        if stage == InvestigationStage.METRIC_CONTRACT:
            return evaluate_metric_contracts(state, spec)
        if stage in (InvestigationStage.DESCRIPTIVE_BASELINE, InvestigationStage.STATISTICAL_ROOT_CAUSE):
            if not spec or df is None:
                return GateEvaluation(stage=stage, satisfied=False, blockers=["A validated spec and dataset are required."])
            for operation in spec.operations:
                check = FeasibilityRulesEngine.check_statistical_assumptions(operation.tool, operation.arguments, df)
                if check and not check.is_feasible:
                    return GateEvaluation(stage=stage, satisfied=False, blockers=[check.error_message or "Statistical assumptions failed."])
            return GateEvaluation(stage=stage, satisfied=bool(evidence_ids), blockers=[] if evidence_ids else ["Deterministic evidence is required."])
        if stage == InvestigationStage.ML_GATE:
            return evaluate_ml_gate(state, spec, df, evidence_ids)
        if stage == InvestigationStage.CAUSAL_GATE:
            return evaluate_causal_gate(state, evidence_ids)
        if stage in (InvestigationStage.DECISION_PACKAGE, InvestigationStage.REPRODUCTION_MONITORING):
            return GateEvaluation(stage=stage, satisfied=bool(evidence_ids), blockers=[] if evidence_ids else ["Evidence-linked output is required."])
        raise ValueError(f"Unsupported investigation stage: {stage}")
