"""Durable orchestration for the scientific-investigation lifecycle."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Optional

import pandas as pd

from backend.ds_engine.analysis_decision import AnalysisDecision
from backend.ds_engine.analysis_spec_v3 import (
    AnalysisOperationV3,
    AnalysisSpecV3,
    DatasetBindingV3,
)
from backend.investigation.contracts import (
    DecisionContract,
    EvidenceRef,
    GateDecision,
    GateKind,
    GateOutcome,
    HypothesisContract,
    InvestigationStage,
    InvestigationState,
    JourneyContract,
    MappingStatus,
    MetricContract,
    QualityContract,
    SemanticMapping,
    StageStatus,
)
from backend.investigation.engine_adapters import InvestigationEngineAdapters
from backend.persistence.investigation_store import InvestigationStore
from modules.capability_registry import capability_registry


class InvestigationPause(ValueError):
    def __init__(self, stage: InvestigationStage, blockers: list[str]):
        self.stage = stage
        self.blockers = blockers
        super().__init__("; ".join(blockers))


def _canonical_hash(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(value), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class InvestigationLifecycleOrchestrator:
    def __init__(self, store: InvestigationStore):
        self.store = store

    @staticmethod
    def build_analysis_spec(
        plan: Mapping[str, Any], *, dataset_id: str, fingerprint: str, raw_query: str
    ) -> AnalysisSpecV3:
        operations = []
        first_spec = None
        legacy_aliases = {"profile_data": "eda_data"}
        for index, command in enumerate(plan.get("commands") or [], start=1):
            tool = legacy_aliases.get(str(command.get("tool") or ""), str(command.get("tool") or ""))
            spec = capability_registry.get_tool_spec(tool)
            if spec is None:
                raise ValueError(f"Unknown registered analytical tool: {tool}")
            first_spec = first_spec or spec
            operations.append(AnalysisOperationV3(
                operation_id=f"op-{index}",
                tool=spec.name,
                arguments=dict(command.get("arguments") or {}),
                depends_on=[f"op-{index - 1}"] if index > 1 else [],
            ))
        if not operations or first_spec is None:
            raise ValueError("A lifecycle investigation requires at least one registered analytical operation.")
        return AnalysisSpecV3(
            decision=AnalysisDecision.EXECUTE,
            dataset=DatasetBindingV3(dataset_id=dataset_id, fingerprint=fingerprint),
            objective=first_spec.objective,
            analysis_mode=first_spec.analysis_modes[0],
            operations=operations,
            requested_artifacts=list(first_spec.supported_artifacts),
            raw_query=raw_query,
        )

    @staticmethod
    def create_state(
        *,
        investigation_id: str,
        query: str,
        dataset_id: str,
        fingerprint: str,
        spec: AnalysisSpecV3,
        context: Optional[Mapping[str, Any]] = None,
    ) -> InvestigationState:
        context = dict(context or {})
        lifecycle = dict(context.get("investigation_contracts") or {})
        decision_payload = lifecycle.get("decision") or {
            "objective": query,
            "decision": context.get("decision") or "Use verified evidence to answer the requested decision.",
            "success_criteria": context.get("success_criteria") or ["Requested result is supported by reproducible evidence."],
            "constraints": context.get("constraints") or [],
            "allowed_actions": context.get("allowed_actions") or ["analyze"],
        }
        state = InvestigationState.new(
            investigation_id=investigation_id,
            decision=DecisionContract.model_validate(decision_payload),
            source_fingerprints={dataset_id: fingerprint},
        )
        updates = {
            "semantic_mappings": [SemanticMapping.model_validate(item) for item in lifecycle.get("semantic_mappings", [])],
            "quality_contracts": [QualityContract.model_validate(item) for item in lifecycle.get("quality_contracts", [])],
            "journey_contracts": [JourneyContract.model_validate(item) for item in lifecycle.get("journey_contracts", [])],
            "metric_contracts": [MetricContract.model_validate(item) for item in lifecycle.get("metric_contracts", [])],
            "hypotheses": [HypothesisContract.model_validate(item) for item in lifecycle.get("hypotheses", [])],
        }
        state = state.model_copy(update=updates)
        operation_ids = [operation.operation_id for operation in spec.operations]
        target_stage = InvestigationStage.DESCRIPTIVE_BASELINE
        if any(operation.tool == "train_model" for operation in spec.operations):
            target_stage = InvestigationStage.ML_GATE
            gate_payload = lifecycle.get("ml_gate")
            gate = GateDecision.model_validate(gate_payload) if gate_payload else GateDecision(
                kind=GateKind.ML,
                outcome=GateOutcome.CLARIFY,
                reason="ML requires an explicit decision use, target, baseline, split, leakage and evaluation contract.",
            )
            node = state.node_for(target_stage).model_copy(update={"gate": gate})
            state = state.model_copy(update={"nodes": [node if item.stage == target_stage else item for item in state.nodes]})
        elif any(operation.tool == "statistical_test" for operation in spec.operations):
            target_stage = InvestigationStage.STATISTICAL_ROOT_CAUSE
        node = state.node_for(target_stage).model_copy(update={"operation_ids": operation_ids})
        state = state.model_copy(update={"nodes": [node if item.stage == target_stage else item for item in state.nodes]})
        return InvestigationState.model_validate(state.model_dump(mode="json"))

    def persist_initial(self, state: InvestigationState, *, idempotency_key: str) -> dict[str, Any]:
        payload = state.model_copy(update={"revision": 1}).model_dump(mode="json")
        return self.store.append_investigation_state(
            state.investigation_id, payload, expected_revision=0, idempotency_key=idempotency_key
        )

    def prepare_act(
        self,
        *,
        investigation_id: str,
        current_fingerprint: str,
        df: pd.DataFrame,
        spec: AnalysisSpecV3,
        request_id: str,
        task_id: str,
    ) -> InvestigationState:
        record = self.store.get_investigation_state(investigation_id)
        if record is None:
            raise ValueError("Investigation lifecycle state is missing.")
        state = InvestigationState.model_validate(record["payload"])
        if current_fingerprint not in set(state.source_fingerprints.values()):
            raise InvestigationPause(
                InvestigationStage.AUTHORIZATION_DISCOVERY,
                ["Source fingerprint changed; rediscovery and a new plan are required."],
            )
        profile = InvestigationEngineAdapters.profile(df, dataset_name=str(df.attrs.get("name") or "dataset"))
        pre_stages = (
            InvestigationStage.DECISION_CONTRACT,
            InvestigationStage.AUTHORIZATION_DISCOVERY,
            InvestigationStage.SCHEMA_SEMANTICS,
            InvestigationStage.MEASUREMENT_AUDIT,
            InvestigationStage.DATA_QUALITY,
            InvestigationStage.PREPARATION,
            InvestigationStage.ENTITY_JOURNEY,
            InvestigationStage.METRIC_CONTRACT,
        )
        nodes = list(state.nodes)
        for stage in pre_stages:
            if stage == InvestigationStage.METRIC_CONTRACT:
                needs_metric = any(
                    (tool_spec := capability_registry.get_tool_spec(operation.tool)) is not None
                    and tool_spec.category == "group_aggregate"
                    for operation in spec.operations
                )
                if needs_metric and not state.metric_contracts:
                    raise InvestigationPause(stage, ["Aggregation requires a confirmed metric denominator/window contract."])
            evaluation = InvestigationEngineAdapters.evaluate(
                stage, state=state, spec=spec, df=df, profile=profile
            )
            node = state.node_for(stage)
            if not evaluation.satisfied:
                changed = node.model_copy(update={"status": StageStatus.AWAITING_INPUT, "blockers": evaluation.blockers})
                nodes = [changed if item.stage == stage else item for item in nodes]
                paused = state.model_copy(update={"nodes": nodes, "current_stage": stage, "revision": state.revision + 1})
                self.store.commit_investigation_transition(
                    investigation_id,
                    paused.model_dump(mode="json"),
                    expected_revision=state.revision,
                    from_stage=state.current_stage.value,
                    to_stage=stage.value,
                    reason="; ".join(evaluation.blockers) if evaluation.blockers else f"Awaiting input at {stage.value}",
                    invalidated_node_ids=[],
                    invalidated_evidence_ids=[],
                    idempotency_key=f"{request_id}:lifecycle:pause:{stage.value}",
                )
                raise InvestigationPause(stage, evaluation.blockers)
            changed = node.model_copy(update={"status": StageStatus.SATISFIED, "blockers": []})
            nodes = [changed if item.stage == stage else item for item in nodes]
            state = state.model_copy(update={"nodes": nodes})

        target = next((node for node in state.nodes if node.operation_ids), state.node_for(InvestigationStage.DESCRIPTIVE_BASELINE))
        if target.stage == InvestigationStage.STATISTICAL_ROOT_CAUSE and not state.hypotheses:
            raise InvestigationPause(target.stage, ["Inferential analysis requires a confirmed hypothesis and assumptions contract."])
        if target.stage in (InvestigationStage.ML_GATE, InvestigationStage.CAUSAL_GATE):
            provisional_evidence = ["deterministic-preflight"] if target.stage == InvestigationStage.ML_GATE else []
            evaluation = InvestigationEngineAdapters.evaluate(
                target.stage, state=state, spec=spec, df=df, evidence_ids=provisional_evidence
            )
            if not evaluation.satisfied:
                raise InvestigationPause(target.stage, evaluation.blockers or [evaluation.decision.reason])
            if target.stage == InvestigationStage.ML_GATE:
                operation_id = target.operation_ids[0]
                evidence_artifact = self.store.record_evidence_artifact(
                    task_id,
                    "ml_gate_evidence",
                    {
                        "status": "passed",
                        "operation_id": operation_id,
                        "investigation_id": investigation_id,
                        "revision": state.revision,
                        "dataset_fingerprint": current_fingerprint,
                    },
                    idempotency_key=f"{request_id}:lifecycle:ml-gate",
                )
                artifact_id = evidence_artifact["artifact_id"]
                evidence = InvestigationEngineAdapters.evidence(
                    state=state,
                    spec=spec,
                    operation_id=operation_id,
                    artifact_id=artifact_id,
                    limitations=["Leakage assessment covers the explicitly selected target and features."],
                )
                gate = evaluation.decision.model_copy(update={"evidence_ids": [evidence.evidence_id]})
                target = target.model_copy(update={"gate": gate})
                nodes = [target if item.node_id == target.node_id else item for item in nodes]
                state = state.model_copy(update={"nodes": nodes, "evidence": state.evidence + [evidence]})
        running = target.model_copy(update={"status": StageStatus.RUNNING, "blockers": []})
        nodes = [running if item.node_id == target.node_id else item for item in state.nodes]
        prepared = state.model_copy(update={"nodes": nodes, "current_stage": target.stage, "revision": state.revision + 1})
        self.store.commit_investigation_transition(
            investigation_id,
            prepared.model_dump(mode="json"),
            expected_revision=state.revision,
            from_stage=state.current_stage.value,
            to_stage=target.stage.value,
            reason=f"Transitioning to {target.stage.value} execution",
            invalidated_node_ids=[],
            invalidated_evidence_ids=[],
            idempotency_key=f"{request_id}:lifecycle:running",
        )
        return prepared

    def complete_act(
        self,
        *,
        investigation_id: str,
        task_id: str,
        request_id: str,
        spec: AnalysisSpecV3,
        response: Mapping[str, Any],
    ) -> InvestigationState:
        record = self.store.get_investigation_state(investigation_id)
        if record is None:
            raise ValueError("Investigation lifecycle state is missing.")
        state = InvestigationState.model_validate(record["payload"])
        operation_id = spec.operations[-1].operation_id
        fingerprint = next(iter(state.source_fingerprints.values()))
        evidence_artifact = self.store.record_evidence_artifact(
            task_id,
            "investigation_result",
            {
                "investigation_id": investigation_id,
                "revision": state.revision,
                "operation_id": operation_id,
                "dataset_fingerprint": fingerprint,
                "result_hash": _canonical_hash(response),
                "response": dict(response),
            },
            idempotency_key=f"{request_id}:lifecycle:artifact",
        )
        artifact_id = evidence_artifact["artifact_id"]
        evidence = InvestigationEngineAdapters.evidence(
            state=state,
            spec=spec,
            operation_id=operation_id,
            artifact_id=artifact_id,
            limitations=["Evidence is limited to the approved source fingerprint and operation contract."],
        )
        current = state.node_for(state.current_stage).model_copy(
            update={"status": StageStatus.SATISFIED, "evidence_ids": [evidence.evidence_id]}
        )
        nodes = [current if item.node_id == current.node_id else item for item in state.nodes]
        for stage in (
            InvestigationStage.STATISTICAL_ROOT_CAUSE,
            InvestigationStage.ML_GATE,
            InvestigationStage.CAUSAL_GATE,
        ):
            node = next(item for item in nodes if item.stage == stage)
            if not node.operation_ids and node.status == StageStatus.PENDING:
                nodes = [node.model_copy(update={"status": StageStatus.SKIPPED}) if item.node_id == node.node_id else item for item in nodes]
        for stage in (InvestigationStage.DECISION_PACKAGE, InvestigationStage.REPRODUCTION_MONITORING):
            node = next(item for item in nodes if item.stage == stage)
            nodes = [node.model_copy(update={"status": StageStatus.SATISFIED, "evidence_ids": [evidence.evidence_id]}) if item.node_id == node.node_id else item for item in nodes]
        completed = state.model_copy(update={
            "nodes": nodes,
            "evidence": state.evidence + [evidence],
            "current_stage": InvestigationStage.REPRODUCTION_MONITORING,
            "revision": state.revision + 1,
        })
        self.store.commit_investigation_transition(
            investigation_id,
            completed.model_dump(mode="json"),
            expected_revision=state.revision,
            from_stage=state.current_stage.value,
            to_stage=InvestigationStage.REPRODUCTION_MONITORING.value,
            reason="Investigation lifecycle completed successfully",
            invalidated_node_ids=[],
            invalidated_evidence_ids=[],
            idempotency_key=f"{request_id}:lifecycle:completed",
        )
        return completed
