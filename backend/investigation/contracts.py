"""Provider-neutral scientific-investigation contracts.

These models describe meaning, gates and evidence. They deliberately do not
execute tools or introduce another analytical operation language.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class InvestigationStage(str, Enum):
    DECISION_CONTRACT = "decision_contract"
    AUTHORIZATION_DISCOVERY = "authorization_discovery"
    SCHEMA_SEMANTICS = "schema_semantics"
    MEASUREMENT_AUDIT = "measurement_audit"
    DATA_QUALITY = "data_quality"
    PREPARATION = "preparation"
    ENTITY_JOURNEY = "entity_journey"
    METRIC_CONTRACT = "metric_contract"
    DESCRIPTIVE_BASELINE = "descriptive_baseline"
    STATISTICAL_ROOT_CAUSE = "statistical_root_cause"
    ML_GATE = "ml_gate"
    CAUSAL_GATE = "causal_gate"
    DECISION_PACKAGE = "decision_package"
    REPRODUCTION_MONITORING = "reproduction_monitoring"


STAGE_ORDER: tuple[InvestigationStage, ...] = tuple(InvestigationStage)


class StageStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    AWAITING_INPUT = "awaiting_input"
    AWAITING_APPROVAL = "awaiting_approval"
    RUNNING = "running"
    SATISFIED = "satisfied"
    BLOCKED = "blocked"
    INVALIDATED = "invalidated"
    SKIPPED = "skipped"


class MappingStatus(str, Enum):
    PROPOSED = "proposed"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"


class GateKind(str, Enum):
    ML = "ml"
    CAUSAL = "causal"


class GateOutcome(str, Enum):
    PROCEED = "proceed"
    SKIP = "skip"
    CLARIFY = "clarify"
    BLOCKED = "blocked"


class ClaimType(str, Enum):
    DESCRIPTIVE = "descriptive"
    STATISTICAL = "statistical"
    PREDICTIVE = "predictive"
    CAUSAL = "causal"


class DecisionContract(StrictModel):
    objective: Text
    decision: Text
    success_criteria: List[Text] = Field(min_length=1)
    constraints: List[Text] = Field(default_factory=list)
    allowed_actions: List[Text] = Field(default_factory=list)


class SemanticMapping(StrictModel):
    mapping_id: Identifier
    concept: Text
    columns: List[Identifier] = Field(min_length=1)
    role: Identifier
    unit: Optional[Text] = None
    timezone: Optional[Identifier] = None
    status: MappingStatus = MappingStatus.PROPOSED
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_ids: List[Identifier] = Field(default_factory=list)
    ambiguity_candidates: List[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def confirmed_mapping_must_be_unambiguous(self):
        if self.status == MappingStatus.CONFIRMED and self.ambiguity_candidates:
            raise ValueError("A confirmed semantic mapping cannot retain ambiguity candidates.")
        return self


class QualityRuleType(str, Enum):
    REQUIRED = "required"
    RANGE = "range"
    UNIQUE = "unique"
    REFERENTIAL = "referential"
    ALLOWED_VALUES = "allowed_values"


class RuleSeverity(str, Enum):
    WARNING = "warning"
    BLOCKER = "blocker"


class QualityRule(StrictModel):
    rule_id: Identifier
    rule_type: QualityRuleType
    columns: List[Identifier] = Field(min_length=1)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    severity: RuleSeverity = RuleSeverity.BLOCKER
    blocks_progress: bool = True

    @model_validator(mode="after")
    def require_rule_parameters(self):
        if self.rule_type == QualityRuleType.RANGE and not ({"min", "max"} & self.parameters.keys()):
            raise ValueError("A range rule requires min and/or max parameters.")
        if self.rule_type == QualityRuleType.REFERENTIAL and "reference" not in self.parameters:
            raise ValueError("A referential rule requires a reference parameter.")
        if self.rule_type == QualityRuleType.ALLOWED_VALUES and not self.parameters.get("values"):
            raise ValueError("An allowed-values rule requires non-empty values.")
        return self


class QualityContract(StrictModel):
    contract_id: Identifier
    rules: List[QualityRule] = Field(min_length=1)
    confirmed: bool = False


class JourneyContract(StrictModel):
    contract_id: Identifier
    entity_grain: Text
    event_time_column: Identifier
    ordering: List[Identifier] = Field(min_length=1)
    cohort_window: Text
    leakage_safe_cutoff: Text
    confirmed: bool = False


class MetricContract(StrictModel):
    metric_id: Identifier
    name: Text
    grain: Text
    population: Text
    denominator: Text
    time_window: Text
    exclusions: List[Text] = Field(default_factory=list)
    unit: Text
    operation_id: Identifier
    confirmed: bool = False


class HypothesisContract(StrictModel):
    hypothesis_id: Identifier
    statement: Text
    null_hypothesis: Text
    alternative_hypothesis: Text
    outcome: Identifier
    predictors: List[Identifier] = Field(min_length=1)
    assumptions: List[Text] = Field(min_length=1)
    alpha: float = Field(gt=0.0, lt=1.0)
    multiplicity_method: Literal["none", "bonferroni", "holm", "fdr"] = "none"
    effect_size_required: bool = True


class GateDecision(StrictModel):
    kind: GateKind
    outcome: GateOutcome = GateOutcome.SKIP
    required_inputs: List[Identifier] = Field(default_factory=list)
    reason: Text
    evidence_ids: List[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def proceeding_gate_needs_inputs_and_evidence(self):
        if self.outcome == GateOutcome.PROCEED and (not self.required_inputs or not self.evidence_ids):
            raise ValueError("A proceed gate requires declared inputs and deterministic evidence.")
        return self


class EvidenceRef(StrictModel):
    evidence_id: Identifier
    investigation_id: Identifier
    artifact_id: Optional[Identifier] = None
    tool_call_id: Optional[Identifier] = None
    dataset_fingerprint: Identifier
    operation_id: Identifier
    uncertainty: Optional[Text] = None
    limitations: List[Text] = Field(default_factory=list)
    valid: bool = True
    invalidation_reason: Optional[Text] = None

    @model_validator(mode="after")
    def invalid_evidence_needs_reason(self):
        if not self.valid and not self.invalidation_reason:
            raise ValueError("Invalid evidence requires an invalidation reason.")
        return self


class Claim(StrictModel):
    claim_id: Identifier
    text: Text
    claim_type: ClaimType
    evidence_ids: List[Identifier] = Field(min_length=1)
    uncertainty: Optional[Text] = None
    limitations: List[Text] = Field(default_factory=list)


class LifecycleNode(StrictModel):
    node_id: Identifier
    stage: InvestigationStage
    status: StageStatus = StageStatus.PENDING
    dependencies: List[Identifier] = Field(default_factory=list)
    required_inputs: List[Identifier] = Field(default_factory=list)
    required_outputs: List[Identifier] = Field(default_factory=list)
    analysis_spec_id: Optional[Identifier] = None
    operation_ids: List[Identifier] = Field(default_factory=list)
    evidence_ids: List[Identifier] = Field(default_factory=list)
    blockers: List[Text] = Field(default_factory=list)
    gate: Optional[GateDecision] = None

    @model_validator(mode="after")
    def validate_node_shape(self):
        if self.node_id in self.dependencies:
            raise ValueError("A lifecycle node cannot depend on itself.")
        if self.status == StageStatus.BLOCKED and not self.blockers:
            raise ValueError("A blocked lifecycle node requires at least one blocker.")
        expected_gate = {
            InvestigationStage.ML_GATE: GateKind.ML,
            InvestigationStage.CAUSAL_GATE: GateKind.CAUSAL,
        }.get(self.stage)
        if expected_gate and self.gate and self.gate.kind != expected_gate:
            raise ValueError(f"{self.stage.value} requires a {expected_gate.value} gate.")
        return self


class InvestigationState(StrictModel):
    schema_version: Literal["investigation.lifecycle.v1"] = "investigation.lifecycle.v1"
    investigation_id: Identifier
    revision: int = Field(ge=0)
    decision: DecisionContract
    source_fingerprints: Dict[Identifier, Identifier] = Field(min_length=1)
    current_stage: InvestigationStage = InvestigationStage.DECISION_CONTRACT
    nodes: List[LifecycleNode]
    semantic_mappings: List[SemanticMapping] = Field(default_factory=list)
    quality_contracts: List[QualityContract] = Field(default_factory=list)
    journey_contracts: List[JourneyContract] = Field(default_factory=list)
    metric_contracts: List[MetricContract] = Field(default_factory=list)
    hypotheses: List[HypothesisContract] = Field(default_factory=list)
    evidence: List[EvidenceRef] = Field(default_factory=list)
    claims: List[Claim] = Field(default_factory=list)
    unresolved_risks: List[Text] = Field(default_factory=list)
    limitations: List[Text] = Field(default_factory=list)
    invalidated_evidence_ids: List[Identifier] = Field(default_factory=list)
    last_action_hash: Optional[Identifier] = None
    revision_budget: int = Field(default=100, ge=1, le=10_000)

    @classmethod
    def new(
        cls,
        *,
        investigation_id: str,
        decision: DecisionContract,
        source_fingerprints: Dict[str, str],
        revision_budget: int = 100,
    ) -> "InvestigationState":
        nodes: List[LifecycleNode] = []
        previous: Optional[str] = None
        for stage in STAGE_ORDER:
            node_id = f"stage:{stage.value}"
            status = StageStatus.READY if stage == InvestigationStage.DECISION_CONTRACT else StageStatus.PENDING
            gate = None
            if stage in (InvestigationStage.ML_GATE, InvestigationStage.CAUSAL_GATE):
                kind = GateKind.ML if stage == InvestigationStage.ML_GATE else GateKind.CAUSAL
                gate = GateDecision(kind=kind, outcome=GateOutcome.SKIP, reason="Optional gate not justified.")
                status = StageStatus.SKIPPED
            nodes.append(
                LifecycleNode(
                    node_id=node_id,
                    stage=stage,
                    status=status,
                    dependencies=[previous] if previous else [],
                    gate=gate,
                )
            )
            previous = node_id
        return cls(
            investigation_id=investigation_id,
            revision=0,
            decision=decision,
            source_fingerprints=source_fingerprints,
            nodes=nodes,
            revision_budget=revision_budget,
        )

    @model_validator(mode="after")
    def validate_graph_and_evidence(self):
        if set(self.source_fingerprints.values()) == {""}:
            raise ValueError("Source fingerprints must be non-empty.")
        node_by_id = {node.node_id: node for node in self.nodes}
        if len(node_by_id) != len(self.nodes):
            raise ValueError("Lifecycle node IDs must be unique.")
        if {node.stage for node in self.nodes} != set(STAGE_ORDER) or len(self.nodes) != len(STAGE_ORDER):
            raise ValueError("Investigation state requires exactly one node for every lifecycle stage.")
        for node in self.nodes:
            unknown = set(node.dependencies) - node_by_id.keys()
            if unknown:
                raise ValueError(f"Node '{node.node_id}' has unknown dependencies: {sorted(unknown)}")

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in visiting:
                raise ValueError("Lifecycle node dependencies must be acyclic.")
            if node_id in visited:
                return
            visiting.add(node_id)
            for dependency in node_by_id[node_id].dependencies:
                visit(dependency)
            visiting.remove(node_id)
            visited.add(node_id)

        for node_id in node_by_id:
            visit(node_id)

        evidence_by_id = {item.evidence_id: item for item in self.evidence}
        if len(evidence_by_id) != len(self.evidence):
            raise ValueError("Evidence IDs must be unique.")
        allowed_fingerprints = set(self.source_fingerprints.values())
        for item in self.evidence:
            if item.investigation_id != self.investigation_id:
                raise ValueError("Foreign-investigation evidence is not allowed.")
            if item.dataset_fingerprint not in allowed_fingerprints:
                raise ValueError("Evidence fingerprint is not bound to this investigation.")
        for node in self.nodes:
            if set(node.evidence_ids) - evidence_by_id.keys():
                raise ValueError(f"Node '{node.node_id}' references unknown evidence.")
            if node.gate and set(node.gate.evidence_ids) - evidence_by_id.keys():
                raise ValueError(f"Node '{node.node_id}' gate references unknown evidence.")
        for mapping in self.semantic_mappings:
            if set(mapping.evidence_ids) - evidence_by_id.keys():
                raise ValueError(f"Semantic mapping '{mapping.mapping_id}' references unknown evidence.")
        for claim in self.claims:
            claim_evidence = [evidence_by_id.get(item) for item in claim.evidence_ids]
            if any(item is None or not item.valid for item in claim_evidence):
                raise ValueError(f"Claim '{claim.claim_id}' requires valid investigation evidence.")
        if self.current_stage not in {node.stage for node in self.nodes}:
            raise ValueError("Current stage does not exist in the lifecycle graph.")
        return self

    def node_for(self, stage: InvestigationStage) -> LifecycleNode:
        return next(node for node in self.nodes if node.stage == stage)
