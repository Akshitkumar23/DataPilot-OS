# Phase 18 Research — Generic Reversible Data-Science Investigation Engine

## Conclusion

Phase 18 is feasible without a new dependency and without rebuilding DataPilot's analytical engines. The missing product layer is a strict, durable scientific-investigation contract: versioned meanings, gates, evidence, reversible transitions and claim policy around the existing deterministic operations.

The implementation must reuse `AnalysisSpecV3`, typed operators, profiling, grounding, feasibility, leakage, reporting and receipt code. It must not create a second analytical DSL or a new EDA/ML engine.

The registered typed analytical operators live at `backend/ds_engine/typed_operators.py` (not `modules/typed_operators.py`). Phase 18 adapters must import/reuse that canonical implementation.

## Existing-engine map

| Lifecycle stage | Existing deterministic base | Phase-18 gap |
|---|---|---|
| 1. Decision contract | `backend/ds_engine/analysis_spec_v3.py`, `analysis_decision.py`, `intent_completion.py` | No durable objective/success/constraint/question contract |
| 2. Authorization/discovery | Phase-17 source grants, `backend/api/datasets.py`, dataset registry/loader | Discovery is not lifecycle evidence |
| 3. Physical/semantic schema | `dataset_profiler.py`, `dataset_grounding.py`, `semantic_feasibility.py`, relationships | Mappings/ambiguities are not versioned contracts |
| 4. Measurement audit | profilers, `statistics.py`, `eda_engine.py`, streaming engine | No canonical gate artifact |
| 5. Data-quality contract | EDA missingness, feasibility and result validators | No generic required/range/unique/reference contract |
| 6. Reversible preparation | cleaning/transformation operators, provenance/checkpoints | Not bound to lifecycle invalidation/evidence |
| 7. Entity/journey contract | event-window operator, time axis, grouped features | No persistent grain/cutoff/leakage gate |
| 8. Metric contract | AnalysisSpec metrics, aggregation/rate operators | No durable denominator/unit/window/exclusion contract |
| 9. Descriptive baseline | EDA/statistics/numerical oracles/group operators | Needs effect-size/uncertainty evidence policy |
| 10. Statistical/root cause | statistical-test operator and assumption checks | Multiplicity/robustness/claim strength not lifecycle-gated |
| 11. Optional ML gate | ML engine, supervised operator, target leakage | No explicit justified/skip/clarify gate |
| 12. Causal/experiment gate | no valid general causal executor | Must fail closed; never simulate causal proof |
| 13. Decision package | reporting/evidence/receipt modules | No investigation-level claim/limitation/evidence graph |
| 14. Reproduction/monitoring | receipts, provenance, drift components | No acceptance/monitoring contract or drift transition |

## Frozen lifecycle vocabulary

The ordered stages are:

1. `decision_contract`
2. `authorization_discovery`
3. `schema_semantics`
4. `measurement_audit`
5. `data_quality`
6. `preparation`
7. `entity_journey`
8. `metric_contract`
9. `descriptive_baseline`
10. `statistical_root_cause`
11. `ml_gate`
12. `causal_gate`
13. `decision_package`
14. `reproduction_monitoring`

Node statuses are `pending`, `ready`, `awaiting_input`, `awaiting_approval`, `running`, `satisfied`, `blocked`, `invalidated`, and `skipped`.

ML and causal stages default to `skipped`. ML may proceed only with a decision use, target, baseline, split strategy, leakage assessment and evaluation metric. Causal may proceed only with an estimand, treatment/outcome, assignment or identification strategy, explicit assumptions, validity/power checks and guardrails. In Phase 18, absence of those inputs produces `clarify` or `blocked`; no new causal estimator is built.

## Typed contracts

`backend/investigation/contracts.py` owns strict Pydantic contracts (`extra="forbid"`):

- `DecisionContract`: objective, decision, success criteria, constraints and allowed actions.
- `SemanticMapping`: concept, exact columns, role, unit/timezone, status, confidence, evidence and ambiguity candidates.
- `QualityRule` / `QualityContract`: typed rule, columns, comparison/threshold, severity and blocker behavior.
- `JourneyContract`: entity grain, event time, ordering, cohort/window and leakage-safe cutoff.
- `MetricContract`: name, grain, population/denominator, window, exclusions, unit, aggregation/operation reference and confirmation.
- `HypothesisContract`: statement, null/alternative, outcome/predictors, assumptions, alpha, multiplicity and effect-size requirement.
- `GateDecision`: `proceed | skip | clarify | blocked`, required inputs, reason and evidence.
- `EvidenceRef` / `Claim`: artifact/tool-call, dataset fingerprint, operation ID, uncertainty, limitations and permitted claim type.
- `LifecycleNode`: stable ID, stage, status, dependencies, required inputs/outputs, AnalysisSpec/operation reference, evidence IDs, blockers and gate.
- `InvestigationState`: investigation/revision, source fingerprints, current stage, all contracts/nodes, evidence, unresolved risks and limitations.

Existing `AnalysisSpecV3` remains the executable operation format. Investigation contracts reference its serialized operation/spec ID and adapters validate it; Phase 18 does not invent free-form executable formula text.

## Transition policy

Forward transitions require dependencies, deterministic gate satisfaction and required evidence. Backward movement requires a typed reason and invalidates all dependent nodes/evidence:

- semantic ambiguity or join failure → schema/semantics;
- quality failure → measurement/data quality;
- metric definition change → metric contract and invalidate stages 9–14;
- leakage → entity/journey and invalidate downstream model/statistical evidence;
- failed statistical assumptions → descriptive or metric stage;
- weak/unjustified ML → skip ML and return to descriptive decision work;
- unsupported causal design → block causal claims and return to hypothesis/statistical work;
- source fingerprint drift → authorization/discovery and invalidate all source-dependent evidence;
- user revision → named earlier stage with recorded reason.

Every transition carries expected revision, state/action hash and idempotency key. Repeating an unchanged transition returns `NO_PROGRESS`; it does not loop indefinitely.

## Frozen persistence interface for parallel Wave 1

Contracts and persistence can be implemented concurrently because persistence treats validated lifecycle state as canonical JSON and does not import the Pydantic contracts. The boundary is frozen:

- schema version: `investigation.lifecycle.v1`;
- state payload: JSON object; caller validates it before storage;
- hash: SHA-256 of canonical UTF-8 JSON (`sort_keys=True`, compact separators);
- revisions: integer starting at 1 and incrementing exactly by one;
- first write: caller supplies `expected_revision=0`; a successful first append returns revision `1`;
- methods:
  - `append_investigation_state(investigation_id, payload, expected_revision, idempotency_key) -> record`;
  - `get_investigation_state(investigation_id, revision=None) -> record`;
  - `transition_investigation_state(investigation_id, from_revision, to_revision, from_stage, to_stage, reason, invalidated_node_ids, invalidated_evidence_ids, idempotency_key) -> record`;
  - `list_investigation_transitions(investigation_id) -> list[record]`.

Snapshot records return exactly:

- `id`, `investigation_id`, `revision`, `schema_version`, `state_hash`, `payload`, `idempotency_key`, `created_at`.

`payload` is the decoded JSON object; all other identifiers/timestamps are strings except integer `revision`.

Transition records return exactly:

- `id`, `investigation_id`, `from_revision`, `to_revision`, `from_stage`, `to_stage`, `reason`, `invalidated_node_ids`, `invalidated_evidence_ids`, `idempotency_key`, `created_at`.

Revision fields are integers and invalidation fields are decoded string lists. Store methods return new record objects rather than mutable internal state.

The store rejects non-object JSON, wrong schema version, stale revisions, duplicate revision/hash conflicts, corrupt rows and cross-investigation transition references. Identical idempotency replay returns the original row.

## LLM boundary

The LLM may propose objectives, mappings, hypotheses, gates, node ordering and explanations. Deterministic code validates contracts/graphs, fingerprints, columns/roles, metrics/quality rules, registered operations, evidence sufficiency, invalidations and claim strength. Model prose/confidence is never evidence and model-supplied numerical results are rejected.

## Acceptance threats

- ambiguous roles auto-confirmed;
- source fingerprint change without invalidation;
- denominator/window edit leaving downstream evidence valid;
- quality blocker followed by analysis execution;
- leakage not forcing a backward transition;
- optional ML/causal work proceeding without required inputs;
- causal language emitted without a satisfied causal gate;
- cycles/unknown dependencies, stale revision or concurrent transitions;
- foreign dataset/investigation evidence satisfying a gate;
- unknown tools or model-supplied numbers treated as results;
- repeated unchanged replanning looping instead of `NO_PROGRESS`;
- corrupt stored JSON, malformed/extreme/Unicode contracts;
- restart loading any state other than the latest committed revision.

## Dirty-worktree constraints

Do not modify user-owned dirty files in Phase 18: `backend/dataset_engine/loader.py`, `backend/dataset_engine/semantic_schema.py`, `backend/workflows/folder_reconciler.py`, `src/App.jsx`, and their dirty tests. Home Copilot integration is backend-only in this phase.

