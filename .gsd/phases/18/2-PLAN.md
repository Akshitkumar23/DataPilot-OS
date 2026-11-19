---
phase: 18
plan: 2
wave: 2
depends_on:
  - "1"
autonomous: true
files_modified:
  - backend/investigation/engine_adapters.py
  - backend/investigation/gates.py
  - backend/investigation/orchestrator.py
  - backend/api/chat.py
  - tests/test_investigation_engine_adapters.py
  - tests/test_investigation_chat_flow.py
  - tests/test_phase18_adversarial.py
  - .gsd/phases/18/VERIFICATION.md
must_haves:
  truths:
    - Existing deterministic engines produce lifecycle evidence instead of being duplicated.
    - Home Copilot Plan/Act can pause, revise backward and resume the exact durable investigation.
    - Quality, leakage, ML and causal gates fail closed and unsupported claims never ship.
    - Every result/claim is linked to the correct source fingerprint, operation and artifact.
  artifacts:
    - backend/investigation/engine_adapters.py
    - backend/investigation/gates.py
    - backend/investigation/orchestrator.py
    - tests/test_phase18_adversarial.py
---

# Phase 18 Plan 2 — Deterministic Gates, Home Copilot Integration and Verification

## Dependency order

| Package | Wave | Depends on | Exact boundary |
|---|---:|---|---|
| C — adapters/orchestration | 2 | Plan `1` packages A+B | investigation adapters/orchestrator, chat, focused tests |
| D — independent verifier | 3 | C | adversarial test and verification report only |

Package D may draft black-box cases from requirements while C executes, but it must run and commit final evidence only after C lands.

### Package C — Deterministic lifecycle adapters and Home Copilot flow

<task type="auto">
  <name>Adapt existing analytical engines to lifecycle gates</name>
  <files>backend/investigation/engine_adapters.py, backend/investigation/gates.py, tests/test_investigation_engine_adapters.py</files>
  <action>
    Create thin adapters over existing profiler, grounding, feasibility, typed operators, leakage, ML, reporting and receipt components. Normalize their real outputs into EvidenceRef/GateDecision without recomputing numbers. Enforce fingerprint/column/operation provenance, quality blockers, metric confirmation, statistical assumptions, leakage invalidation, explicit ML justification and causal fail-closed policy. Unknown tools, prose-only/model-supplied numbers and foreign evidence fail. AVOID importing dirty loader/semantic-schema files directly or adding causal estimators/duplicate EDA/ML implementations.
  </action>
  <verify>.\.venv\Scripts\python.exe -m pytest tests\test_investigation_engine_adapters.py -q</verify>
  <done>Every lifecycle gate has a deterministic adapter or an explicit clarify/blocked/skip result; evidence is source/operation-bound; unsupported causal claims and unjustified ML are rejected.</done>
</task>

<task type="auto">
  <name>Route Home Copilot data-science Plan/Act through durable investigation state</name>
  <files>backend/investigation/orchestrator.py, backend/api/chat.py, tests/test_investigation_chat_flow.py</files>
  <action>
    Add a lifecycle orchestrator that validates proposed InvestigationState, persists immutable revisions, selects the next ready node, invokes only registered deterministic adapters during Act, records evidence/artifacts/events, applies gate results and pauses on ambiguity/blockers/approval. Plan is read-only and may propose/revise contracts but cannot execute analytical operations. Act requires the existing exact Phase-17 approval/source fingerprint contract. Backward transitions invalidate downstream evidence and restart resumes the latest committed revision. Preserve current workspace/coordinated two-stage behavior and all non-data chat paths. No new UI/studio and no edits to dirty `src/App.jsx`.
  </action>
  <verify>.\.venv\Scripts\python.exe -m pytest tests\test_investigation_chat_flow.py tests\test_plan_act_contract.py tests\test_phase17_adversarial.py -q</verify>
  <done>A generic dataset request creates a durable decision-to-monitoring investigation; ambiguous semantics/metrics pause; quality/leakage causes correct rollback; optional stages skip correctly; restart/replay/fingerprint changes fail closed; claims cite evidence.</done>
</task>

### Package D — Independent adversarial lifecycle verification

<task type="auto">
  <name>Break the lifecycle contract from the public behavior</name>
  <files>tests/test_phase18_adversarial.py, .gsd/phases/18/VERIFICATION.md</files>
  <action>
    Author black-box tests independently from implementation for ambiguity, schema drift, changed fingerprint, quality blockers, failed joins, denominator/window edits, leakage rollback, statistical assumption failure, ML skip/proceed requirements, unsupported causal wording, foreign evidence, stale/concurrent revisions, restart, cyclic dependencies, idempotency, NO_PROGRESS, corrupt JSON and evidence provenance. Include varied domains/datasets and Unicode/extreme/malformed values. Never weaken a valid test to pass; return production failures to Package C/A/B owners.
  </action>
  <verify>
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
    .\.venv\Scripts\python.exe -m pytest tests\test_phase18_adversarial.py tests\test_investigation_state_machine.py tests\test_investigation_lifecycle_persistence.py tests\test_investigation_engine_adapters.py tests\test_investigation_chat_flow.py tests\test_phase17_final_verification.py tests\test_phase17_adversarial.py tests\test_source_native_chat_and_dialog.py tests\test_source_authorization_security.py tests\test_inplace_chat_integration.py tests\test_plan_act_contract.py tests\test_workspace_path_security_adversarial.py tests\test_workspace_agent_acceptance.py tests\test_unified_agent_architecture.py tests\test_live_workspace_agent.py tests\test_investigation_store.py tests\test_agent_capability_policy.py -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    npm run build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  </verify>
  <done>All Phase-18 must-haves pass independently; report records exact commands/counts/exit codes/limitations; Phase-17 integrated acceptance remains green.</done>
</task>

## Phase completion verification

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.\.venv\Scripts\python.exe -m pytest tests\test_phase18_adversarial.py tests\test_investigation_state_machine.py tests\test_investigation_lifecycle_persistence.py tests\test_investigation_engine_adapters.py tests\test_investigation_chat_flow.py tests\test_phase17_final_verification.py tests\test_phase17_adversarial.py tests\test_source_native_chat_and_dialog.py tests\test_source_authorization_security.py tests\test_inplace_chat_integration.py tests\test_plan_act_contract.py tests\test_workspace_path_security_adversarial.py tests\test_workspace_agent_acceptance.py tests\test_unified_agent_architecture.py tests\test_live_workspace_agent.py tests\test_investigation_store.py tests\test_agent_capability_policy.py -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
npm run build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

## Success criteria

- All 14 stages exist as generic contracts, not domain hardcoding.
- Transitions/revisions/evidence are durable, reversible, restart-safe and race-safe.
- Existing engines compute all numbers; LLM output remains proposal/explanation only.
- ML and causal stages are optional fail-closed gates.
- Home Copilot remains the single surface and Plan stays non-mutating.
- Independent adversarial verification and Phase-17 regression pass before closure.

