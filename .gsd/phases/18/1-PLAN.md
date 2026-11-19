---
phase: 18
plan: 1
wave: 1
depends_on: []
autonomous: true
files_modified:
  - backend/investigation/__init__.py
  - backend/investigation/contracts.py
  - backend/investigation/state_machine.py
  - tests/test_investigation_state_machine.py
  - backend/persistence/migrations/002_investigation_lifecycle.sql
  - backend/persistence/investigation_store.py
  - tests/test_investigation_lifecycle_persistence.py
must_haves:
  truths:
    - Lifecycle meaning and transition rules are strict, generic and dataset-independent.
    - State revisions and transitions survive restart and reject stale/concurrent writes.
    - Backward transitions invalidate dependent evidence and unchanged retries stop.
  artifacts:
    - backend/investigation/contracts.py
    - backend/investigation/state_machine.py
    - backend/persistence/migrations/002_investigation_lifecycle.sql
---

# Phase 18 Plan 1 — Contracts and Durable Lifecycle Foundation

## Objective

Create the strict 14-stage scientific-investigation contracts and transactional immutable state history. Packages A and B run concurrently because their serialized boundary is frozen in `RESEARCH.md`; they modify no common files except Package B's existing store file, which Package A never touches.

## Wave 1 parallel dispatch

| Package | Depends on | Exact boundary |
|---|---|---|
| A — contracts/state policy | none | `backend/investigation/*`, `tests/test_investigation_state_machine.py` |
| B — durable revisions/transitions | none | migration 002, `investigation_store.py`, persistence test |

### Package A — Strict contracts and reversible transition policy

<task type="auto">
  <name>Implement lifecycle contracts and deterministic transition state machine</name>
  <files>backend/investigation/__init__.py, backend/investigation/contracts.py, backend/investigation/state_machine.py, tests/test_investigation_state_machine.py</files>
  <action>
    Implement the exact lifecycle vocabulary and strict Pydantic contracts in `RESEARCH.md`. Reuse AnalysisSpecV3 by reference/validation; do not add a second executable plan DSL. Implement a pure transition function that validates dependencies/evidence, legal forward/backward moves, downstream invalidation, source/metric/leakage-specific rollback rules, optional ML/causal gates, revision budget, state/action hash and NO_PROGRESS. Claim validation must reject causal/predictive language unless the corresponding gate is satisfied. AVOID executing tools, mutating datasets or importing the persistence layer; this module owns meaning and policy only.
  </action>
  <verify>.\.venv\Scripts\python.exe -m pytest tests\test_investigation_state_machine.py -q</verify>
  <done>All 14 stages and statuses validate; invalid/cyclic/foreign evidence fails; backward invalidation is deterministic; ML/causal default skip; repeated unchanged transition returns NO_PROGRESS; tests cover Unicode/malformed/extreme inputs.</done>
</task>

### Package B — Immutable lifecycle persistence

<task type="auto">
  <name>Persist versioned lifecycle snapshots and append-only transitions</name>
  <files>backend/persistence/migrations/002_investigation_lifecycle.sql, backend/persistence/investigation_store.py, tests/test_investigation_lifecycle_persistence.py</files>
  <action>
    Add `investigation_state_versions` and `investigation_transitions` tables with foreign keys, unique revision/idempotency constraints and useful lookup indexes. Implement the frozen methods and exact returned record fields from `RESEARCH.md` using canonical JSON hashing, transactions and optimistic expected revision. The first append requires `expected_revision=0` and returns revision 1. Persistence accepts only schema-versioned JSON objects and remains independent of Pydantic contract imports. Surface corrupt JSON/schema/hash/migration errors explicitly. AVOID mutable current-state rows or whole-file JSON persistence because restart/concurrency truth must be append-only.
  </action>
  <verify>.\.venv\Scripts\python.exe -m pytest tests\test_investigation_lifecycle_persistence.py tests\test_investigation_store.py -q</verify>
  <done>First write with expected_revision=0 returns the exact frozen snapshot fields at revision 1; restart restores exact latest/selected revision; stale and concurrent writes fail closed; idempotent replay returns the original record; transition fields decode to the frozen types; corrupt/cross-investigation data is rejected; Phase-17 store tests remain green.</done>
</task>

## Integration verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_investigation_state_machine.py tests\test_investigation_lifecycle_persistence.py tests\test_investigation_store.py -q
```

## Completion rule

Both packages require separate atomic commits and captured exit-code-zero evidence. Do not begin Plan 2 until the frozen serialized contract and combined foundation suite pass.

