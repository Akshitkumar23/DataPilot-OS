# Phase 17 Research — Unified Durable Agent Runtime

## Finding

The current product has two disconnected systems: Home Copilot Plan/Act and the workspace-agent APIs/tools. Phase 17 should unify them rather than create a third orchestrator.

## Reusable implementation

- `backend/api/chat.py`: Plan/Act conversation contract.
- `backend/persistence/workflow_store.py`: current plan persistence; migrate rather than extend unsafe whole-file JSON writes.
- `backend/agent/{registry,tools,security,permissions,orchestrator,evidence,audit}.py`: typed actuator base.
- `backend/api/agent.py`: task/approval/cancel/rollback/evidence endpoints.
- `backend/api/datasets.py`: source-native connection.
- `electron/main.cjs` and `electron/preload.cjs`: native source selection.
- `src/App.jsx`: one intended Home Copilot surface.

## Blocking risks

1. Agent task and rollback state is memory-only.
2. Workflow JSON persistence is non-transactional and can silently ignore corruption.
3. Python/pytest/npm verification commands may bypass approval despite lacking an OS sandbox.
4. API authentication is fail-open when the token is missing; unsafe on non-loopback binding.
5. Typed paths need explicit scoped grants.
6. Home Copilot does not route to the agent task APIs.

## Product decisions

- SQLite is the canonical task/investigation store.
- Plan remains read-only; Act executes an exact persisted plan version.
- Native-selected sources are read in place; upload is an explicit remote/browser fallback.
- Command execution remains approval-required until a proven sandbox exists.
- Computer use and dead-code deletion are later phases.
- LLM proposes typed decisions; deterministic code authorizes, computes, mutates, and verifies.

## Evidence threshold

No Phase 17 task is complete without test output, build proof where applicable, and append-only progress/PRD updates. Independent adversarial tests must include replay, stale version, path escape, restart, concurrency, corrupt persistence, and command-bypass attempts.
