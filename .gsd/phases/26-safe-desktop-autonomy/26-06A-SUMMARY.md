# Phase 26.6A — Durable File Undo Evidence

## Result

Implemented a single durable `FileEffectCoordinator` on top of the existing SQLite effect journal for create, overwrite, edit, patch, and move. Delete continues to use the existing quarantine manager and the same journal.

Every supported mutation now prepares and verifies its durable inverse before changing the target, then records `APPLIED -> VERIFIED -> COMMITTED`. Unsupported directories/reparse points, occupied move destinations, cross-volume moves, oversized before-images, private-DACL failures, and rollback-store quota exhaustion fail before mutation with `DURABLE_INVERSE_UNAVAILABLE`.

Rollback verifies the committed after-hash before removing or overwriting anything. It is restart-safe and one-shot; a repeated request reports `already_consumed`. Ambiguous startup states become `NEEDS_ATTENTION` instead of being guessed or replayed.

The old RAM checkpoint path and its Copilot caller were retired. Effect metadata carries run ID, tool-call ID, canonical arguments hash, idempotency key, blob hash/reference information, and retention time. Windows rollback blobs receive and verify a protected owner+SYSTEM DACL through Win32 APIs, without invoking a shell.

## Owned files changed

- `backend/agent/effect_journal.py`
- `backend/agent/file_effects.py` (new)
- `backend/agent/tools.py`
- `backend/agent/checkpoints.py`
- `backend/agent/copilot_tools.py`
- `tests/test_durable_file_mutation_undo.py` (new)
- `tests/test_file_effect_entrypoint_enforcement.py` (new)

## Verification

Command:

`\.venv\Scripts\python.exe -m pytest -q tests/test_durable_file_mutation_undo.py tests/test_effect_journal.py tests/test_quarantine_delete.py tests/test_file_effect_entrypoint_enforcement.py tests/test_copilot_effect_undo.py`

Result: **23 passed**, exit code 0.

Python compilation of every owned production module passed. `git diff --check` passed (only existing LF/CRLF notices).

The broader planned suite produced **27 passed, 2 unrelated failures**: the command-execution test expects execution while the parallel isolation package correctly reports isolation unavailable, and the frozen Home-view hash is stale after prior UI work. All file-mutation and task-rollback cases in that suite passed.

## Fan-in requirement

`backend/core/run_events.py` is owned by parallel package 26-06B. Its `undo_run_effects` dispatcher must route `quarantine_path` effects to `QuarantineManager.restore` and `file_*` effects to `FileEffectCoordinator.rollback`. This integration was explicitly reported to the orchestrator and was not edited here to avoid violating parallel file ownership.

## Git preservation

Owned production targets were already dirty/untracked before this package. No staging, reset, revert, amend, or commit was performed; verified changes remain in the shared working tree for orchestrator fan-in.

## Isolation fan-in follow-up

Removed the final PID-only `taskkill` subprocess fallback from `backend/agent/tools.py`. `cancel_running_command` now terminates only objects retaining the broker-owned `terminate_tree` capability; the legacy PID shim fails closed and cannot signal a reused/unverified PID. Regression plus process-inventory/broker suites: **10 passed**. Structural scan finds no `subprocess.run(` in `backend/agent/tools.py`; compilation and scoped diff checks pass.
