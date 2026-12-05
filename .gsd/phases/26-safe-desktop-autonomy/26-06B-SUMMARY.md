---
phase: 26
plan: 06B
status: complete
completed_at: 2026-12-03
---

# 26-06B Summary: Crash-safe Resume Outcomes

## Result

- Resume checkpoints now persist immutable per-tool dispatch intent before execution.
- Tool results, hashes, effect IDs, and sanitized replay data are durably committed before the agent advances.
- Restart recovery injects known terminal results exactly once and never reruns them.
- An uncertain consequential dispatch changes the run to `needs_attention`; it is never reopened as paused.
- Tool-call ID/arguments/idempotency drift and ledger tampering fail closed.
- File-mutation Undo dispatch now routes quarantine effects to `QuarantineManager` and `file_*` effects to `FileEffectCoordinator`.

## Owned files

- `backend/core/run_events.py`
- `backend/agent/copilot_agent.py`
- `backend/api/chat.py`
- `tests/test_resume_outcome_recovery.py`

All production targets were already dirty or untracked before this package. Changes were left unstaged to preserve unrelated user work and avoid the shared-index race documented earlier in Phase 26.

## Verification evidence

- `pytest tests/test_resume_outcome_recovery.py tests/test_copilot_resume_durable.py tests/test_ux_phase4_run_control.py` → **25 passed**.
- `pytest tests/test_resume_outcome_recovery.py tests/test_copilot_resume_durable.py tests/test_copilot_effect_undo.py` → **12 passed**.
- `pytest tests/test_copilot_agent.py tests/test_copilot_react_agent.py -k "not live"` → **19 passed, 1 deselected**.
- Python compilation for all three production files → exit 0.
- Scoped `git diff --check` → exit 0.

## Crash cases proven

- Crash before dispatch: checkpoint becomes resumable.
- Crash after consequential dispatch with no provable outcome: `needs_attention`.
- Crash after outcome commit but before checkpoint advance: stored result is injected; invocation count stays one.
- Duplicate concurrent owner: rejected.
- Changed arguments or idempotency identity: rejected.
- Tampered ledger: rejected before and after manager restart.
- Failed stream after consequential dispatch: cannot silently reopen the run.

## Notes

- Raw screenshots/binary data and secret-shaped fields are not persisted in replay results.
- Recovery is intentionally conservative: an external side effect without a durable terminal outcome requires human attention.
