---
phase: 17
verified: 2026-11-19T14:04:17+05:30
status: passed
score: 8/8 must-haves verified
is_re_verification: true
gaps: []
---

# Phase 17 Verification

## Verdict

**Passed. Phase 17 is ready to close.** The first hostile run exposed two production state-boundary gaps and two stale regression assertions. Fixes landed without weakening the adversarial tests; re-verification passed every Phase 17 must-have.

## Must-Haves

### Truths

| Truth | Status | Evidence |
|---|---|---|
| Plans and tasks survive restart with version/idempotency protection | VERIFIED | Hostile restart/stale-version/event-idempotency checks passed. |
| Capability approvals bind task/version/tool/arguments/grants and cannot replay | VERIFIED | Scope-expansion and replay attacks were rejected. |
| Python/npm-style subprocesses do not auto-run without a real sandbox | VERIFIED | Autonomous Python returned `APPROVAL_REQUIRED`; focused security suite passed. |
| Tokenless backend cannot bind non-loopback | VERIFIED | `validate_bind_host("0.0.0.0")` failed closed. |
| Local datasets are read in place with a scoped grant and no hidden upload | VERIFIED | Unicode-path source remained unchanged; upload directory did not gain a file. |
| Model/planner outage is explicit and never fake success | VERIFIED | Plan endpoint returned HTTP 503 / `INTENT_PLANNER_UNAVAILABLE`. |
| Act executes only an explicitly approved exact plan | VERIFIED | Approval-false read-only Act is rejected before the executor; approval/plan/version identity remains exact. |
| Cancellation cannot rewrite a terminal outcome | VERIFIED | Cancelling a succeeded task returns conflict and preserves `succeeded`. |

### Artifacts

| Path | Exists | Substantive | Wired |
|---|---:|---:|---:|
| `backend/persistence/investigation_store.py` | yes | yes | yes |
| `backend/persistence/migrations/001_investigation_store.sql` | yes | yes | yes |
| `backend/agent/permissions.py` | yes | yes | yes |
| `backend/api/chat.py` | yes | yes | yes |
| `backend/api/agent.py` | yes | yes | yes |
| `backend/api/datasets.py` | yes | yes | yes |
| `src/App.jsx` | yes | yes | yes; pre-existing user telemetry hunks remain uncommitted |
| `tests/test_phase17_adversarial.py` | yes | yes | yes |

### Key Links

| From | To | Via | Status |
|---|---|---|---|
| Home Copilot Plan | SQLite plan version | `/api/chat` durable persistence | VERIFIED |
| Home Copilot Act | exact durable plan | `get_plan_version(plan_id, version)` | VERIFIED |
| Home Copilot Act | exact approval boundary | explicit approval before executor | VERIFIED |
| Native source | source grant | `connect_local_dataset` fingerprint and grant | VERIFIED |
| Durable task | resumable client events | status/events endpoints | VERIFIED |
| Cancel endpoint | terminal state machine | optimistic terminal transition | VERIFIED |

## Empirical Evidence

1. `python -m pytest tests/test_phase17_adversarial.py -q`  
   Initial result: **8 passed, 2 failed**. Production was fixed. Unchanged hostile re-run: **10 passed** in 6.63s.

2. Planned integration regression command  
   Initial result: **75 passed, 10 skipped, 2 failed**. The unsafe autonomous-command expectation and brittle line-range SHA assertion were replaced with approval-aware and behavioral contracts. Re-run: **77 passed, 10 skipped** in 87.77s.

3. `python -m pytest tests/test_investigation_store.py tests/test_agent_capability_policy.py -q`  
   Result: **25 passed** in 7.78s.

4. `npm run build`  
   Result: **passed**, 1,809 modules transformed in 819ms. The existing large-chunk warning remains non-blocking.

5. Anti-pattern scan over Phase 17 production diff  
   Result: no new TODO/FIXME/HACK/placeholder/empty-exception matches.

## Fixes Proven by Re-verification

- `0b04e1d`: explicit Act approval plus terminal-state protection.
- `8ae5c02`: approved command workspace resolution restored without an unsafe bypass.
- `446bfe0`: command acceptance now exercises one-use approval.
- `54f9c2a`: brittle App line hash replaced by behavioral source-native contract.

## Limitations

- Visual desktop interaction was not manually inspected; the production Vite build passed and the source-native renderer branch is covered by focused tests.
- Windows OS-level subprocess sandboxing is not implemented in Phase 17; command approval therefore remains mandatory by design.
- Test execution creates untracked `backend/data/investigations.sqlite3`; it must stay uncommitted and should be handled by runtime data-directory configuration or ignore policy.
