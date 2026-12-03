---
phase: 26
plan: 2
completed_at: 2026-12-03
---

# Summary: Target-Bound Desktop Observe–Act Core

## Results

- Added versioned target, selector, observation, action, evidence, and risk-policy contracts.
- Added a persistent, isolated desktop worker with a fixed JSON method allowlist and timeout cancellation.
- Added generic UIA capability discovery and pattern actions without app names, titles, or coordinates.
- Added exact, one-use target-window capture grants and target-relative physical-pixel validation.
- Added fail-closed checks for stale/reused targets, focus theft, ambiguous selectors, credentials, locked/secure desktops, unverifiable integrity, and missing capture providers.

## Tasks Completed

| Task | Commit | Verification |
|---|---|---|
| Contracts, evidence, deterministic policy, and single-writer lease | `9ee221c` | 14 tests passed |
| Isolated UIA worker, broker, and pinned dependencies | `de21e56` | 10 target/worker tests passed; dependency dry-run passed |
| DPI-safe capture and coordinate fallback | `b568128` | 17 DPI/identity tests passed |

## Verification Evidence

- Combined adversarial suite: `31 passed in 0.86s`.
- `python -m pip install --dry-run -r requirements-desktop.txt`: resolved pinned `pywinauto==0.6.9`, `psutil==7.2.2`, and `comtypes==1.5.0` successfully.
- `python -m compileall -q backend/desktop`: exit code 0.
- Hardcoding scan for Excel, Chrome, and Power BI names in `backend/desktop`: no matches.
- `git diff --check` for all Plan 26.2 paths: exit code 0.
- Persistent-worker smoke: two requests used the same worker PID and both returned protocol version 1.

## Deviations

- Added direct Windows token-integrity and interactive-desktop checks because treating an unknown target as medium integrity would violate fail-closed behavior.
- Converted the broker from one-request workers to a persistent isolated worker because cached UIA observations must survive between observe and act.
- Shared-index race: commit `de21e56` also contains security worker files that were staged concurrently. No code was lost or reverted; the parent orchestrator and security worker were notified immediately. Desktop-owned changes in that commit remain individually listed by `git show`.

## Remaining Integration Boundary

Plan 26.3 must supply the exact Windows Graphics Capture/Electron provider, validate privileged IPC senders, and bind durable approval tokens. Until then, capture returns `capture_unavailable`; it never falls back to primary-screen capture.
