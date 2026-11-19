---
phase: 17
plan: 1
completed_at: 2026-11-19
---

# Summary: Unified Durable Agent Runtime

## Results

- Four planned packages plus review-driven remediation completed.
- Final independent acceptance: 153 passed, 10 skipped; Vite build passed with 1,809 modules.
- Twelve of twelve Phase-17 acceptance truths verified.

## Delivered

- Transactional SQLite investigations, plans, tasks, events, grants, approvals, artifacts, checkpoints, and restart/resume.
- Exact task/version/tool/arguments/grants-bound one-use approvals with atomic consumption.
- Home Copilot data, workspace, and coordinated routing with durable evidence.
- Two-stage coordinated execution: DS evidence first, resolved workspace plan review second, mutation only after fresh approval.
- Source-native authorize-before-read flow with path-bound grants and no hidden desktop upload.
- Scoped workspace verification, real cancellation boundaries, fail-closed command policy, restricted local API trust, PII scan failure reporting, and explicit Graph 501.

## Atomic Commits

Core: `04dc2d3`, `f17b494`, `ad9d40c`, `0b04e1d`, `fe6a9d7`.  
Regression/security remediation: `8ae5c02`, `446bfe0`, `54f9c2a`, `75a4899`, `6e7b378`, `2c9a1c0`, `db2a652`, `55affaf`, `66a3836`.  
Final review fixes: `5ac8af9`, `bac82ae`, `e994be1`, `8a06849`.

## Deviations Applied

- Added `backend/agent/tools.py` to Package B to validate command working directories before approval and close the verification self-approval path.
- Added review-driven remediation for actual workspace routing, coordinated DS-to-workspace evidence dependency, source authorization before reads, local API trust, cancellation, and atomic approval bindings.
- Existing Electron picker already returned original absolute paths; no Electron main/preload change was needed.

## Verification

- `.gsd/phases/17/VERIFICATION.md`: PASS.
- Integrated Phase-17 suite: 153 passed, 10 skipped.
- Vite production build: passed, 1,809 modules.
- Fresh ponytail review: Ship.
- Existing user-owned `src/App.jsx` memory-telemetry changes remained uncommitted and untouched.

## Intentional limitations carried forward

- Windows OS-level subprocess sandbox is Phase 19.
- Packaged Electron live UI was not manually exercised in this phase.
- Bundle-size advisory is pre-existing and non-blocking.
