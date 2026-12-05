---
phase: 26
plan: 3
status: implemented_verified_unstaged
completed_at: 2026-12-03T16:00:00+05:30
---

# Summary: Copilot Integration, Durable Resume, and Honest UI

## Results

- Added versioned, checksummed, atomic JSON run checkpoints with single-executor resume ownership and restart recovery.
- Copilot resumes from saved LLM/tool state and does not replay completed tool-call IDs.
- Run Undo is derived only from committed reversible effects in the SQLite effect journal; non-reversible effects never advertise Undo.
- Registered six generic desktop tools and a narrow authenticated desktop API over the isolated UIA worker.
- Added exact target-window capture grants, backend identity revalidation, one-use grant consumption, sender/origin-validated Electron IPC, local short-lived artifacts, SHA-256 integrity, and no primary-screen fallback.
- Added real Ollama capability gating: image bytes are sent only when `/api/show` declares `vision`; text-only models receive no image payload.
- Added explicit Open Folder choices, workspace Browse, durable Resume, per-message Undo, honest expanded-scope wording, and exact-window screen attachment.
- Copilot delete effects now carry the originating run ID into quarantine so their journal entries can be undone after completion.

## Verification

- Resume/effect/desktop integration tests: `11 passed, 1 warning`.
- Planned durable run-control suite: `22 passed, 1 warning`.
- Desktop/Copilot policy suite: `61 passed`; the only failure in the broader command was the known stale legacy assertion that expects the removed unsafe full-access containment bypass.
- Electron/workspace/stream/UI contract tests: `7 passed`.
- Vite production build: `1811 modules transformed`, exit code 0.
- Python compileall for all touched backend modules: exit code 0.

## Commit status

No Plan 26.3 commit was created. Most integration targets were already heavily modified or entirely untracked before this plan. Committing them would capture unrelated user work, so all verified Plan 26.3 edits remain in the shared working tree as required by the preservation rule.

## Honest limits

- Raw coordinate injection remains disabled with `POINTER_PROVIDER_UNAVAILABLE` until a verified target-bound Windows input provider exists.
- Live Excel/Chrome/Power BI manipulation still requires installing the pinned desktop dependency and running on an unlocked, same-integrity interactive Windows desktop.
- AppContainer/Job Object enforcement is outside Plan 26.3 and remains truthfully reported as reduced isolation by Plan 26.1.
