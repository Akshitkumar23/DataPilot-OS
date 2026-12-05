# Phase 26.6D Evidence — Windows Isolation and MCP

## Implemented

- Added `backend/agent/windows_native.py` with suspended child creation, pre-resume Job assignment, `KILL_ON_JOB_CLOSE`, active-process, process/job-memory, CPU-time, and no-breakaway limits.
- Reduced mode now lowers the child to Low Integrity and requires an explicit manifest-bound reduced-isolation grant. A failed Job/IL operation denies launch.
- Executable SHA-256 is captured in every command manifest and rechecked immediately before launch.
- Normal/automatic execution still requires policy-bound AppContainer. The OS export is feature-detected; an export without a usable binding fails closed.
- Desktop UIA worker uses the fixed, hash-pinned module schema and the same Job-owned native launcher.
- stdio MCP uses `CommandBroker.start_streaming`; no direct `Popen` remains. When AppContainer is unavailable, server listing exposes the exact manifest hash and the server stays disabled until that hash is explicitly approved for reduced isolation.
- Git worktree helpers and licensing probes use the Job-owned trusted-helper contract. Ollama no longer auto-spawns an unowned daemon.
- Both legacy generated-code launchers return an explicit isolation-required error before their old subprocess implementation.

## Verification

- D1 gate: `22 passed`.
- D2 gate: `29 passed`.
- Combined isolation, desktop, MCP, extension, networking, licensing and regression gate: `102 passed, 1 warning`.
- Live desktop worker `ping` returned successfully from a Job-owned worker.
- Live child/grandchild cancellation test confirmed Job termination removes the descendant.
- Live Low Integrity test confirmed the reduced process cannot write into a normal workspace directory.
- Python compilation and scoped `git diff --check` passed.

## Honest limits

- This Windows build does not expose a usable policy-bound `CreateProcessInSandbox` adapter. Automatic command/MCP execution therefore remains denied; only an exact approved Low-Integrity + Job reduced mode can run.
- Reduced mode constrains integrity, process tree, CPU, memory and process count, but does **not** enforce filesystem read allowlists or outbound-network allowlists. The API reports this explicitly.
- The reduced token is Low Integrity but not a full AppContainer capability token. It must not be marketed as equivalent to AppContainer.
- `backend/agent/tools.py` still contains a legacy `taskkill` subprocess fallback at its cancellation boundary. That file belongs to package 26-06A and was reported to the orchestrator to avoid a concurrent edit conflict.
- Old `Popen` text remains inside two explicitly production-disabled generated-code implementations; their public entry points fail before reaching it.

## Worktree preservation

No commit or staging was attempted. Several targets were already modified or untracked before 26-06D; exact working-copy changes were retained without reset, revert or amend.
