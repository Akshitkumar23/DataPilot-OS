---
phase: 26
plan: 6
gap_closure: true
wave: remediation
depends_on: [26-05]
autonomous: true
status: ready_for_execution
packages:
  - id: 26-06A
    name: durable-file-undo
    wave: 1
  - id: 26-06B
    name: crash-safe-resume-outcomes
    wave: 1
  - id: 26-06C
    name: desktop-run-ownership
    wave: 2
    depends_on: [26-06A]
  - id: 26-06D
    name: windows-isolation-and-mcp
    wave: 1
must_haves:
  truths:
    - Every successful create, edit, patch, move, or delete either has a durable verified inverse or is blocked before mutation.
    - A backend crash during Resume never causes an uncertain consequential tool call to be replayed.
    - Every mutating desktop observe-act run has one global owner and enforced action, time, stale-state, and no-progress limits.
    - Commands and stdio MCP processes use an enforceable Windows process boundary; unavailable AppContainer support fails closed unless a separately bound reduced-isolation grant is explicit.
  artifacts:
    - Durable content-addressed before-images and journaled file-effect rollback exist.
    - Per-tool durable outcome records and restart reconciliation exist.
    - Desktop lease/budget enforcement is in the shared service used by API and Copilot paths.
    - Windows Job Object/AppContainer adapters and brokered stdio MCP transport exist.
---

# Plan 26.6: Close Production-Readiness Blockers

<objective>
Close the four blockers from independent Phase 26 verification without adding a second rollback, desktop, or process-execution architecture.

Purpose: DataPilot may only claim safe local autonomy when its Undo, Resume, desktop loop, and process isolation statements are true after crashes and through every entry point.

Output: durable file rollback, exact tool-outcome recovery, globally owned desktop runs, and brokered Windows/MCP child processes.
</objective>

## Execution rules

- Wave 1 dispatches packages **26-06A**, **26-06B**, and **26-06D** together; their production-file ownership does not overlap.
- Wave 2 starts **26-06C** only after 26-06A finishes because both intentionally update `backend/agent/copilot_tools.py`.
- Each package executes its two tasks sequentially in fresh worker contexts; the task-level file lists below are the staging/commit boundary. Package 26-06D is intentionally broad, so D1 must finish and pass before a fresh context starts D2.
- A separate verifier runs only after all four packages pass their focused gates.
- Before editing, each worker records `git status --short`, SHA-256 hashes, and `git diff -- <owned files>` in its summary. Never reset, revert, amend, or overwrite pre-existing user changes.
- Parallel workers must not share the Git index. They edit and test only. After fan-in, the orchestrator may stage/commit one package at a time with exact owned paths and `git diff --cached --name-only`. If a target was already dirty and exact new-hunk staging is not provably safe, leave it verified but unstaged and record that exception; preservation outranks commit ceremony.
- No `git add .`, no weakened tests, no mock success path, and no silent fallback from AppContainer/Job/reduced isolation to ordinary execution.

## Package 26-06A — Durable Undo for every file mutation (Wave 1)

**Owned files**

- `backend/agent/effect_journal.py`
- `backend/agent/file_effects.py` (new)
- `backend/agent/tools.py`
- `backend/agent/checkpoints.py`
- `backend/agent/copilot_tools.py`
- `tests/test_durable_file_mutation_undo.py` (new)
- `tests/test_file_effect_entrypoint_enforcement.py` (new)

### Task A1 — Add a crash-safe file-effect coordinator

**Task files:** `backend/agent/effect_journal.py`, `backend/agent/file_effects.py`, `tests/test_durable_file_mutation_undo.py`

<action>
Extend the existing effect journal rather than creating another Undo store. Add a `FileEffectCoordinator` that writes a PREPARED record and durable before-state before mutation, then records APPLIED, VERIFIED, and COMMITTED with canonical paths and hashes. Store before-images in an ACL-restricted, content-addressed blob directory with atomic temp-write, flush/fsync, rename, quota, reference count, and retention metadata. On Windows, verify a current-user/app-only DACL; POSIX-style `chmod` alone is not accepted as proof.

Define exact inverse rules:

- create: record an absent-before marker; rollback removes the created object only when its current hash still equals the committed after-hash;
- edit/patch/overwrite: persist the original bytes/metadata before the atomic replacement; rollback refuses to overwrite a diverged current file;
- move/rename: record source inventory/hash and destination absence; rollback moves back only when both sides still match the committed state;
- delete: reuse quarantine and its inventory, never duplicate it.

Directories, reparse points, ACL-sensitive metadata, large files over quota, and cross-volume moves must obtain a verified durable inverse first or fail before mutation with `DURABLE_INVERSE_UNAVAILABLE`; this error has no approval bypass for the five advertised file-mutation tools. An LLM-declared `reversible` value is never sufficient. Correlate every effect with the durable `run_id + tool_call_id + canonical_args_hash + idempotency_key`, so Resume recovery can find a committed local effect even if the backend crashes before the tool result is written. Recovery examines actual hashes for every nonterminal state and marks ambiguous cases `NEEDS_ATTENTION` rather than guessing.
</action>

<verify>`.\.venv\Scripts\python.exe -m pytest -q tests/test_durable_file_mutation_undo.py tests/test_effect_journal.py tests/test_quarantine_delete.py`</verify>

<done>Crash injection after every transition leaves either the original or committed state recoverable; tampering/conflicts never overwrite data; unsupported snapshots block before mutation.</done>

### Task A2 — Route every file mutation through the coordinator and retire RAM Undo

**Task files:** `backend/agent/tools.py`, `backend/agent/checkpoints.py`, `backend/agent/copilot_tools.py`, `tests/test_file_effect_entrypoint_enforcement.py`, and only the A2 cases in `tests/test_durable_file_mutation_undo.py`

<action>
Route `create_file`, `edit_file`, patch/overwrite, `move_file`, and `delete_file` through the coordinator in the shared tool layer so Copilot, direct API, and registry calls cannot bypass it. Pass run/task/plan/approval identity into the journal. Replace `_capture_checkpoint_before_mutation` with effect preparation and derive UI Undo solely from committed journal records. Remove callers of the RAM-only `WorkspaceCheckpointStore`; delete or reduce `checkpoints.py` to a compatibility error shim only after `rg` proves no production caller depends on it. One-shot rollback must be idempotent and a second request must return an already-consumed result, not replay the inverse.
</action>

<verify>`.\.venv\Scripts\python.exe -m pytest -q tests/test_durable_file_mutation_undo.py tests/test_file_effect_entrypoint_enforcement.py tests/test_copilot_effect_undo.py tests/test_local_filesystem_agent.py`</verify>

<done>All five mutation families produce durable effect IDs, restart preserves Undo, non-reversible operations never show Undo, and structural tests find no production mutation path outside the coordinator/quarantine.</done>

## Package 26-06B — Crash-safe Resume outcomes (Wave 1)

**Owned files**

- `backend/core/run_events.py`
- `backend/agent/copilot_agent.py`
- `backend/api/chat.py`
- `tests/test_resume_outcome_recovery.py` (new)
- `tests/test_copilot_resume_durable.py`

### Task B1 — Persist per-tool intent and outcome

**Task files:** `backend/core/run_events.py`, `backend/agent/copilot_agent.py`, `tests/test_resume_outcome_recovery.py`

<action>
Add a versioned durable tool-outcome ledger to the existing run checkpoint contract. Before dispatch, atomically persist `{run_id, checkpoint_id, tool_call_id, canonical_args_hash, effect_class, idempotency_key, state=DISPATCHING}` and propagate that same immutable identity into the tool context and every local effect journal record. After dispatch, persist the normalized result hash, effect IDs, error/status, and `COMMITTED`/`FAILED` state before advancing the next-turn checkpoint. The canonical call hash and idempotency key must remain stable across resume; a changed call is rejected. Persist after every tool result, not only when the whole LLM turn ends.

Do not serialize live generators, DataFrames, secrets, or raw screenshots. For external tools, record provider idempotency/compensation evidence when available; otherwise classify them as consequential and outcome-uncertain on a crash.
</action>

<verify>`.\.venv\Scripts\python.exe -m pytest -q tests/test_resume_outcome_recovery.py tests/test_copilot_resume_durable.py`</verify>

<done>A committed result is injected exactly once after restart; duplicate tool-call IDs with different arguments fail closed; every consequential dispatch has durable intent before execution.</done>

### Task B2 — Reconcile interrupted `resuming` checkpoints

**Task files:** `backend/core/run_events.py`, `backend/api/chat.py`, `backend/agent/copilot_agent.py`, `tests/test_resume_outcome_recovery.py`, `tests/test_copilot_resume_durable.py`

<action>
On manager startup, scan `resuming` checkpoints. Restore a run to resumable only when every dispatched call has a known durable terminal outcome. Reuse stored committed results without re-execution. If a local effect can be found by the durable run/tool/call-hash identity and verified in the effect journal, reconcile it to the stored outcome even when the crash occurred before the effect ID was returned to the agent. Any consequential `DISPATCHING` call without provable outcome becomes `NEEDS_ATTENTION` with exact tool/effect details and cannot be automatically replayed. Clear stale executor ownership through compare-and-swap; never blindly change `resuming` back to `paused`.

Add crash injection tests for: before dispatch, after side effect/before outcome write, after outcome write/before checkpoint advance, duplicate concurrent resume, tampered ledger, and backend restart. Tests must assert invocation count, not merely final text.
</action>

<verify>`.\.venv\Scripts\python.exe -m pytest -q tests/test_resume_outcome_recovery.py tests/test_copilot_resume_durable.py tests/test_ux_phase4_run_control.py`</verify>

<done>Known outcomes resume without replay, uncertain consequential outcomes stop at `NEEDS_ATTENTION`, and only one executor can own a recovered run.</done>

## Package 26-06C — Desktop run ownership and budgets (Wave 2)

**Depends on:** 26-06A (shared `backend/agent/copilot_tools.py` ownership)

**Owned files**

- `backend/desktop/policy.py`
- `backend/desktop/service.py` (new; extracted shared service)
- `backend/api/desktop.py`
- `backend/agent/copilot_tools.py`
- `tests/test_desktop_loop_control.py` (new)
- `tests/test_desktop_tools_integration.py`

### Task C1 — Put the lease and budget in the shared desktop service

**Task files:** `backend/desktop/policy.py`, `backend/desktop/service.py`, `tests/test_desktop_loop_control.py`

<action>
Move the production `DesktopService` from the API module into `backend/desktop/service.py`; both FastAPI and Copilot must import the same singleton. Back the single-writer lease with an OS-wide named mutex (or an equivalently atomic cross-process primitive), not only a Python in-memory lock; the mutex must be abandoned/released by Windows when its owner process dies. Require a `run_id` for inspect, wait, capture-grant, and interact operations that participate in a run. Acquire one global mutating lease at the first mutating step and retain it across the observe-act sequence; read-only window listing may remain concurrent. Reject interleaving owners.

Enforce a durable `ActionBudget` per run: at most 8 actions, 60 seconds, 2 consecutive no-progress observations, one stale-element rediscovery, and one focus retry. Postconditions are typed deterministic UIA property/pattern predicates, not LLM prose. Persist budget/observation revisions before input; after backend restart, an interrupted mutating desktop run becomes `NEEDS_ATTENTION` and must start from a fresh observation rather than silently resetting its budget. Each action must consume budget before dispatch, revalidate HWND/PID/process-start/tree revision, perform one action, observe once, and verify its declared postcondition. Release on terminal success, cancel, refusal, timeout, worker death, backend startup recovery, and explicit run close. Never auto-retry a consequential action whose outcome is uncertain.
</action>

<verify>`.\.venv\Scripts\python.exe -m pytest -q tests/test_desktop_loop_control.py tests/test_desktop_policy_adversarial.py tests/test_desktop_target_identity.py`</verify>

<done>Two mutating runs cannot interleave; ninth/late/no-progress actions fail before worker input; locks release on every terminal path; target drift invalidates the action.</done>

### Task C2 — Bind API and Copilot entry points to the same lifecycle

**Task files:** `backend/api/desktop.py`, `backend/agent/copilot_tools.py`, `backend/desktop/service.py`, `tests/test_desktop_tools_integration.py`, and only the C2 cases in `tests/test_desktop_loop_control.py`

<action>
Pass the actual run ID from API requests and Copilot context to every service call; remove any direct broker call outside the shared service. Approval remains exact and one-use, and policy can only upgrade model-declared risk. Add run-close/cancel hooks so a terminated Copilot run cannot strand the desktop lease. Keep pointer injection disabled unless the already-verified provider is present; budgets do not authorize a missing provider.

Hostile tests must cover rapid duplicate actions, two owners, stale observation, focus theft, unexpected modal, cancel during wait, broker crash, locked/UAC desktop, and restart with an abandoned lease.
</action>

<verify>`.\.venv\Scripts\python.exe -m pytest -q tests/test_desktop_loop_control.py tests/test_desktop_tools_integration.py tests/test_phase26_adversarial.py`</verify>

<done>API and Copilot produce identical lease/budget decisions and no registered desktop tool can reach `DesktopBroker` directly.</done>

## Package 26-06D — Enforceable Windows isolation and brokered stdio MCP (Wave 1)

**Owned files**

- `backend/agent/windows_native.py` (new)
- `backend/agent/windows_sandbox.py`
- `backend/agent/command_broker.py`
- `backend/agent/command_manifest.py`
- `backend/agent/mcp_bridge.py`
- `backend/agent/subagent_runner.py`
- `backend/desktop/broker.py`
- `backend/execution/sandbox.py`
- `backend/intelligence/ollama_service.py`
- `backend/licensing/node_license.py`
- `backend/api/extensions.py`
- `tests/test_windows_job_isolation.py` (new)
- `tests/test_appcontainer_feature_detection.py` (new)
- `tests/test_mcp_broker_enforcement.py` (new)
- `tests/test_process_launch_inventory.py` (new)
- `tests/test_command_broker_enforcement.py`

### Task D1 — Launch every command inside a non-breakaway Job and AppContainer when supported

**Task files:** `backend/agent/windows_native.py`, `backend/agent/windows_sandbox.py`, `backend/agent/command_broker.py`, `backend/agent/command_manifest.py`, `backend/desktop/broker.py`, `tests/test_windows_job_isolation.py`, `tests/test_appcontainer_feature_detection.py`, `tests/test_command_broker_enforcement.py`

<action>
Implement a narrow Windows native adapter. Create child processes suspended, assign them to a Job Object before first instruction, then resume. Configure `KILL_ON_JOB_CLOSE`, active-process count, process/job memory, CPU/time limits, and no breakaway; cancellation closes/terminates the whole job. Bind PID plus creation time and executable hash, not PID alone. Sanitize environment and keep handles non-inheritable except declared stdio.

Feature-detect Microsoft `CreateProcessInSandbox`/AppContainer support at runtime. When available, launch with manifest-bound read-only/read-write roots and network disabled unless the brokered network policy explicitly allows it. Auto/normal execution requires AppContainer plus Job. If AppContainer is unavailable or policy binding fails, return `ISOLATION_UNAVAILABLE`; only an exact, hash-bound `allow_reduced_isolation` grant may run reduced mode. Reduced mode still requires a restricted token/low-integrity process plus the non-breakaway Job Object; if either control cannot be applied, deny execution. Its result must state that filesystem/network confinement is not enforced. Never use ordinary `Popen` as an unlabelled fallback. On non-Windows, deny Windows-local command execution rather than simulate safety.

Route the fixed desktop UIA worker launcher through the same Job-owned native launch primitive (without granting arbitrary manifest capability). It may remain outside AppContainer only because UIA requires same-user desktop access; that exception must be exact-module/hash pinned and covered by the structural process-launch allowlist.
</action>

<verify>`.\.venv\Scripts\python.exe -m pytest -q tests/test_windows_job_isolation.py tests/test_appcontainer_feature_detection.py tests/test_windows_sandbox.py tests/test_command_broker_enforcement.py tests/test_desktop_target_identity.py`</verify>

<done>Child and grandchild die on cancel/broker exit, process/resource limits are enforced, breakaway fails, unsupported AppContainer denies auto execution, and every result reports the measured isolation mode.</done>

### Task D2 — Route stdio MCP through the same streaming broker or disable it

**Task files:** `backend/agent/mcp_bridge.py`, `backend/agent/subagent_runner.py`, `backend/execution/sandbox.py`, `backend/intelligence/ollama_service.py`, `backend/licensing/node_license.py`, `backend/api/extensions.py`, `tests/test_mcp_broker_enforcement.py`, `tests/test_process_launch_inventory.py`

<action>
Add a broker-owned streaming child/session contract that exposes only declared stdin/stdout/stderr pipes while retaining Job/AppContainer ownership and cancellation. Convert each stdio MCP definition to a canonical `CommandManifest` with executable hash, argv, cwd, sanitized environment, declared filesystem roots, network policy, limits, and server identity. `mcp_bridge.py` must not call `subprocess.Popen` directly. If the manifest cannot run in AppContainer, keep the server disabled unless the user supplied a separate exact reduced-isolation approval for that server manifest; return `MCP_ISOLATION_UNAVAILABLE`, never a fake empty tool list or automatic fallback. HTTP/SSE MCP remains behind the existing domain/network policy and does not grant a local child process.

Route fixed internal helpers (desktop worker, approved Git worktree operations, Ollama service startup, and licensing probes) through a narrow Job-owned trusted-helper contract with exact executable/module identity and fixed argument schemas; this contract must not accept arbitrary LLM/user argv. Route generated-code execution through the normal manifest boundary or keep it production-disabled. Keep `modules/execution_engine.py` production-disabled until it routes through this broker. Add a structural allowlist test for every remaining process-creation call, including `subprocess.run` and async launchers; each allowlisted call must have an executable enforcement test, not only a comment.
</action>

<verify>`.\.venv\Scripts\python.exe -m pytest -q tests/test_mcp_broker_enforcement.py tests/test_process_launch_inventory.py tests/test_command_broker_enforcement.py tests/test_network_privacy_and_mcp_crud.py`</verify>

<done>All stdio MCP processes are broker-owned and terminated as a process tree; unapproved reduced mode and direct Popen are rejected through extension API and Copilot paths.</done>

## Wave 3 — Independent adversarial gate

Create only `tests/test_phase26_remediation_adversarial.py` plus a verification result document. The verifier must not mirror implementation helpers. It must simulate crashes/races and assert observable filesystem, process, and API outcomes.

<verify>
1. `.\.venv\Scripts\python.exe -m pytest -q tests/test_durable_file_mutation_undo.py tests/test_file_effect_entrypoint_enforcement.py tests/test_resume_outcome_recovery.py tests/test_desktop_loop_control.py tests/test_windows_job_isolation.py tests/test_appcontainer_feature_detection.py tests/test_mcp_broker_enforcement.py tests/test_process_launch_inventory.py tests/test_phase26_adversarial.py tests/test_phase26_remediation_adversarial.py`
2. `node --test tests/test_electron_ipc_security.mjs tests/test_workspace_folder_flow.mjs tests/test_run_stream_client.mjs tests/ui_components.test.js`
3. `npm run build`
4. `rg -n "subprocess\.(Popen|run|call|check_output|check_call)|asyncio\.create_subprocess|os\.system|CreateProcess" backend modules` and verify every production process path is broker-owned, an exact hash-pinned fixed internal helper launched by the Job-owned native primitive, or permanently disabled. Maintain a reviewed code allowlist; comments/name matching are not proof.
5. `rg -n "workspace_checkpoints|WorkspaceCheckpointStore" backend` must show no production caller.
6. Run focused suites twice, once with a fresh `.datapilot` state root and once after forced restart/crash recovery.
</verify>

## Final done criteria

- [ ] Create/edit/patch/move/delete Undo survives restart and refuses conflicts/tampering.
- [ ] Crash during Resume never replays an outcome-uncertain consequential action.
- [ ] Desktop automation has one writer and enforced 8-action/60-second/no-progress budgets across API and Copilot.
- [ ] Job Object enforcement is live; AppContainer absence produces denial or explicit reduced-isolation consent, never silent ordinary execution.
- [ ] Stdio MCP has no direct process-launch bypass.
- [ ] Independent verifier returns READY; otherwise the product keeps the honest reduced-capability labels and no “safe full laptop access” claim.

