# Phase 17 Plan 1 — Unified Durable Task Spine

**Goal:** Connect the existing Home Copilot Plan/Act contract and workspace agent through durable, secure, source-native task state.

**Execution waves:** Wave 1 dispatches Packages A and B concurrently because their files and contracts are independent. Wave 2 dispatches Package C only after A and B pass and their public interfaces are available. Wave 3 dispatches Package D as an independent black-box verifier after integration. Do not dispatch dependent packages concurrently.

| Package | Wave | Depends on | Production boundary |
|---|---:|---|---|
| A | 1 | none | persistence implementation/migration only |
| B | 1 | none | permission/security policy and bootstrap authentication only |
| C | 2 | A, B | chat/agent/dataset APIs, Electron bridge, and existing Home Copilot only |
| D | 3 | A, B, C | adversarial tests/report only; production fixes return to owning package |

**Required public contracts before Wave 2:**

- Package A exports `InvestigationStore.create_investigation`, `append_plan_version`, `get_plan_version`, `create_task_run`, `append_event`, `list_events_after`, `record_grant`, `record_approval`, `consume_approval`, `record_artifact`, `record_checkpoint`, and `resume_task`; identifiers are opaque strings and mutators accept an idempotency key plus expected version where applicable.
- Package B exports typed `CapabilityGrant` and `BoundApproval` records plus `authorize_tool_call(task_id, plan_version, tool_id, normalized_args, grant_ids)`. Approval consumption is one-use and fails closed.
- Package C consumes these interfaces; it may not reach into their SQLite tables or internal policy state.

## Package A — Transactional investigation store

**Owner:** backend/data layer executor  
**Target files:** new `backend/persistence/investigation_store.py`, new `backend/persistence/migrations/001_investigation_store.sql`, new `tests/test_investigation_store.py`. Do not edit chat, agent permission, Electron, or UI files.

**Action:**

- Define SQLite schema for investigations, versions, plan steps/dependencies, task runs/events, source grants/fingerprints, approvals/tool calls, receipts/artifacts/checkpoints/rollback records.
- Implement transactions, foreign keys, optimistic version checks, idempotency keys, event cursoring, atomic migrations, corruption/failure surfacing, restart/resume reads.
- Add a migration adapter for existing Phase-16 plan records without silently discarding malformed records.

**Verify:**

```powershell
python -m pytest tests/test_investigation_store.py -q
```

**Done when:** restart preserves task/approval/event state; concurrent stale updates fail closed; duplicate idempotency keys do not duplicate effects; corrupt/migration failures are explicit; focused tests pass.

## Package B — Grants, approvals and command-policy hardening

**Owner:** security/agent executor  
**Target files:** `backend/agent/permissions.py`, `backend/agent/security.py`, `backend/main.py`, new `tests/test_agent_capability_policy.py`. Do not add policy helpers or edit persistence, Home Copilot, Electron, or dataset API files without a re-plan.

**Action:**

- Model scoped read/write/process/network capability grants.
- Bind one-use expiring approvals to task, plan version, tool, normalized arguments hash, and grant IDs.
- Remove automatic safety assumptions for Python, pytest, npm scripts, and equivalent subprocesses while no OS sandbox exists.
- Require loopback-only bootstrap when no API token exists; fail closed for non-loopback exposure.
- Preserve symlink/junction/traversal and TOCTOU defenses.

**Verify:**

```powershell
python -m pytest tests/test_agent_capability_policy.py tests/test_workspace_path_security_adversarial.py -q
```

**Done when:** hostile commands cannot auto-run; approval replay/argument substitution/scope expansion fails; non-loopback tokenless startup fails; existing contained file operations remain functional.

## Package C — Source-native Home Copilot integration

**Owner:** API/client executor  
**Target files:** `backend/api/chat.py`, `backend/api/agent.py`, `backend/api/datasets.py`, `electron/main.cjs`, `electron/preload.cjs`, `src/App.jsx`, `tests/test_source_native_chat_and_dialog.py`, `tests/test_plan_act_contract.py`. No new production helper files are allowed without a re-plan. Do not edit agent policy/security or persistence implementation files; consume their public interfaces.

**Dirty-worktree preflight (mandatory before editing):** `src/App.jsx` already contains user-owned uncommitted changes. Capture `git diff -- src/App.jsx`, identify and preserve every pre-existing hunk, and integrate Phase-17 work around those hunks without whole-file replacement. After implementation, compare the new diff against the captured baseline and prove the existing behavior remains. If ownership or safe integration is ambiguous, stop Package C and request user direction. Apply the same rule if any other target becomes dirty before execution.

**Action:**

- Introduce a canonical task envelope for data, workspace, and hybrid requests.
- Route Plan to read-only discovery/planning and persist the returned investigation/version.
- Route Act to the exact approved plan version and stream task events/evidence.
- Convert native picker or validated typed paths into scoped source grants and read sources in place.
- Remove automatic desktop upload fallback only after explicit fallback behavior is retained for remote/browser clients.
- Present plan, requested approvals, running status, evidence/artifacts, cancellation, and terminal outcome in the existing Home Copilot; create no new studio.

**Verify:**

```powershell
python -m pytest tests/test_source_native_chat_and_dialog.py tests/test_plan_act_contract.py -q
npm run build
```

**Done when:** a user selects/types a source path, receives a persisted non-mutating plan, approves it, resumes/observes execution, and gets evidence without a hidden file copy; UI remains the single Home Copilot surface.

## Package D — Independent adversarial verifier

**Owner:** verifier  
**Target files:** new `tests/test_phase17_adversarial.py` and new `.gsd/phases/17/VERIFICATION.md` only. Tests are derived from this plan, not from implementation details. Any production fix is returned to A, B, or C and committed within that package boundary.

**Scenarios:**

- Plan mutation attempts; Act without approval; changed plan/source/arguments/grants.
- Expired/replayed approval, duplicate submissions, stale optimistic version.
- restart at every task status; cancel/approval race; out-of-order/duplicate events.
- traversal, symlink/junction, UNC and unauthorized sibling paths.
- Python/npm scripts attempting out-of-scope reads/network access.
- tokenless non-loopback API; corrupt SQLite/migration/disk/permission failure.
- source selected in place and absence of hidden upload/copy.
- model/provider failure returns explicit resumable failure, never fake success.

**Verify:**

```powershell
python -m pytest tests/test_phase17_adversarial.py -q
python -m pytest tests/test_source_native_chat_and_dialog.py tests/test_plan_act_contract.py tests/test_workspace_path_security_adversarial.py tests/test_workspace_agent_acceptance.py tests/test_unified_agent_architecture.py tests/test_live_workspace_agent.py -q
npm run build
```

**Done when:** hostile suite and relevant regressions pass; verifier records commands, exit codes, counts, and remaining limitations; production code is fixed for valid failures rather than weakening tests.

## Integration and closure

After A–C merge, run D, then update `PRD.md`, `.gsd/STATE.md`, `.gsd/ROADMAP.md`, and append `progress.txt`. Create atomic commits per package. Do not begin Phase 18 or deletion until all Phase 17 exit criteria pass.
