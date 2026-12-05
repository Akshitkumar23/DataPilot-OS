# Phase 26 Research: Safe Desktop Autonomy

## Decision

DataPilot will not equate “workspace containment” or `shell=False` with an OS sandbox. Phase 26 introduces four explicit boundaries:

1. A fail-closed command/effect boundary for filesystem and process work.
2. A target-bound desktop automation boundary using Windows UI Automation (UIA) before physical input.
3. A durable run boundary so pause, resume, undo, and restart recovery are truthful.
4. A source-backed dataset boundary so large files are queried without unconditional pandas materialization.

The current working tree contains extensive user changes. Every executor must capture `git diff -- <owned files>` before editing, must never reset/checkout existing changes, and must stage only its own hunks plus its newly created files.

## Current-state findings

### Security and rollback

- Missing, corrupt, or invalid permission settings currently fall open to autonomous/full-access behavior.
- Full access can bypass path containment; it is not a Windows security boundary.
- Foreground and background commands eventually use ordinary `Popen`; approved executables retain the signed-in Windows user's authority.
- Delete can call `os.remove`/`shutil.rmtree` and is immediately destructive.
- Checkpoints are RAM-only, size-limited, incomplete for directories, and cannot truthfully compensate for arbitrary command, GUI, network, or database side effects.

### Desktop control

- Electron can capture the primary screen, but capture is not bound to an application/window and privileged IPC sender validation is absent.
- React declares screen context state but does not wire a producer; screenshots are not sent through a model-capability-aware vision path.
- Copilot has no desktop/window/UIA tools.
- UIA can inspect and operate most accessible desktop controls, but cannot cross user/integrity boundaries. UAC secure desktop, locked sessions, and higher-integrity targets must be refused.

### Run-control UI

- Pause terminates the active generator; `clear_pause` only changes status and cannot reconstruct execution.
- The active run ID is cleared at terminal states, so post-run undo is not reliably reachable.
- A native directory picker already exists. `App.jsx` routes the result toward dataset connection, while Copilot workspace authorization still relies on typed input.
- “Open Folder” conflates workspace authorization with dataset reconciliation.

### Large data

- `connect_local_dataset` loads and profiles a full pandas DataFrame and caches it.
- Chat, run events, coordinator, tools, and subagents contain deep-copy paths that multiply RAM use.
- DuckDB/source-planning infrastructure exists, but normal connection and Copilot paths bypass it.
- DuckDB can spill larger-than-memory workloads to disk, but complex aggregate state can still exhaust memory; explicit memory, disk, thread, and spill budgets remain required.

## Architecture decisions

### A. Command and effect boundary

- Introduce a typed `CommandManifest`: executable identity/hash, argv, cwd, read/write/output roots, environment allowlist, stdin policy, network policy/domains, resource limits, and declared effect class.
- Route every foreground command, background command, and direct command API through one broker.
- Preferred Windows mode: AppContainer-capable process creation plus an unbreakable Job Object for descendant, time, CPU, memory, and process-count limits.
- Explicit reduced-isolation fallback: restricted token + low integrity + Job Object. It must be displayed and separately approved; ordinary `Popen` is never a silent fallback.
- Full/expanded filesystem scope never bypasses path canonicalization, sandbox choice, destructive confirmation, effect journaling, or network policy.
- Settings errors default to review mode, full access off, network off.

### B. Durable effects and deletion

- Create a SQLite effect journal with PREPARED → APPLIED → VERIFIED → COMMITTED and rollback transitions.
- Classify effects as `reversible`, `compensatable`, or `non_reversible`; never advertise Undo for the latter.
- Replace direct deletion with quarantine under `.datapilot/trash/<effect_id>/`, including inventory, metadata, hashes, and atomic same-volume moves. Cross-volume deletion uses verified copy-before-delete. Restore refuses overwrite; permanent purge is a separate destructive approval.

### C. Desktop observe–act loop

- Use a separate unelevated worker with a fixed JSON protocol. UIA is primary; target-window capture and physical input are fallbacks.
- Bind every observation/action to HWND, PID, process start time, executable identity, bounds, monitor, DPI, and integrity state.
- Selector order: AutomationId, control type, accessible name, class/framework, ancestor path; runtime IDs are ephemeral hints only.
- One action per observation; revalidate target and foreground immediately before acting; observe and verify a declared postcondition afterward.
- Unknown effects fail closed. Raw coordinate actions, credentials, submit/send/publish/purchase, destructive actions, unexpected dialogs, and target identity changes require confirmation or refusal.
- Default budget: eight actions, 60 seconds, two no-progress observations, one stale-element rediscovery, one focus retry, and no replay after uncertain consequential outcomes.
- Use per-monitor-DPI-aware physical coordinates in the worker. Electron DIP conversion is explicit at the boundary.

### D. Durable run control

- Persist resumable checkpoints containing the next turn, message/tool state, executed tool IDs, dataset/version identity, workspace/policy fingerprint, model/mode, approval state, and checkpoint schema/hash.
- State machine: running → pause_requested → paused → resuming → running, with one executor owner.
- Retain every message's run ID and a `lastTerminalRunId`; Undo is journal-backed and shown only for reversible effects.
- Folder picker offers separate actions: authorize as workspace or reconcile supported data files.
- Screen attachment means target-window capture, short-lived local artifact reference, and explicit privacy/model-vision checks. UIA text remains primary context.

### E. Source-backed large-data runtime

- Add `DatasetHandle`: source, format, fingerprint, schema, row count/estimate, estimated bytes, storage mode, selected sheet/table, version, and streaming capabilities.
- Small sources may materialize under a configurable budget. Large CSV/Parquet remain source-backed and use DuckDB for preview/profile/filter/aggregate.
- Excel/JSON/SQLite sources over the safe materialization budget fail explicitly until a source-native strategy exists.
- `acquire_dataframe(max_bytes=...)` is the only intentional materialization gate; mutations produce derived dataset versions.
- Per-run DuckDB memory is `min(config ceiling, available RAM - reserve)` with a spill directory/quota, disk preflight, limited threads, cleanup, and telemetry.

## Primary-source basis

- [Windows UI Automation overview](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-uiautomationoverview)
- [UIA control patterns](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-controlpatternsoverview)
- [UIA client caching](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-cachingforclients)
- [UIA screen scaling](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-screenscaling)
- [WinApp CLI UI automation](https://learn.microsoft.com/en-us/windows/apps/dev-tools/winapp-cli/ui-automation)
- [Windows AppContainer isolation](https://learn.microsoft.com/en-us/windows/win32/secauthz/appcontainer-isolation)
- [Implementing AppContainer](https://learn.microsoft.com/en-us/windows/win32/secauthz/implementing-an-appcontainer)
- [Windows Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects)
- [SendInput integrity restrictions](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput)
- [Windows Graphics Capture](https://learn.microsoft.com/en-us/windows/uwp/audio-video-camera/screen-capture)
- [Electron security checklist](https://www.electronjs.org/docs/latest/tutorial/security/)
- [Electron desktopCapturer](https://www.electronjs.org/docs/latest/api/desktop-capturer)
- [Electron screen/DIP conversion](https://www.electronjs.org/docs/latest/api/screen)
- [DuckDB larger-than-memory guidance](https://duckdb.org/docs/stable/guides/performance/how_to_tune_workloads.html)

## Non-goals

- No promise of administrator, UAC secure-desktop, locked-session, or every-application control.
- No hardcoded coordinates, titles, workbook names, browser pages, or Power BI visuals.
- No generic “Undo” claim for arbitrary commands, external apps, network requests, or database mutations.
- No automatic upload of screenshots or source data to a model.
- No speculative app-specific adapters until the generic capability-negotiated path is proven.

