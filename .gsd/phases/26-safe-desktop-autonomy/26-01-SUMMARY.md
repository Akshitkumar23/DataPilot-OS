---
phase: 26
plan: 1
status: partial_commit_working_tree_complete
completed_at: 2026-12-03T14:00:00+05:30
---

# Summary: Fail-Closed Execution and Durable Effects

## Baseline preservation

- `backend/agent/tools.py`: `18b7100121e8c6dd22c38d3dc78b5976befe2c5c`
- `backend/agent/background_tasks.py`: `cee51a9fd35967f8079cf066e8a106fce41796e1` (pre-existing untracked file)
- `backend/agent/checkpoints.py`: `de233460fc22eb574afb70850b2a046f600b8478` (pre-existing untracked file)
- `backend/agent/permissions.py`: `352fbdbb0a7e3da85a9fddbb2eaab8ead04f3711`
- `backend/agent/security.py`: `4d219a155da2498f4090dad3bc9d5dd3ab261d6b`

No reset, checkout, amend, or revert was used. Existing dirty hunks were not deliberately staged.

## Results

- Typed command manifest and single broker added; unsupported AppContainer fails closed and reduced isolation requires explicit approval.
- Foreground and background working-tree paths use the broker and report actual isolation.
- Durable SQLite effect journal, state transitions, restart attention state, quarantine, restore, tamper checks, and separate purge approval added.
- Permanent `delete_file` behavior replaced with recoverable quarantine.
- Missing/corrupt permission settings now fail closed in the working tree; expanded scope no longer disables containment.

## Commits and attribution

- `d4e4df3` — command contracts, broker, sandbox adapter, foreground integration, adversarial tests.
- `de21e56` — effect journal, quarantine, migration, and their tests were unintentionally included by the parallel desktop worker through the shared index. These files belong to this plan even though the commit title is desktop-related.
- `90d6bb7` — delete integration through durable quarantine.
- `5bec532` — cross-volume root comparison fails closed.

Task 3 source changes remain unstaged because the target methods themselves are part of large pre-existing uncommitted changes. Staging them would necessarily include unrelated user work. `tests/test_safe_permission_defaults.py` also remains unstaged with that working-tree implementation.

## Verification evidence

- New Phase 26 security suite, fresh state directory: `20 passed in 1.96s`.
- Same suite, second run: `20 passed in 1.76s`.
- Journal/quarantine rerun after cross-volume correction: `9 passed in 1.91s`.
- Broader planned suite: `72 passed, 1 failed`; the sole failure is the legacy test that intentionally expects the removed full-access containment bypass.
- System Python could not collect the broader suite because `duckdb` is absent; `.venv\\Scripts\\python.exe` has DuckDB 1.5.4 and was used for evidence.

## Direct process-launch audit

- `backend/agent/windows_sandbox.py`: the approved command broker implementation.
- `backend/agent/mcp_bridge.py`: separately configured MCP extension lifecycle, not a Copilot workspace command.
- `backend/agent/subagent_runner.py`: internal Git worktree management; should be migrated to the broker in a later hardening task if arbitrary repository origins become in-scope.
- `backend/agent/tools.py`: process-tree cancellation helper only.

## Known limit

The current build truthfully reports `reduced_isolation`; it does not claim AppContainer or Job Object enforcement. AppContainer execution must remain unavailable until a real platform adapter is installed and verified.
