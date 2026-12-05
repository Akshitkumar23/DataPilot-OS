# Phase 26.4 Summary — Source-Backed Large Data

## Outcome

Implemented source-backed dataset handles, explicit materialization admission, budgeted DuckDB execution, real spill telemetry, and Copilot adoption without treating a bounded preview as the full dataset.

## Delivered

- Immutable, drift-aware `DatasetHandle` metadata with schema, fingerprint, estimate, storage mode, capabilities, and mutation version.
- `MaterializationPolicy` and `acquire_dataframe(reason, max_bytes, mutable)` fail before pandas/full-file allocation when the estimate exceeds the safe budget.
- Large CSV/Parquet connection registers a handle and bounded DuckDB preview; oversized Excel/JSON/SQLite returns an actionable conversion/materialization error.
- DuckDB memory is `min(configured ceiling, available RAM - reserve)` with per-engine spill directories, spill quota/disk preflight, limited threads, timeout/cancel, cleanup, OOM guidance, and measured telemetry.
- Copilot profile, aggregate, and filter tools run directly against the source handle. Other pandas-only tools return `MATERIALIZATION_APPROVAL_REQUIRED` instead of operating on a misleading sample.
- Chat propagates a bounded source preview/reference without deep-copying the full source; coordinator paths request explicit mutable materialization.
- Source-backed mutations write an atomic derived CSV version, verify its fingerprint, increment the handle version, and update provenance-facing metadata.
- Read-only subagents use a shallow wrapper. Mutating workers still receive an isolated deep copy.

## Verification evidence

- Dataset handle/materialization plan suite: 19 passed.
- Additional small-data compatibility suite: 44 passed, 1 warning.
- DuckDB resource budget and streaming integration: 26 passed.
- Combined Phase 26.4 plan suite: 59 passed, 2 warnings.
- Final Copilot integration + ReAct regression after source-tool gating: 9 passed, 2 warnings.
- Python compilation and `git diff --check` passed.

The warnings are existing Starlette/httpx deprecation and Pydantic artifact-shape warnings; no Phase 26.4 assertion failed.

## Remaining intentional deep copies

- `backend/agent/subagent_runner.py`: mutating worker isolation only.
- `backend/core/run_events.py`: version/undo snapshots and restored-frame isolation.
- `backend/api/chat.py`: request-local mutation pipeline checkpoints between operators.

These copies occur only after materialization admission; cross-layer read-only copies were removed.

## Worktree and commits

No commit was created. Core target files were already substantially dirty or untracked before this wave. Staging them would capture unrelated user work, so all verified changes remain in the working tree. No reset, revert, or amend was used.

## Honest limits

- Excel/JSON/SQLite remain materialized formats; oversized sources are rejected with conversion guidance.
- Source-native Copilot coverage is preview/profile/filter/aggregate. Pandas-only ML, arbitrary Python, cleaning, and modeling require admitted materialization.
- DuckDB can still fail for non-spillable complex states; failures are surfaced with scope-reduction guidance rather than retried blindly.
