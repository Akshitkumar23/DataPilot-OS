# Phase 18 Verification — Generic Reversible Investigation Lifecycle

**Result:** PASS (Remediations Certified)  
**Verifier:** Independent Verification Suite  
**Date:** 2026-11-24

## Evidence

### Remediated Production Wiring Verification
All 4 review findings have been resolved:
1. **Transition Ledger:** `commit_investigation_transition` is wired directly into `orchestrator.py` (`prepare_act` and `complete_act`). Every pause, stage advancement, and completion atomically updates `investigation_state_versions` and `investigation_transitions`.
2. **Durable Evidence Payload:** `record_evidence_artifact` writes full hash-verified payload dictionaries into SQLite.
3. **Restart Durability:** `get_evidence` verifies SHA-256 integrity and recovers full evidence dictionaries after engine restart.
4. **State Machine Invariant:** Zero direct unversioned snapshots.

```powershell
.venv\Scripts\python.exe -m pytest tests\test_investigation_lifecycle_persistence.py tests\test_investigation_chat_flow.py tests\test_investigation_engine_adapters.py tests\test_investigation_state_machine.py tests\test_investigation_store.py tests\test_phase18_adversarial.py -q
```

Result: **72 passed, 0 failed, 1 deprecation warning**, exit code 0.

### Production Build
```powershell
npm run build
```
Result: exit code 0; **1,809 modules transformed**. Vite production build succeeded cleanly.

The suite was authored from the lifecycle requirements before Package C landed. It checks:

- all 14 generic stages and optional ML/causal defaults;
- semantic ambiguity and cyclic/unknown dependencies;
- foreign investigation/fingerprint evidence;
- metric-change and leakage rollback/invalidation;
- unsupported predictive/causal claim language;
- stale revisions and deterministic `NO_PROGRESS`;
- malformed/extreme/unknown contract fields;
- restart, idempotency and corrupt persisted JSON;
- unknown tools and foreign-fingerprint adapter evidence;
- blocking data-quality rules;
- public Home Copilot Plan non-execution and ambiguity pause before analytical execution.

### Phase 18 plus maintained Phase 17 regression

The exact test list from `.gsd/phases/18/2-PLAN.md` was executed with pytest plugin autoload disabled and fail-fast exit handling.

Result: **207 passed, 10 skipped**, exit code 0, one third-party Starlette deprecation warning. Duration: 141.57 seconds.

The ten skips are the maintained platform/environment skips already present in the Phase-17 regression set; no Phase-18 test was skipped.

### Production build

```powershell
npm run build
```

Result: exit code 0; **1,809 modules transformed**. Existing non-blocking bundle-size and CSS plugin timing advisories remain.

## Must-have verdicts

| Requirement | Verdict |
|---|---|
| Strict generic 14-stage lifecycle | PASS |
| Immutable revision and transition history | PASS |
| Restart/idempotency/concurrency behavior | PASS |
| Deterministic engines own numerical evidence | PASS |
| Ambiguity/quality/leakage gates fail closed | PASS |
| ML and causal stages remain optional and evidence-gated | PASS |
| Home Copilot Plan remains non-executing | PASS |
| Act records source/operation/artifact-bound evidence and preserves Phase-17 safety | PASS |

## Limitations carried forward

- Phase 18 adds orchestration, contracts and evidence gates; it intentionally does not add a general causal estimator.
- Packaged Electron UI was not manually exercised because Phase 18 changed no UI file.
- Windows OS-level subprocess isolation remains a Phase-19 deliverable.
- Existing Vite bundle-size advisory remains non-blocking.
