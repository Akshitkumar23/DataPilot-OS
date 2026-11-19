# Phase 18 Verification — Generic Reversible Investigation Lifecycle

**Result:** PASS  
**Verifier:** independent Package D context  
**Date:** 2026-11-19

## Evidence

### Independent adversarial suite

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.\.venv\Scripts\python.exe -m pytest tests\test_phase18_adversarial.py -q
```

Result: **18 passed**, exit code 0.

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
