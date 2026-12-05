---
phase: 26
plan: 5
wave: 4
depends_on: [26-01, 26-02, 26-03, 26-04]
files_modified:
  - tests/test_phase26_adversarial.py
  - .gsd/phases/26-safe-desktop-autonomy/VERIFICATION-RESULTS.md
autonomous: true
must_haves:
  truths:
    - Independent black-box tests attempt to break every trust boundary.
    - Release claims are backed by fresh test/build/runtime evidence.
    - No hardcoded app, dataset, title, coordinate, path, or fake-success logic is introduced.
  artifacts:
    - Cross-subsystem adversarial suite exists.
    - Verification results record commands, exit codes, and any remaining limitations.
---

# Plan 26.5: Independent Adversarial Verification

<objective>
Prove the integrated phase against hostile real-user behavior and downgrade any claim that cannot be demonstrated.

Purpose: Security, rollback, desktop control, resume, and memory safety fail at subsystem seams; this plan tests those seams independently of implementation shortcuts.
Output: Black-box adversarial tests, empirical evidence report, lean review/audit findings.
</objective>

<context>
Load:
- `.gsd/phases/26-safe-desktop-autonomy/RESEARCH.md`
- All four Phase 26 plan summaries/commits
- Public API/tool contracts only before writing black-box tests
</context>

<execution>
Use an independent verifier context. The adversarial test commit is separate from the evidence and report commit so production fixes remain in the owning implementation task and verification history stays auditable.
</execution>

<tasks>

<task type="auto">
  <name>Author independent hostile cross-boundary tests</name>
  <files>tests/test_phase26_adversarial.py</files>
  <action>
    From requirements—not implementation—test corrupt permissions, direct broker bypass, symlink/junction/path traversal, command child escape, concurrent delete/restore, journal crash points, forged approval hashes, restart resume races, duplicate consequential actions, HWND reuse, title collisions, focus theft, secure desktop/elevated/credential targets, mixed DPI, forged IPC sender, screenshot leakage, non-vision models, large malformed CSV, low RAM/disk, spill exhaustion, source replacement, cancellation, and concurrent queries. Keep tests deterministic and skip only when a genuine platform capability is unavailable with an explicit reason. AVOID mocks that merely restate internal branches or weakening tests to fit production behavior.
  </action>
  <verify>`python -m pytest -q tests/test_phase26_adversarial.py`</verify>
  <done>Each trust boundary has at least one rejection test and one valid-path test; failures are fixed in production by the owning plan, never hidden.</done>
</task>

<task type="auto">
  <name>Run full empirical gates and live smoke tests</name>
  <files>.gsd/phases/26-safe-desktop-autonomy/VERIFICATION-RESULTS.md</files>
  <action>
    Run targeted Phase 26 suites, relevant existing security/Copilot/streaming/UI suites, `npm run build`, and a packaged/local Electron smoke. On Windows, use harmless Notepad or another disposable unelevated window for live inspect/set/wait/capture; test Excel/Chrome/Power BI discovery when installed without mutating user documents. Measure connect/query peak memory for a generated over-budget source. Record exact commands, exit codes, versions, observed isolation mode, screenshots/evidence hashes (not private content), memory peak, and limitations. AVOID claiming AppContainer, vision, or app compatibility when the environment only exercised the reduced/fallback path.
  </action>
  <verify>`python -m pytest -q tests/test_safe_permission_defaults.py tests/test_command_broker_enforcement.py tests/test_effect_journal.py tests/test_quarantine_delete.py tests/test_desktop_policy_adversarial.py tests/test_desktop_target_identity.py tests/test_copilot_resume_durable.py tests/test_copilot_effect_undo.py tests/test_large_data_copilot_integration.py tests/test_phase26_adversarial.py`; `node --test tests/test_electron_ipc_security.mjs tests/test_workspace_folder_flow.mjs tests/test_run_stream_client.mjs tests/ui_components.test.js`; `npm run build`</verify>
  <done>All required commands and live smoke checks have captured evidence; unsupported capabilities are explicitly labeled rather than silently downgraded.</done>
</task>

<task type="auto">
  <name>Perform lean connected-code review and repository audit</name>
  <files>.gsd/phases/26-safe-desktop-autonomy/VERIFICATION-RESULTS.md</files>
  <action>
    Run `/ponytail-review` on each Phase 26 commit and `/ponytail-audit` on the repository offline. Remove redundant new abstractions/dependencies only when tests prove behavior remains complete. Search for hardcoded coordinates/titles/dataset columns, fake success, silent exceptions, unsafe process creation, direct recursive delete, unbounded DataFrame loads, and misleading UI strings. Rank remaining unrelated pre-existing findings separately; do not edit unrelated user work.
  </action>
  <verify>`git diff --check`; `git status --short`; inspect `git show --stat --oneline` for each Phase 26 commit and confirm no pre-existing dirty hunks were included</verify>
  <done>No blocker/high finding remains in Phase 26-owned code, all medium findings are fixed or explicitly accepted with rationale, and commits contain only owned changes.</done>
</task>

</tasks>

<verification>
- [ ] Fresh-process and restart cases pass, not only in-process unit tests.
- [ ] Real file, process, UIA, IPC, and DuckDB boundaries are exercised where environment permits.
- [ ] `VERIFICATION-RESULTS.md` distinguishes verified, reduced-isolation, unavailable, and deferred behavior.
- [ ] Commit the adversarial suite and the final evidence/report as separate atomic commits; never include unrelated dirty hunks.
</verification>

<success_criteria>
- [ ] Every advertised capability has reproducible evidence.
- [ ] Unknown, elevated, irreversible, over-budget, and ambiguous states fail closed.
- [ ] No Phase 26 commit captures unrelated dirty-tree changes.
</success_criteria>

