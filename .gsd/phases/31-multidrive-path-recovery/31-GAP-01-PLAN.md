---
phase: 31
plan: gap-01
wave: 1
gap_closure: true
---

# Plan 31.gap-01: Reconcile Concurrent Phase 31 Access Semantics & Document Bundle Contract

## Objective
Resolve the 11 post-edit regression failures caused by concurrent `31-scalable-output-and-access-semantics` changes to `AgentPolicy.REVIEW` read gating (`permissions.py`, `execution_context.py`) and `.xlsx` `sheets` metadata (`file_content.py`, `copilot_tools.py`) so both Phase 31 tracks pass the full regression suite together.

## Context
- .gsd/phases/31-multidrive-path-recovery/VERIFICATION.md
- backend/agent/permissions.py
- backend/agent/execution_context.py
- backend/agent/file_content.py
- backend/agent/copilot_tools.py

## Tasks

<task type="auto">
  <name>Reconcile AgentPolicy.REVIEW default vs test access setup</name>
  <files>
    backend/agent/execution_context.py
    backend/agent/permissions.py
    tests/test_copilot_agent.py
    tests/test_logging_and_execution_trace.py
    tests/test_copilot_reasoning_calc_system_tools.py
    tests/test_ux_phase4_run_control.py
    tests/test_unified_agent_architecture.py
  </files>
  <action>
    Wait for the concurrent `31-scalable-output-and-access-semantics` stream to finish, then align the 10 tests expecting read-only execution (`query_sql`, `profile_dataset`, `read_document`, `read_file`) with the finalized Phase 31 `REVIEW` vs `AUTO_EDIT` contract (without weakening `test_access_mode_read_semantics.py` or `test_multidrive_path_recovery.py`).
  </action>
  <verify>
    .venv\Scripts\python.exe -m pytest tests/test_copilot_agent.py tests/test_logging_and_execution_trace.py tests/test_copilot_reasoning_calc_system_tools.py tests/test_ux_phase4_run_control.py tests/test_unified_agent_architecture.py tests/test_access_mode_read_semantics.py -q
  </verify>
  <done>All 6 suites exit code 0 with zero `AWAITING_APPROVAL` regressions.</done>
</task>

<task type="auto">
  <name>Reconcile .xlsx DisplayBundle `sheets` contract between `file_content.py` and `display_bundle.py`</name>
  <files>
    backend/agent/file_content.py
    backend/agent/copilot_tools.py
    backend/core/display_bundle.py
  </files>
  <action>
    Ensure `.xlsx` document inspection exposes `sheet_names` / `sheets` consistently as expected by both `tests/test_universal_output_engine.py` and `tests/test_file_content_grounding.py`.
  </action>
  <verify>
    .venv\Scripts\python.exe -m pytest tests/test_universal_output_engine.py tests/test_file_content_grounding.py -q
  </verify>
  <done>Both `test_universal_output_engine.py` and `test_file_content_grounding.py` exit code 0.</done>
</task>

## Must-Haves
- [ ] All 8 regression suites + `test_unified_agent_architecture.py` + `test_multidrive_path_recovery.py` pass with exit code 0.
- [ ] Live Ollama E2E smoke test on `"mere d\\projects ma kitne folder hai"` continues to pass 8/8 folders.

## Success Criteria
- [ ] Zero failed tests across all Phase 31 verification suites.
