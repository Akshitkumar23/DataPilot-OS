---
phase: 16
plan: 1
wave: 1
depends_on: []
files_modified:
  - backend/core/workflow_state.py
  - backend/api/chat.py
  - modules/planning_agent.py
autonomous: true
must_haves:
  truths:
    - Plan and Act use the same capability and LLM planning stack.
    - Plan mode cannot execute mutating analytical work.
    - Act mode executes a validated plan and returns truthful workflow state.
  artifacts:
    - A validated plan/act request contract on the canonical chat endpoint.
    - Persisted mode, plan, approvals, artifacts, and workflow status.
---

# Plan 16.1: Plan/Act backend and LLM contract

<objective>
Add a generic, non-hardcoded Plan/Act contract to the existing chat and workflow stack. Reuse the current planner, capability registry, response contract, and workflow persistence.
</objective>

<tasks>
<task type="auto">
  <name>Model Plan/Act workflow state</name>
  <files>backend/core/workflow_state.py</files>
  <action>Add the smallest validated mode/status/plan metadata needed for plan-only and execution flows. Preserve existing callers and serialization.</action>
  <verify>pytest -q tests/test_plan_act_contract.py</verify>
  <done>Invalid modes fail closed and serialized workflows retain mode, status, plan version, approvals, and artifacts.</done>
</task>
<task type="auto">
  <name>Wire mode through canonical chat and LLM planner</name>
  <files>backend/api/chat.py, modules/planning_agent.py</files>
  <action>Plan mode may inspect schema and use the configured LLM/planner but must not invoke mutating execution. Act mode validates and executes via the existing deterministic stack. Never calculate statistics in the LLM and never fabricate success when the model is unavailable.</action>
  <verify>pytest -q tests/test_plan_act_contract.py tests/test_api_chat_pipeline_e2e.py</verify>
  <done>Both modes return the canonical response shape; plan-only requests are execution-free and act requests retain existing behavior.</done>
</task>
</tasks>

<verification>
- Plan requests do not mutate datasets or invoke execution.
- Act requests remain backward compatible.
- Ambiguity returns needs_review/clarification instead of guessed fields.
</verification>
