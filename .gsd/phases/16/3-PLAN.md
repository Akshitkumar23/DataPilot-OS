---
phase: 16
plan: 3
wave: 1
depends_on: []
files_modified:
  - tests/test_plan_act_contract.py
  - tests/test_plan_act_browser_acceptance.py
autonomous: true
must_haves:
  truths:
    - Hostile API inputs cannot bypass the mode boundary.
    - Browser behavior proves the visible selector and outgoing mode.
---

# Plan 16.3: Independent adversarial verification

<objective>
Specify Plan/Act behavior independently from implementation and test real contracts rather than source-text shapes.
</objective>

<tasks>
<task type="auto">
  <name>Write backend black-box contract tests</name>
  <files>tests/test_plan_act_contract.py</files>
  <action>Cover omitted/invalid/case-confused modes, plan non-execution, act compatibility, ambiguity, LLM outage, and persistence. Do not weaken tests to match implementation shortcuts.</action>
  <verify>pytest -q tests/test_plan_act_contract.py</verify>
  <done>Tests fail before implementation and pass only when the real API boundary holds.</done>
</task>
<task type="auto">
  <name>Write real-browser acceptance test</name>
  <files>tests/test_plan_act_browser_acceptance.py</files>
  <action>Use the established Playwright harness to verify selector visibility, keyboard use, default mode, switching, and request payload.</action>
  <verify>pytest -q tests/test_plan_act_browser_acceptance.py</verify>
  <done>The live Home Copilot sends plan and act modes exactly as selected.</done>
</task>
</tasks>
