---
phase: 16
plan: 2
wave: 1
depends_on: []
files_modified:
  - src/App.jsx
  - src/components/AICoPilot.jsx
autonomous: true
must_haves:
  truths:
    - The existing Home Copilot screen stays visually intact.
    - A keyboard-accessible Plan/Act selector sits beside the prompt workflow.
    - Every Copilot submission carries the selected mode.
---

# Plan 16.2: Home Copilot Plan/Act selector

<objective>
Add one compact selector to the existing Home Copilot without creating another studio, dashboard, or duplicate execution UI.
</objective>

<tasks>
<task type="auto">
  <name>Add accessible Plan/Act selector</name>
  <files>src/components/AICoPilot.jsx</files>
  <action>Add a two-option selector near the composer, defaulting safely to Plan. Preserve quick actions, clarification flow, and current visual system.</action>
  <verify>npm run build</verify>
  <done>Plan and Act are selectable by pointer and keyboard and the chosen value is attached to all query paths.</done>
</task>
<task type="auto">
  <name>Forward selected mode to the API</name>
  <files>src/App.jsx</files>
  <action>Extend the existing submit payload with mode while preserving old callers and all current uncommitted user edits.</action>
  <verify>npm run build</verify>
  <done>Canonical /api/chat requests include mode and existing non-Copilot callers remain valid.</done>
</task>
</tasks>
