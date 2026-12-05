# Phase 27: Visible Full Access Control

## Goal

Make the Copilot composer expose one obvious, Codex-style **Full access** control. The control must update the existing `/api/agent/policy` `full_access` value, remain disabled by default, and never weaken backend approvals, sandboxing, journaling, or network policy. Keep **▣ Attach screen**. Remove the visible **⚡ Skills & MCP** interface and the unused Home footer status bar.

## Constraints

- Work from the current dirty working tree; never reset, revert, or overwrite existing changes.
- Reuse `agentControl.full_access` and `handleUpdateAgentPolicy`; do not add a second permission state or backend endpoint.
- UI wording may say **Full access**, but helper text must state that safety checks and confirmations still apply.
- A failed policy request must leave the previous access state visible and surface the existing error.
- Do not remove Skills, Plugins, MCP, network, or model backend capabilities. Only remove their dedicated visible popover/entry point.
- Stage only exact owned paths after checking `git diff --cached --name-only`.

## Package A — Copilot access control

**Owner files**

- `src/components/AICoPilot.jsx`

**Action**

1. Remove the header **⚡ Skills & MCP** button and its visible popover.
2. Add one composer-level **Full access** button next to **▣ Attach screen**, using the existing `agentControl.full_access` state and `handleUpdateAgentPolicy({ full_access: ... })`.
3. Give the button an accessible pressed/expanded state and a compact menu or confirmation surface with exactly the two useful choices: safe workspace access and full/expanded filesystem access. The selected state must be visually obvious and persist through the existing policy API.
4. Keep the button disabled while `agentControl.saving` is true; do not optimistically claim a state before the API succeeds.
5. Remove only extension-popover state, handlers, effects, and imports that become provably unused. Retain shared model/network data if another visible control still consumes it.

**Verify**

```powershell
node --test tests/test_visible_full_access_ui.mjs tests/ui_components.test.js
npm run build
```

**Done**

- The composer visibly contains **Attach screen** and **Full access**.
- No visible `Skills & MCP` label/button/popover remains.
- Clicking the control calls the existing full-access policy update and accurately reflects success/failure.
- Default render is safe/disabled when policy data is absent.

## Package B — Home footer cleanup

**Owner files**

- `src/App.jsx`
- `src/components/StatusBar.jsx` (delete only if no production caller remains)

**Action**

1. Remove the Home footer `<StatusBar />` render and import.
2. Remove `networkPolicy`, system-memory polling, derived props, and event wiring only where reference search proves they exist solely for the removed footer.
3. If `StatusBar.jsx` has no remaining production caller, delete it; otherwise leave the reusable component intact.
4. Do not alter backend memory, streaming, spill, or network-policy behavior—only remove the requested UI/status plumbing.

**Verify**

```powershell
node --test tests/test_visible_full_access_ui.mjs tests/test_hud_status_integration.js
npm run build
```

**Done**

- Home no longer displays `DataPilot OS Ready`, `100% Air-Gapped`, `RAM:`, or `Disk Spilling` footer text.
- App has no dead `StatusBar` import/render or footer-only state/effects.
- Other Home modules and Copilot layout still build.

## Package C — Independent UI contract tests

**Owner files**

- `tests/test_visible_full_access_ui.mjs` (new)
- `tests/ui_components.test.js`
- `tests/test_hud_status_integration.js`

**Action**

1. Add a source-level UI contract test independent of implementation details that asserts:
   - one visible composer access control labelled `Full access`;
   - it uses the existing `full_access` policy update;
   - safe/disabled is the fallback state;
   - `Attach screen` remains;
   - visible `Skills & MCP` control is absent;
   - App does not render/import `StatusBar` or the requested footer strings.
2. Update obsolete tests that currently require the Skills/MCP popover and StatusBar telemetry UI. Preserve unrelated TitleBar/Ribbon/HUD assertions.
3. Add negative checks against duplicate Full access controls.

**Verify**

```powershell
node --test tests/test_visible_full_access_ui.mjs tests/ui_components.test.js tests/test_hud_status_integration.js
npm run build
```

**Done**

- Tests fail on the old UI and pass only after Packages A and B.
- No test preserves the removed footer or Skills/MCP button by accident.

## Integration order

1. Packages A and B may execute in parallel because their production files do not overlap.
2. Package C authors the independent contract in parallel, then reruns after A and B finish.
3. Final verification runs all three Node suites plus the production build and `git diff --check` on the scoped files.

