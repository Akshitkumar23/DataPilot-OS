# Phase 28 — Clean, Responsive Copilot Composer

## Goal

Repair the visibly broken Copilot input shown in the supplied screenshot with the smallest complete change. The composer must resemble a clean Codex-style input: a full-width prompt area on top and one compact toolbar below. It must remain usable at the supported 320 px Copilot-panel minimum width.

## Scope and decisions

- Change only the Copilot composer and its UI-contract tests.
- Keep `Attach screen`, `Access level`, `Plan/Act`, and Send behavior.
- Remove the visible `QUICK` suggestion strip and its pills from the rendered interface.
- Do not redesign the rest of DataPilot, change backend permissions, or add a dependency.
- Preserve keyboard behavior: Enter sends, Shift+Enter adds a line, Escape closes applicable popovers.
- Preserve loading/cancel behavior, access/mode menus, context picker, capture picker, and error feedback.
- Preserve the dirty working tree; no reset/revert or broad staging.

## Package A — Production composer layout

**Owner:** UI implementer  
**Files:** `src/components/AICoPilot.jsx` only

### Action

1. Restructure the prompt form into two vertical regions:
   - a textarea row spanning the full available width;
   - a toolbar row below it.
2. In the toolbar, group `Attach screen`, `Access level`, and `Plan/Act` on the left and keep Send on the right. Allow the left group to wrap safely if labels cannot fit, without shrinking the textarea or producing vertical text.
3. Set explicit layout safeguards (`width: 100%`, `minWidth: 0`, bounded textarea height, stable button shrink behavior). At 320 px panel width, the textarea must still be horizontally readable.
4. Keep access and mode popovers anchored above their respective controls and usable with keyboard/ARIA semantics.
5. Remove the rendered `QUICK` label and quick-action pill strip. Delete any state/constants/functions made dead solely by that rendering when safe; retain behavior used elsewhere.
6. Do not change permission mappings or execution behavior.

### Verify

```powershell
node --test tests/test_clean_copilot_composer.mjs tests/test_visible_full_access_ui.mjs tests/ui_components.test.js
npm run build
git diff --check -- src/components/AICoPilot.jsx
```

### Done criteria

- Textarea occupies a full-width first row and cannot collapse between toolbar controls.
- Toolbar remains usable at 320 px and normal widths.
- All four requested controls remain functional.
- No visible `QUICK` strip/pills remain.
- Existing access, Plan/Act, capture, send/cancel, and keyboard contracts are unchanged.

## Package B — Independent UI contracts

**Owner:** independent test author  
**Files:** `tests/test_clean_copilot_composer.mjs` and, only if stale assertions require it, `tests/ui_components.test.js`

### Action

Author requirement-driven static/component contracts independently of Package A. Assert:

- the composer form uses a vertical/two-row structure;
- the textarea is full width and ordered before/beyond the toolbar controls;
- the toolbar contains Attach screen, Access level, Copilot mode, and Send;
- shrink/wrap guards prevent narrow-panel collapse;
- `QUICK` and its suggestion-strip rendering are absent;
- access mappings and safe default from Phase 27 remain unchanged;
- keyboard and accessibility labels remain present.

Do not weaken a failing requirement to match implementation shortcuts.

### Verify

```powershell
node --test tests/test_clean_copilot_composer.mjs tests/test_visible_full_access_ui.mjs tests/ui_components.test.js tests/test_hud_status_integration.js
git diff --check -- tests/test_clean_copilot_composer.mjs tests/ui_components.test.js
```

### Done criteria

- Tests fail against the broken single-row layout and pass after Package A.
- No production file is modified by the test author.

## Final visual acceptance

Launch the desktop app through its normal launcher and inspect the Copilot panel at approximately 320 px, 440 px, and 600 px widths:

1. The prompt text reads horizontally in a full-width box.
2. Controls sit in a clean row below and wrap without overlap when necessary.
3. Access and Plan/Act menus open inside the viewport.
4. Attach screen and Send remain reachable.
5. There is no `QUICK` strip.
6. The rest of the application layout is unchanged.

If live Electron inspection is unavailable, production build plus the independent narrow-width contracts are the minimum automated gate; do not claim a live visual pass.
