# Phase 28 Summary — Clean, Responsive Copilot Composer

## Root Cause Fixed
- `src/components/AICoPilot.jsx` previously contained a partial two-row composer update (`<textarea data-testid="copilot-composer-input">` above `<div data-testid="copilot-composer-toolbar">`) while leaving the legacy inline `<textarea ref={composerRef} rows={1} ...>` inside `copilot-composer-toolbar` between the `Copilot mode` selector and the `Send` button. That duplicate element rendered a squeezed vertical textarea between toolbar controls and captured `composerRef`.
- `tests/ui_components.test.js` still carried a pre-Phase-28 assertion expecting `Auto-Reconcile` from the removed `QUICK` suggestion strip, causing `node tests/ui_components.test.js` to fail.

## Changes Delivered
1. **Production UI (`src/components/AICoPilot.jsx`)**:
   - Removed the duplicate inline `<textarea>` inside `copilot-composer-toolbar` and closed the toolbar `<div>` cleanly.
   - Kept the single full-width `<textarea ref={composerRef} data-testid="copilot-composer-input">` on top (`display: 'block'`, `width: '100%'`, `minWidth: 0`, `boxSizing: 'border-box'`, `minHeight: 54`, `maxHeight: 160`) and aligned the auto-resize floor (`Math.min(Math.max(el.scrollHeight, 54), 160)`).
   - Grouped `▣ Attach screen`, `Access level` (`accessMenuRef`), and `Copilot mode` (`modeMenuRef`) inside `<div data-testid="copilot-composer-controls">` (`flexWrap: 'wrap'`, `flex: '1 1 140px'`, `minWidth: 0`), removed stray `marginBottom: 2`, and right-aligned `Send` / `Stop execution` (`marginLeft: 'auto'`, `flexShrink: 0`).
   - Added Escape key + outside `pointerdown` dismissal for `modeMenuRef`, mutual exclusion when toggling `Access level` vs `Copilot mode`, and `320px`-safe popover widths (`min(270px, 100%)` anchored to `copilot-composer-toolbar`, `maxWidth: 'calc(100vw - 24px)'`).
   - Confirmed `Quick:` and `quickPills` remain completely removed.
2. **Test Contracts (`tests/test_clean_copilot_composer.mjs`, `tests/ui_components.test.js`)**:
   - Strengthened `tests/test_clean_copilot_composer.mjs` to assert exactly `1` `<textarea>` inside `copilot-composer`, `0` `<textarea>` elements inside balanced `copilot-composer-toolbar`, vertical stacking (`input` before `toolbar`), wrapping left controls + right-aligned `Send`, and `Escape` dismissal guards for `atMention`, `showAccessMenu`, and `showModeDropdown`.
   - Updated `tests/ui_components.test.js` to replace the removed `Auto-Reconcile` quick-pill assertion with `Quick:` absence and `copilot-composer-input` before `copilot-composer-toolbar` assertions.

## Empirical Verification Results
- `npx oxlint src/components/AICoPilot.jsx tests/test_clean_copilot_composer.mjs tests/ui_components.test.js`: `0 errors` (`4` pre-existing warnings outside composer in `AICoPilot.jsx`).
- `npm run build`: Exit code `0` (`1810 modules transformed`, `543ms`).
- `git diff --check -- src/components/AICoPilot.jsx tests/test_clean_copilot_composer.mjs tests/ui_components.test.js`: Exit code `0`.
- `node --test tests/test_clean_copilot_composer.mjs tests/test_visible_full_access_ui.mjs tests/ui_components.test.js tests/test_hud_status_integration.js`: `4 passed, 0 failed`.
- `node tests/test_run_stream_client.mjs`, `node tests/test_query_result_presentation.mjs`, `node tests/test_context_picker.mjs`: all PASS (exit code `0`).

## Scope & Visual Gate Note
- Only `src/components/AICoPilot.jsx`, `tests/test_clean_copilot_composer.mjs`, `tests/ui_components.test.js`, and roadmap/progress logs were modified; backend logic, permissions, and unrelated UI remain untouched. Live Electron window rendering at `320px`/`440px`/`600px` was not visually inspected in this headless verification run.
