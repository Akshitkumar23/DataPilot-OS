---
phase: 29-universal-output-engine
plan: 1C
status: complete
---

# Phase 29 — Work Package 1C Summary

## Objective
Implement the frontend output engine primitives for Phase 29: multi-artifact store accumulation, enhanced artifact stream presentation mapping, strict sandboxed HTML widget isolation, modular offline Apache ECharts canvas, universal block renderers, and upgraded `InteractiveChart.jsx` preserving all Playwright SVG hooks.

## Files Created / Modified (Strict Ownership)
- `src/components/output/SandboxedHtmlWidget.jsx` (NEW):
  - Renders HTML/SVG payloads inside `<iframe sandbox="allow-scripts" srcDoc={wrappedHtml}>` strictly without `allow-same-origin`.
  - Wraps payloads with `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none';">` as the first `<head>` child, stripping any prior CSP meta tag, plus dark workstation CSS and `ResizeObserver` JSON-RPC bridge.
  - Validates `event.source === iframeRef.current.contentWindow` and JSON-RPC `2.0` messages (`ui/notifications/size-changed` clamped to `140..680px`, `ui/message`, and `ui/open-link` with zero `window.open`).
- `src/components/output/EChartsCanvas.jsx` (NEW):
  - Uses modular tree-shaken `echarts/core`, `echarts/charts`, `echarts/components` (including `RadarComponent`), and `CanvasRenderer` — zero `eval()`.
  - Attaches `ResizeObserver` on container ref and disposes `chart.dispose()` cleanly on unmount.
  - Exports `plotlySpecToEChartsOption(spec)` converting `bar`, `histogram`, `scatter`, `pie`, `box`/`boxplot`, `heatmap`, `funnel`, `treemap`, `radar`/`scatterpolar`, `candlestick`, `sankey`, and `gauge` specs into dark-theme ECharts options, plus toolbar PNG export (`Copy PNG`, `PNG` download, `Zoom`).
- `src/components/output/UniversalBlockRenderers.jsx` (NEW):
  - Implements `DiffBlockRenderer`, `FileDownloadCardRenderer` (authenticated Fetch+Blob download using `getAuthHeaders` from `src/apiConfig.js` with inline error banner and zero `alert()`), `DocumentPreviewRenderer` (`.xlsx`/`.xls` sheet tabs, `.pdf` page-by-page navigation, `.parquet` schema & rows), `WebCitationRenderer` (`web_search`/`web_page`), `MetricsMatrixRenderer` (KPI cards, sorted leaderboard, color-scaled $N \times N$ matrix, CV folds, residuals, threshold calibration), `JsonTreeRenderer` (collapsible tree + Copy JSON), terminal card for `command_output`/`python_result`, and priority-sorted `DisplayBundleRenderer` supporting compact chat mode and full Canvas mode.
- `src/components/InteractiveChart.jsx` (MODIFIED):
  - Preserves `.interactive-chart-container` / `data-testid="interactive-chart-container"`, `.interactive-chart-svg` / `data-testid="interactive-chart-svg"`, `.chart-bar-rect` / `data-testid="chart-bar"`, and `.chart-point-circle` / `data-testid="chart-point"` in SVG mode for `bar`, `histogram`, and `scatter` (and `line`) traces.
  - Fixes SVG `zoomLevel` scaling (`width`, `height`, scroll container, percentage badge).
  - Integrates `EChartsCanvas` automatically for `echartsOption` (when basic SVG isn't active) or extended Plotly trace types (`pie`, `box`, `boxplot`, `heatmap`, `violin`, `treemap`, `sankey`, `graph`, `funnel`, `gauge`, `radar`, `parallel`, `candlestick`) while offering `Vector SVG`, `ECharts View`, and `Static PNG` switches.
- `src/utils/runStreamClient.js` (MODIFIED):
  - Preserves `streamCopilotRun` contract unchanged.
  - Enhances `artifactDocToPresentation(artifactDoc)` to extract `display_bundle`, `echarts_option`, `html_sandbox`, `diff`, `command_output`, `python_result`, `document_preview`, `web_search`, `web_page`, `system_info`, `reconciliation_report`, `extended_metrics`, `cv_folds`, `residual_diagnostics`, `threshold_tuning_payload`, `executed_sql`, `explain_plan`, `manifest`, and `download_url`, while keeping `unknown_blob` marked `unsupported: true` with `raw_content` preserved.
- `src/state/workflowStore.js` (MODIFIED):
  - Preserves all existing action types and adds `APPEND_ARTIFACT` (idempotent upsert by `artifact_id` preserving insertion order) and `CLEAR_ARTIFACTS`.

## Verification Evidence
- `npx oxlint src/utils/runStreamClient.js src/state/workflowStore.js src/components/InteractiveChart.jsx src/components/output/` → exit code `0` (`0 errors`, `2` informational `react(only-export-components)` warnings for `wrapSandboxedHtml` and `plotlySpecToEChartsOption`).
- `node tests/test_run_stream_client.mjs` → exit code `0` (`test_run_stream_client: PASS`).
- `node tests/test_query_result_presentation.mjs` → exit code `0` (`query-result-presentation: PASS` + `query-result-presentation (advanced workbench & FW-02/SQL): PASS`).
- In-memory Node contract checks (`workflowStore`, `artifactDocToPresentation`, modular `echarts` imports + `echarts.use`, `vite.transformWithOxc` JSX transform, `wrapSandboxedHtml` CSP ordering, `plotlySpecToEChartsOption` across 9 chart families, and `react-dom/server` `renderToStaticMarkup` verification of DOM hooks & block renderers) → exit code `0`, all PASS.
- `git diff --check -- src/utils/runStreamClient.js src/state/workflowStore.js src/components/InteractiveChart.jsx` → exit code `0`.
- Forbidden-pattern scan (`allow-same-origin`, `window.open`, `window.alert`/`confirm`/`prompt`, `unsafe-eval`, `dangerouslySetInnerHTML`, `eval(`) → 0 matches.

## Notes for Orchestrator Fan-In
- Note that `src/utils/auth.js` does not exist in this repository; `getAuthHeaders` lives in `src/apiConfig.js` and was imported cleanly from there.
- Per parallel `inherit` workspace coordination, changes are left unstaged in the working tree for Wave 1 fan-in (`npm run build` + commit).
