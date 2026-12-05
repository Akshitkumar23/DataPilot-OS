# Phase 29 — Hybrid 4-Layer Universal Output Engine

## Goal
Replace the single-slot overwrite output pipeline (`SET_EXECUTION`) and limited 2.5-chart/plain-text viewers with a compositional **Hybrid 4-Layer Universal Output Engine** built specifically for offline air-gapped Electron + strict CSP (no `'unsafe-eval'`) + local small Ollama models:
1. **Ranked MIME DisplayBundle Registry (`backend/core/display_bundle.py`)**: Every backend tool artifact automatically carries typed declarative blocks & ranked MIME representations (`grid`, `echarts`, `diff`, `file`, `document`, `web`, `metrics`, `json`, `html_sandbox`, `mcp_app`, `png`) without breaking any existing `test_artifact_contract.py` or `test_tool_contract_completeness.py` contracts.
2. **Offline Apache ECharts Engine (`EChartsCanvas.jsx` + `InteractiveChart.jsx`)**: Handles 15+ chart families (`bar`, `line`, `scatter`, `histogram`, `box`/`boxplot`, `heatmap`, `pie`, `treemap`, `sankey`, `graph`, `radar`, `parallel`, `funnel`, `gauge`, `candlestick`) with zero `eval()`, dark workstation theme, and interactive zoom/hover — while preserving the Playwright SVG hooks (`.interactive-chart-svg`, `.chart-bar-rect`, `.chart-point-circle`) and wiring real `zoomLevel` scaling.
3. **Sandboxed `iframe srcdoc` Escape Hatch (`SandboxedHtmlWidget.jsx`, MCP Apps `SEP-1865` pattern)**: Safely renders arbitrary interactive HTML/SVG/widgets (`text/html;profile=sandbox` / `text/html;profile=mcp-app`) inside `<iframe sandbox="allow-scripts" srcDoc={...}>` strictly **without `allow-same-origin`**, injecting an immutable `<meta>` CSP (`default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none';`) and JSON-RPC `postMessage` resize/action bridge. Preserves `mcp_bridge.py` `_meta` / `ui://` resources and adds workspace-contained artifact file download endpoint.
4. **Unified Multi-Block Run Canvas & Rich Chat (`ResultPanel.jsx`, `AICoPilot.jsx`, `formattedText.jsx`, `runStreamClient.js`, `workflowStore.js`, `App.jsx`)**:
   - Fixes `ReferenceError` crashes in `formattedText.jsx` (`ExternalLink`, `Check`, `Copy`, `copiedKey`) and adds GFM Markdown tables, offline bundled **KaTeX** LaTeX math, and Mermaid/diagram cards.
   - Replaces single-artifact overwrite with a multi-artifact Run Canvas (`artifacts[]` accumulation + Canvas tab/cards) and unified `DisplayBundleRenderer` without modifying a single byte inside the SHA-256 frozen Home block (`src/App.jsx:1482-1735`).

## Non-Negotiable Constraints
- Byte-identical preservation of `src/App.jsx:1482-1735` (SHA-256 `fbb906caa6e76c3977da85c69ac1e0b9825b2ad6051a28d21d825cad14cf65ee`).
- Zero `'unsafe-eval'`, zero external CDNs, zero mock/fake fallbacks, zero silent error swallowing.
- 100% preservation of `ExecutionReceipt` HMAC immutability (`extra="forbid"`), `test_tool_contract_completeness.py`, and `test_artifact_contract.py`.

## Wave Decomposition & Strict Non-Overlapping Ownership

### Wave 1 (Parallel Implementation)
1. **Work Package 1A (`gsd-executor` — Backend DisplayBundle & Artifact File Download)**:
   - Files: `backend/core/display_bundle.py` (NEW), `backend/core/run_events.py`, `backend/api/chat.py`, `backend/agent/copilot_tools.py`
   - Action: Implement canonical MIME DisplayBundle builder covering all 57 tools (`grid`, `echarts` options for histogram/box/heatmap/pie/bar/line/scatter, `file`, `diff`, `document`, `web`, `metrics`, `json`, `html_sandbox`, `mcp_app`), auto-enrich `register_artifact()` non-destructively, add `/api/chat/download-artifact-file` with strict workspace/temp-export containment + path traversal rejection, keep existing payload keys untouched.
   - Verify: `pytest tests/test_artifact_contract.py tests/test_tool_contract_completeness.py tests/test_ds_productivity_capabilities.py -k "not live"`

2. **Work Package 1B (`gsd-executor` — MCP Apps `_meta` & `ui://` Bridge)**:
   - Files: `backend/agent/mcp_bridge.py`
   - Action: Preserve `_meta` & `annotations` on `list_tools` and `list_resources` (plus cursor pagination for remote `list_resources`), support `ui://` resource fetching (`text/html;profile=mcp-app`) in MCP call normalization cleanly without weakening SSRF/air-gap checks.
   - Verify: `pytest tests/test_antigravity_extensions.py tests/test_network_privacy_and_mcp_crud.py`

3. **Work Package 1C (`gsd-executor` — Stream Adapter, State, Sandboxed Widget, ECharts & Block Renderers)**:
   - Files: `src/utils/runStreamClient.js`, `src/state/workflowStore.js`, `src/components/output/SandboxedHtmlWidget.jsx` (NEW), `src/components/output/EChartsCanvas.jsx` (NEW), `src/components/output/UniversalBlockRenderers.jsx` (NEW), `src/components/InteractiveChart.jsx`
   - Action: Extend `artifactDocToPresentation()` for `display_bundle`, typed payloads, and explicit `unsupported` handling (`unknown_blob` remains unsupported). Add `APPEND_ARTIFACT` / run-canvas state helpers in `workflowStore.js`. Build strict sandboxed `iframe srcDoc` renderer, tree-shaken offline ECharts renderer (`plotlySpecToEChartsOption` + native ECharts option), Diff/File/Document/Web/JSON-Tree/Metrics-Matrix renderers, and upgrade `InteractiveChart.jsx` keeping protected SVG hooks + wiring `zoomLevel`.
   - Verify: `node tests/test_run_stream_client.mjs`, `node tests/test_query_result_presentation.mjs`, `npm run build`

4. **Work Package 1D (`gsd-executor` — Rich Markdown/KaTeX/Mermaid & `formattedText.jsx` Crash Fixes)**:
   - Files: `src/components/copilot/formattedText.jsx`, `src/main.jsx` (import `katex/dist/katex.min.css` locally if needed)
   - Action: Fix undefined `ExternalLink`, `Check`, `Copy`, and `copiedKey` ReferenceErrors; keep `createFormattedTextRenderer` signature backward-compatible + `renderFormattedText` regex invariant intact; add GFM Markdown table renderer, offline bundled KaTeX math (`$...$` / `$$...$$`), and Mermaid/diagram structured block card.
   - Verify: `node tests/ui_components.test.js`, `npx oxlint src/components/copilot/formattedText.jsx`, `npm run build`

### Wave 2 (Parallel Integration & Independent Adversarial Testing)
5. **Work Package 2A (`gsd-executor` — Workspace Canvas & Copilot Inline Integration)**:
   - Files: `src/components/ResultPanel.jsx`, `src/components/AICoPilot.jsx`, `src/App.jsx` (strictly OUTSIDE lines `1482-1735`)
   - Action: Wire multi-artifact Run Canvas (`Canvas` tab + stacked step artifacts + `DisplayBundleRenderer` for unsupported/metrics/diff/file/document/web/json/sandboxed-HTML), wire compact inline `DisplayBundleRenderer` + `copiedKey` in `AICoPilot.jsx`, and accumulate per-run artifacts in `handleOpenArtifact` (`App.jsx:738-779` & `883-934`). Verify frozen Home block SHA-256 untouched.
   - Verify: `npm run build`, `npx oxlint src/`, `node --test tests/test_clean_copilot_composer.mjs tests/ui_components.test.js`

6. **Work Package 2B (`gsd-verifier` — Comprehensive Unit, Integration & Adversarial Test Suite)**:
   - Files: `tests/test_universal_output_engine.py` (NEW backend unit + integration + adversarial tests), `tests/test_universal_output_ui.mjs` (NEW frontend unit + integration + XSS/sandbox/ECharts/KaTeX/table/canvas contract tests)
   - Action: Independently test DisplayBundle generation for all artifact families, diff/document/file/web/sandboxed-HTML/MCP-`ui://`, workspace download path-traversal (`../`, UNC, symlink) rejection, `SandboxedHtmlWidget` lack of `allow-same-origin` + `connect-src 'none'`, `EChartsCanvas` zero-`eval` offline compatibility, `formattedText.jsx` crash-free code blocks/links/GFM tables/KaTeX math, multi-artifact Run Canvas non-overwrite behavior, and frozen Home block SHA-256 invariance.
   - Verify: Full pytest + Node test suites + `npm run build` + `oxlint`.
