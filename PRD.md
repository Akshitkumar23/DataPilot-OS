# Product Requirements Document (PRD) — DataPilot OS Enterprise

## Project Overview
DataPilot OS is an offline-first, air-gapped, verifiable AI data science operating system. It decouples probabilistic semantic intent planning from deterministic mathematical execution, delivering tamper-evident analytical provenance, automated PII governance, out-of-core big data handling, and private server multi-client deployment.

---

## Architectural Stack
- **Desktop / Workstation Client:** Electron + React (Vite) + Lucide Icons + Tailwind Dark Workstation Theme
- **Analytical Kernel:** Python 3.14 + DuckDB (Zero-Copy Columnar SQL) + scikit-learn + statsmodels + SciPy + NumPy
- **Cryptographic Security & Licensing:** SHA-256 + HMAC-SHA256 digital signatures + hardware fingerprinting (`DPNODE-...`)
- **Intelligence Gateway:** Pluggable adapters (`ollama`, `llama_cpp`, `openai_compatible`, `anthropic`) with Zero Silent Fallback
- **Data Governance:** Reversible pseudonymization vault (`PIITokenVault`) with Luhn (Cards), Verhoeff (Aadhaar), PAN, SSN, and RFC email/phone validators

---

## Completed Enterprise Tasks (100% Empirically Verified)

- [x] **Task 1: Verifiable Execution Receipts & Provenance Engine**
  - Files: `backend/ds_engine/execution_receipt.py`, `backend/api/receipt_routes.py`
  - Action: SHA-256 fingerprinting of input files, schema snapshots, exact AST/SQL code, Bessel $ddof=1$ and leak guard checks, HMAC-SHA256 signature, JSON/HTML badge exports.
  - Verify: `pytest tests/test_execution_receipt.py tests/test_receipt_integration.py` -> 32 passed.

- [x] **Task 2: Enterprise Data Governance & Automated PII Sanitizer**
  - Files: `backend/governance/pii_sanitizer.py`, `backend/api/governance_routes.py`
  - Action: High-throughput regex and algorithmic validators (Luhn, Verhoeff, PAN, SSN), reversible token vault (`PII_EMAIL_0001`), zero-leak audit ledger, pre-LLM prompt sanitization.
  - Verify: `pytest tests/test_pii_sanitizer.py tests/test_governance_integration.py` -> 30 passed.

- [x] **Task 3: Out-of-Core Big Data Engine & DuckDB Streaming Projection**
  - Files: `backend/ds_engine/streaming_engine.py`, `backend/api/streaming_routes.py`
  - Action: `MemoryGuard` with 40% RAM thresholding, zero-copy Parquet streaming, projection pushdown, DuckDB out-of-core summary statistics and group-by aggregations.
  - Verify: `pytest tests/test_streaming_engine.py tests/test_streaming_integration.py` -> 34 passed.

- [x] **Task 4: Air-Gapped Node Licensing & Headless Private Server Daemon**
  - Files: `backend/licensing/node_license.py`, `backend/server_daemon.py`, `datapilot_cli.py`
  - Action: Hardware fingerprinting (`DPNODE-...`), HMAC license verification, offline Community default, Intranet gate (`0.0.0.0` blocked without Enterprise license), multi-worker daemon, full CLI suite.
  - Verify: `pytest tests/test_node_license.py tests/test_server_daemon.py` -> 67 passed.

- [x] **Task 5: Unified Multi-Model Gateway & Dynamic Provider Adapters**
  - Files: `backend/intelligence/model_gateway.py`, `backend/api/model_routes.py`, `backend/intelligence/intent_engine.py`
  - Action: Pluggable adapters (`ollama`, `llama_cpp`, `openai_compatible`, `anthropic`), strict Zero Silent Fallback rule, temperature=0.0 determinism, dynamic Pydantic schema validation.
  - Verify: `pytest tests/test_model_gateway.py tests/test_model_integration.py` -> 43 passed.

- [x] **Task 6: 10x Hero Workflow — Customer Folder Auto-Reconciler**
  - Files: `backend/workflows/folder_reconciler.py`, `backend/api/workflow_routes.py`
  - Action: Batch multi-format directory scanner (CSV, TSV, Excel, Parquet), Levenshtein synonym clustering, type divergence reconciliation, cross-file sequential drift detection, executive HTML audit report, and SSE progress streaming.
  - Verify: `pytest tests/test_folder_reconciler.py tests/test_workflow_integration.py` -> 30 passed.

- [x] **Task 7: Clean Dark Workstation UI Polish ("Zero Ghichpich") & Hub**
  - Files: `src/components/WorkflowsStudio.jsx`, `src/components/ReceiptsModal.jsx`, `src/components/GovernancePanel.jsx`, `src/components/TitleBar.jsx`, `src/components/Header.jsx`, `src/components/StatusBar.jsx`, `src/components/TerminalHUD.jsx`
  - Action: High-contrast workstation theme (`#090d16` canvas, `#0f172a` cards, Lucide icons), folder reconciler UI, cryptographic verification modal, PII vault shield, 3-tier memory pressure meter, air-gapped node status pill.
  - Verify: `node tests/ui_components.test.js` & `npm run build` -> 1,810 modules transformed in 979ms with 0 errors.

- [x] **Task 8: Adversarial Real-World Verification & Black-Box Test Suite**
  - Files: `tests/test_enterprise_readiness.py`, `tests/test_security_boundaries.py`
  - Action: Hostile SQL injection, corrupted/zero-byte files, extreme float scales (`1e308`, `NaN`, `Inf`), dirty PII boundary evasion, cryptographic signature bit-flipping, hardware spoofing, path traversal containment (`../../etc/passwd`), and 100% offline air-gapped network isolation.
  - Verify: `pytest tests/test_enterprise_readiness.py tests/test_security_boundaries.py` -> 34 passed.

- [x] **Task 9: Unified LLM-Assisted Plan/Act Workflow**
  - Files: `backend/api/chat.py`, `backend/core/workflow_state.py`, `modules/planning_agent.py`, `src/App.jsx`, `src/components/AICoPilot.jsx`, `src/utils/responseContract.js`, `tests/test_plan_act_contract.py`, `tests/test_plan_act_browser_acceptance.py`.
  - Action: Added safe Plan mode, exact persisted-plan Act execution, LLM-grounded dynamic capability planning, approval and dataset-hash gates, and an in-place Home Copilot review/run flow.
  - Verify: Phase 16 API, browser, chat, canonical-response, and workflow integration suites -> 45 passed; Vite build passed.

## Planned Phase 17 — Unified Durable Agent Runtime

- [x] **Task 10A: Transactional Investigation Store**
  - Persist versioned investigations, plans, task events, grants, approvals, evidence, artifacts, checkpoints, and rollback records in SQLite.
  - Verify: `python -m pytest tests/test_investigation_store.py -q`.

- [x] **Task 10B: Capability and Command Security Hardening**
  - Bind approvals to exact tasks/versions/tools/arguments/grants; remove unsafe Python/npm auto-approval; fail closed for tokenless non-loopback exposure.
  - Verify: `python -m pytest tests/test_agent_capability_policy.py tests/test_workspace_path_security_adversarial.py -q`.

- [x] **Task 10C: Source-Native Home Copilot Integration**
  - Route Home Copilot Plan/Act through the durable agent runtime and convert selected/typed local paths into scoped grants without hidden desktop upload.
  - Verify: focused chat/source-native tests plus `npm run build`.

- [x] **Task 10D: Independent Adversarial Verification**
  - Test mutation boundaries, restart/replay/races, path escape, command bypass, corrupt persistence, and no-hidden-upload behavior.
  - Verify: `python -m pytest tests/test_phase17_adversarial.py -q` plus the exact regression files in `.gsd/phases/17/1-PLAN.md`.

- [x] **Task 11: Phase 18 Reversible 14-Stage DS Investigation Lifecycle Engine**
  - Implement durable state transitions, hash-verified evidence artifacts, and mid-run pause context recovery.
  - Verify: `pytest tests/test_investigation_lifecycle_persistence.py tests/test_investigation_state_machine.py` -> 72 passed.

- [x] **Task 12: Phase 19 Safe In-Place Local Path Investigation (Zero Uploads)**
  - Native local path picker in Home Copilot, auto-source authorization grant, direct in-place DuckDB/Pandas querying without HTTP upload.
  - Verify: `pytest tests/test_inplace_chat_integration.py` -> 13 passed.

- [x] **Task 13: Phase 20 Lean UI & Backend Consolidation**
  - Purged 7 unrendered studio components (~3,410 lines) and 4 dead backend files (~4,200 lines).
  - Verify: `npm run build` -> 1,809 modules transformed in 760ms (0 errors).

- [x] **Task 14: Phase 21 Autonomous Multi-Stage Investigation Decomposer & Execution Runner**
  - Autonomous Campaign Planner decomposing natural language inquiries into 7-stage DAGs without hardcoding; Campaign Runner executing DAGs sequentially in Act mode; Report Synthesizer compiling 7-section senior data scientist executive reports sealed with HMAC-SHA256 receipts.
  - Verify: `pytest tests/test_autonomous_investigation_e2e.py` -> 4/4 must-haves passed (100%).

- [x] **Task 15: Phase 22 Cross-Industry Evaluation Benchmark Suite**
  - Generated realistic datasets in E-Commerce, Telecom, Clinical Trials, Media Streaming, and Banking.
  - Implemented `CrossIndustryBenchmarkRunner` in `backend/investigation/benchmarks.py`.
  - Zero domain leakage, dynamic target resolution (`has_churned`, `churn_label`, `adverse_event_flag`, `early_exit_drop`, `y`), and 100% valid cryptographic HMAC-SHA256 receipts across all 5 industries.
  - Verify: `pytest tests/test_cross_industry_benchmarks.py` -> 6 passed (100%).

- [x] **Task 16: Phase 23 Local LLM Fine-Tuning Pipeline & Trace Exporter**
  - Implemented `FineTuningTraceExporter` in `backend/intelligence/fine_tuning_exporter.py` with multi-turn ChatML, ShareGPT, and Alpaca JSONL exports.
  - Strict cryptographic tamper filter: unverified/tampered receipts and errored stages are rejected with `rejected_tampered >= 1`.
  - Created `datapilot_finetune.py` CLI (`export`, `generate-config`) and production-grade `configs/qwen_lora_config.yaml` 4-bit QLoRA config for Unsloth/Axolotl.
  - Verify: `pytest tests/test_fine_tuning_exporter.py tests/test_fine_tuning_pipeline.py` -> 10 passed (100%).

- [x] **Task 17: DS Productivity 6-Feature Pack & Persistent Copilot UX**
  - Implemented `join_datasets`, `export_dataset`, `pivot_table`, richer `generate_chart` (`histogram`, `box`, `heatmap`, `pie`), and `predict_with_model` across `backend/agent/copilot_tools.py` and `backend/agent/copilot_agent.py`.
  - Authored 4 built-in DS domain skills (`churn-cohort-analysis`, `time-series-forecast-checklist`, `leakage-safe-automl`, `financial-kpi-reconciliation`) under `.datapilot/skills/` and bumped `format_prompt_catalog(max_items=16)` in `backend/agent/skills_loader.py`.
  - Added persistent SQLite `ChatThreadStore` (`backend/persistence/chat_threads.py`, `/api/chat/threads`), one-click `.ipynb`/`.py` notebook export (`POST /api/chat/export-notebook` in `backend/api/chat.py`), and hardware-aware Ollama recommendations + air-gap-enforced pull (`backend/api/ollama.py`), wired into `src/App.jsx` and `src/components/AICoPilot.jsx`.
  - Verify: 13-suite pytest (`-k "not live"`) -> `97 passed, 1 deselected`, live Ollama `test_copilot_react_agent.py -k "live"` -> `1 passed`; `npm run build` (`1811 modules`, `601ms`, `0 errors`), `npx oxlint` (`0 errors`), and all 5 Node JS/MJS suites PASS.

- [x] **Task 18: Phase 28 Clean, Responsive Copilot Composer**
  - Files: `src/components/AICoPilot.jsx`, `tests/test_clean_copilot_composer.mjs`, `tests/ui_components.test.js`
  - Action: Removed leftover duplicate squeezed `<textarea>` inside `copilot-composer-toolbar`, enforced single full-width prompt row (`copilot-composer-input`) above responsive wrapping `copilot-composer-controls` + right-aligned Send/Stop (`marginLeft: 'auto'`), bounded popover widths for 320px panels, wired Escape/outside-click dismissal for both Access & Plan/Act menus, and removed stale `Auto-Reconcile` quick-pill test expectation.
  - Verify: `node --test tests/test_clean_copilot_composer.mjs tests/test_visible_full_access_ui.mjs tests/ui_components.test.js tests/test_hud_status_integration.js` (`4/4` pass), `npm run build` (`1810 modules`, `543ms`, 0 errors), `npx oxlint` (`0 errors`), `git diff --check` (exit code 0), and stream/presentation/context-picker JS suites PASS.

- [x] **Task 19: Copilot Access-Mode Enforcement & Compact-Model Grounding**
  - Files: `backend/agent/copilot_agent.py`, `backend/agent/copilot_tools.py`, `backend/agent/permissions.py`, `backend/agent/tools.py`, `backend/agent/subagent_runner.py`, `tests/test_access_modes_and_compact_tools.py`
  - Action: Enforced Review/Auto-edit/Full-access policy at the backend approval gate, made Full access expand only to enumerated local drives while preserving canonical path and destructive-action checks, reduced the compact Qwen tool catalog to a reliable eight-tool budget with one bounded empty-response retry, routed standard-folder requests such as Desktop deterministically, and preserved real directory names in the model observation.
  - Verify: targeted backend regression `110 passed`; exact live `qwen2.5:3b-instruct` Desktop request used `list_directory({"path":"Desktop"})`, read `C:\Users\Mr\Desktop`, and returned all 30 observed names; three Copilot UI contract suites passed; `npm run build` passed with 1810 modules.

- [x] **Task 20: Nested Standard-Folder Resolution & Atomic Access States**
  - Files: `backend/agent/copilot_agent.py`, `backend/agent/permissions.py`, `backend/api/agent.py`, `tests/test_access_modes_and_compact_tools.py`, `tests/test_access_mode_normalization.py`, `tests/test_safe_permission_defaults.py`
  - Action: Resolved query-mentioned children such as `Desktop\DropPrint` from the real filesystem even when the compact model emits a bare child, empty path, parent-only path, wrong-root absolute path, case mismatch, or traversal-shaped argument; grounded directory answers in actual observations; made failed final tool calls return `FAILED`; made approval IDs one-use; normalized access settings to exactly Review+scoped, Auto-edit+scoped, or Autonomous+Full-access and failed closed on invalid persisted/API combinations.
  - Verify: exact live Qwen prompt resolved `C:\Users\Mr\Desktop\DropPrint` and correctly reported `Items: 0`, matching direct Windows `COUNT=0`; broad backend/security regression `180 passed`; three UI contracts passed; Vite production build passed with 2402 modules.

- [x] **Task 21: Phase 29 Hybrid 4-Layer Universal Output Engine**
  - Files: `backend/core/display_bundle.py`, `backend/core/run_events.py`, `backend/api/chat.py`, `backend/agent/copilot_tools.py`, `backend/agent/mcp_bridge.py`, `src/main.jsx`, `src/state/workflowStore.js`, `src/utils/runStreamClient.js`, `src/components/output/{SandboxedHtmlWidget,EChartsCanvas,UniversalBlockRenderers}.jsx`, `src/components/InteractiveChart.jsx`, `src/components/copilot/formattedText.jsx`, `src/components/ResultPanel.jsx`, `src/components/AICoPilot.jsx`, `src/App.jsx`, `tests/test_universal_output_engine.py`, `tests/test_universal_output_ui.mjs`
  - Action: Replaced single-slot execution overwrites and limited renderers with ranked MIME DisplayBundles, workspace-contained artifact downloads, MCP Apps `_meta`/`ui://` bridge, tree-shaken offline Apache ECharts (15+ chart families), strict `sandbox="allow-scripts"` `srcDoc` widget escape hatch, fixed `formattedText.jsx` ReferenceErrors + added GFM tables/KaTeX/Mermaid, and wired Multi-Artifact `Run Canvas` + inline Copilot artifact preview without modifying `App.jsx`'s Home workspace block.
  - Verify: `test_universal_output_engine.py` (`16/16`) + 14-suite backend (`-k "not live"` -> `137 passed, 1 deselected`), `test_unified_agent_architecture.py` (`17 passed`), live Ollama test (`1 passed`); `npm run build` (`2402 modules`, `1.13s`), `npx oxlint` (`0 errors`), `node --test` across 6 UI suites (`16 passed, 0 failed`) + 3 standalone MJS suites PASS.

- [x] **Task 22: Phase 29 Independent Security, Load & Integration Hardening**
  - Files: `.gitignore`, `backend/core/display_bundle.py`, `backend/agent/mcp_bridge.py`, `electron/main.cjs`, `src/components/output/*`, `src/state/workflowStore.js`, `src/App.jsx`, `src/components/AICoPilot.jsx`, `src/components/copilot/formattedText.jsx`, Phase 29 and Electron security tests.
  - Action: Made structured MIME blocks outrank HTML/MCP escape hatches; bounded grids and MCP frames; blocked bearer-token download exfiltration and sandbox navigation side channels; made ignored renderer sources trackable; prevented stale cross-run artifact insertion; bounded inline preview memory; blocked automatic remote-image requests; added visible malformed-chart errors and Electron subframe request/navigation guards.
  - Verify: Phase 29 backend/MCP contracts `73 passed`; cross-feature backend regression `180 passed`; analytical visualization contracts `8 passed, 1 intentionally deselected`; renderer/Electron/UI security contracts `19 passed`; existing UI suites and production build passed (`2402 modules`); static checks had zero errors.

- [x] **Task 23: Phase 30 Clean Structured Execution Trace & Noise-Free Console Logs**
  - Files: `backend/core/execution_trace.py`, `backend/main.py`, `backend/production_entry.py`, `electron/main.cjs`, `modules/{capability_registry,planning_agent,execution_engine,auto_insights,ml_engine,report_generator,visualization,query_orchestrator,semantic_planner}.py`, `backend/api/chat.py`, `backend/agent/{copilot_agent,copilot_tools,orchestrator}.py`, `backend/intelligence/ollama_service.py`, `backend/ds_engine/operators/registry.py`, `src/utils/datasetPathExtractor.js`, `src/App.jsx`, `tests/test_logging_and_execution_trace.py`, `tests/test_frontend_authorize_and_health.mjs`
  - Action: Removed duplicate module `StreamHandler`s and per-tool/per-driver startup INFO spam (96 lines -> 1 summary line), added `HealthProbeAccessFilter` for routine `/health`/`/livez` `200`/`204`/`304` suppression, added CRLF-safe non-mutating PII+secret-redacted `TRACE | req=<id> | hop=<hop>` execution tracing with `origin=relpath:line` end-to-end, fixed multi-line `[Python]` framing in `electron/main.cjs`, and eliminated `POST /api/datasets/authorize-source` 404s and `/health` lifecycle double-polling in `src/App.jsx` (Home block byte-identical).
  - Verify: `tests/test_logging_and_execution_trace.py` (`9 passed`), 4 backend regression suites (`58 passed`), `test_unified_agent_architecture.py` (`17 passed`), live Ollama `test_copilot_react_agent.py -k "live"` (`1 passed`), 7 Node JS/MJS suites (`26 passed`), `npx oxlint` (`0 errors`), `npm run build` (`vite v8.1.5`, `10.07s`), `py_compile` & scoped `git diff --check` clean.

- [x] **Task 24: Phase 31 Multi-Drive Path Resolution, Environment Grounding & `PATH_NOT_FOUND` Recovery**
  - Files: `backend/agent/tools.py`, `backend/agent/copilot_tools.py`, `backend/agent/copilot_agent.py`, `tests/test_multidrive_path_recovery.py`
  - Action: Exposed all mounted/authorized drives in `_build_passive_context_summary` and Rule 11, added generic colon-less drive shorthand (`d\projects`, `e/data`, `d:`) and `<letter> drive` resolution across `_resolve_workspace_scoped_path` and `_scope_directory_path_to_standard_folder` (preserving workspace-relative shadowing and fail-closed `_assert_scoped_containment`), added bounded `_suggest_authorized_paths` + `dir_count`/`file_count` in `list_directory`, fixed `_query_requests_file_content` vs directory grounding, formatted `Items: <total> (Folders: <dirs>, Files: <files>)`, boosted compact 8-tool drive selection, and added bounded Turn-2 `path_recovery_nudge`.
  - Verify: `tests/test_multidrive_path_recovery.py` + `test_access_modes_and_compact_tools.py` + `test_workspace_path_security_adversarial.py` -> `40 passed in 7.97s`; live Ollama `qwen2.5:3b-instruct` `"mere d\projects ma kitne folder hai"` -> `SUCCEEDED` (`Items: 11 (Folders: 8, Files: 3)` exact disk match). Concurrent `31-scalable-output-and-access-semantics` edits caused unrelated 10/104 & 1/17 regressions tracked in `.gsd/phases/31-multidrive-path-recovery/31-GAP-01-PLAN.md`.

- [x] **Task 25: Phase 32 Universal 7B/Cloud-Ready Agent, BYOK Cloud Streaming & Regression Closure**
  - Files: `backend/intelligence/ollama_service.py`, `backend/agent/subagent_runner.py`, `backend/core/display_bundle.py`, `backend/agent/tools.py`, `backend/agent/copilot_tools.py`, `backend/agent/copilot_agent.py`, `tests/test_golden_agent_eval.py`, `tests/test_copilot_agent.py`, `tests/test_logging_and_execution_trace.py`, `tests/test_copilot_reasoning_calc_system_tools.py`, `tests/test_ux_phase4_run_control.py`, `tests/test_unified_agent_architecture.py`
  - Action: Bridged `ModelGateway` (`openai_compatible`, `anthropic`) SSE tool-calling streaming & fail-closed airgap/API-key checks into `ollama_service`; disabled 3B query-regex overrides for `7B standard` (`budget=16`) and `deep/cloud` (`budget=28`) tiers via `allow_small_model_arg_overrides`; replaced static drive context with dynamic OS/Home/Standard-Folders/N-volume/Policy/Schema snapshot; added SQL `similar_columns` hints, recovery nudges, `_handle_read_document` `sheet_name` handling, and `.xlsx` `display_bundle` normalization; aligned test fixtures with Phase 31 `AUTO_EDIT` read policy & fixed `DATAPILOT_API_TOKEN` `monkeypatch` leak; added Golden Multi-Tier Eval suite.
  - Verify: 14-suite pytest (`203 passed, 0 failed`), live Ollama `test_copilot_react_agent.py -k "live"` (`1 passed`), 7 Node JS/MJS suites (`26 passed`), `npx oxlint` (`0 errors`), `npm run build` (`2404 modules`, `1.04s`), `py_compile` & scoped `git diff --check` exit code `0`.

- [x] **Task 26: Phase 33 Safe `7B` Default Migration, Live `7B` Registration & Privacy-First Cloud Qwen UI**
  - Files: `backend/intelligence/{ollama_service,model_gateway}.py`, `backend/agent/{config,network_policy}.py`, `backend/main.py`, `backend/api/{chat,extensions,model_routes}.py`, `modules/semantic_planner.py`, `src/App.jsx`, `src/components/{AICoPilot,ResultPanel}.jsx`, `tests/test_golden_agent_eval.py`, `tests/test_model_integration.py`, `tests/ui_components.test.js`, and aligned unit/integration suites.
  - Action: Removed `qwen2.5:3b-instruct`, migrated `OLLAMA_MODELS=D:\ollama-models`, verified SHA-256 & registered official `qwen2.5:7b-instruct` (`3d2684e28682`, `4.7 GB`) via IPv4 download + `ollama create` (`C:` `6.8 GB` free, `D:` `67.65 GB` free), upgraded codebase/UI defaults to `qwen2.5:7b-instruct`, added `allow_cloud_llm` policy + `/api/models/{active,ping}` fail-closed Air-Gap/SSRF guards + unconditional outbound secret/PII scrubbing, and wired reachable `Models` -> `Cloud / Remote Qwen` UI switcher & `Cloud LLM (PII-Redacted)` toggle.
  - Verify: Post-edit 17-suite pytest (`281 passed, 0 failed`), `test_centralized_agent_config_invariants` (`1 passed`), live `qwen2.5:7b-instruct` React Agent pytest (`1 passed`, `150.26s`), live `qwen2.5:7b-instruct` `d\projects` & SQL/Python E2E (`2/2 SUCCEEDED`, `176.92s` & `139.06s`), 7 Node JS/MJS suites (`26 passed`), `npx oxlint` (`0 errors`), `npm run build` (`2404 modules`, `1.65s`), `py_compile` & `git diff --check` exit code `0`.

## Planned Phase 31 — Scalable Outputs, File Understanding & Honest Access Modes

- [x] **Task 24A: Central Read/Write Approval Semantics & File-Content Grounding**
  - Ask for approval pauses for read/list/search/system inspection as well as mutations; Approve for me and Full access follow the locked policy matrix; all direct routes share the same execution gate.
  - File-content intent must perform a bounded content read and return grounded output even when the compact model response is empty.
  - Verify: final independent review PASS; combined `.venv` access/content/capability suite `154 passed`; production `py_compile` and scoped `git diff --check` clean.
- [ ] **Task 24B: Native Large-Artifact Actions & Descriptor Contracts**
  - Replace multi-GB inline payloads and renderer Blob downloads with bounded descriptors and validated native Open/Reveal/Save Copy flows.
- [ ] **Task 24C: Million-Row Windowed Grid & Run Canvas Controls**
  - Use typed DuckDB-backed windows, frontend virtualization, stale-request cancellation, and stable-ID pin/filter state.
- [ ] **Task 24D: First-Class Mermaid, Geo, and Scientific 3D**
  - Render all three offline with strict declarative contracts, resource limits, and safe fallbacks.
- [ ] **Task 24E: Independent Adversarial Verification**
  - Prove policy bypass resistance, bounded memory/DOM/GPU behavior, large-file atomicity, and hostile renderer safety.
