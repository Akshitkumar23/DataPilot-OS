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
