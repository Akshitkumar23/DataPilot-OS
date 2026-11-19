# DataPilot OS — Production Roadmap

## Milestone Overview
Transforming DataPilot OS from a single-machine desktop prototype into a startup-ready, enterprise-grade Sovereign Data Science Operating System.

---

## Phase Breakdown

### Phase 1–7: Completed Baselines (Verified in FINAL_DATAPILOT_AUDIT.md)
- [x] Phase 1: Core Shell & Connect Ingestion (CSV, Excel, Parquet, SQLite)
- [x] Phase 2: Data Grid & Virtualized Exploration
- [x] Phase 3: Governed Cleaning & Data Transformations
- [x] Phase 4: EDA, Bessel Corrections & Skewness Profiling
- [x] Phase 5: Supervised ML Studio with Leakage Guards
- [x] Phase 6: Unsupervised Studio (K-Means, PCA) & Time Series Diagnostics (ADF/KPSS)
- [x] Phase 7: DuckDB SQL Studio & Analytical HTML Reports

---

### Phase 8: Verifiable Execution Receipts & Provenance Engine
- **Objective:** Build an immutable audit receipt system that cryptographic fingerprints inputs, models, schemas, code, and outputs into a verifiable `.receipt.json` and printable badge.
- **Deliverables:** `backend/ds_engine/execution_receipt.py`, API endpoints, and export handlers.

### Phase 9: Enterprise Data Governance & Automated PII Sanitization
- **Objective:** Protect sensitive BFSI/Healthcare data by automatically scanning, masking, and tokenizing PII (credit cards, PAN, Aadhaar, SSN, emails, phones) before LLM intent parsing or report exports.
- **Deliverables:** `backend/governance/pii_sanitizer.py`, governance vault, test suite.

### Phase 10: Out-of-Core Big Data Engine & DuckDB Streaming Projection
- **Objective:** Eliminate single-RAM chokepoints (`MemoryError`) on 5GB–50GB datasets through chunked Parquet streaming and DuckDB zero-copy projections.
- **Deliverables:** `backend/ds_engine/streaming_engine.py`, memory pressure monitor.

### Phase 11: Air-Gapped Node Licensing & Private Server Daemon
- **Objective:** Implement an enterprise offline licensing engine (machine fingerprinting, HMAC-SHA256 signature verification, tier enforcement) and headless multi-client private server daemon mode.
- **Deliverables:** `backend/licensing/node_license.py`, `backend/server_daemon.py`, CLI commands.

### Phase 12: Unified Multi-Model Gateway & Dynamic Provider Adapters
- **Objective:** Decouple intent parsing from Ollama hardcoding by supporting local Ollama, embedded llama.cpp / GGUF server, and BYOK cloud endpoints (OpenAI/Anthropic) with strict zero-silent-fallback guarantees.
- **Deliverables:** `backend/intelligence/model_gateway.py`, provider configurations, health checkers.

### Phase 13: 10x Hero Workflow — Customer Folder Auto-Reconciler
- **Objective:** Build the killer business workflow: automated ingestion, schema alignment, anomaly detection, and consolidated reporting across multi-file directories.
- **Deliverables:** `backend/workflows/folder_reconciler.py`, API routes, workflow runner.

### Phase 14: Clean Dark Workstation UI Polish & Workflow Hub
- **Objective:** Integrate all enterprise features into a clean, modern workstation UI (Lucide icons, Execution Receipts modal, PII Governance Shield, Folder Reconciler tab, zero "ghichpich").
- **Deliverables:** `src/components/WorkflowsStudio.jsx`, `src/components/ReceiptsModal.jsx`, `src/components/GovernancePanel.jsx`, updated Header/HUD.

### Phase 15: Adversarial Real-World Verification & Black-Box Test Suite
- **Objective:** Verify the complete system against hostile scenarios (chaos inputs, boundary extremes, concurrency races, license tampering, memory pressure) with empirical proof.
- **Deliverables:** `tests/test_enterprise_readiness.py`, `tests/test_adversarial_workflows.py`, full audit report.

### Phase 16: Unified Plan/Act Investigation Workflow
- [x] Add one canonical Plan/Act contract to the LLM-assisted chat and deterministic execution stack.
- [x] Keep the Home Copilot UI and add only a compact accessible mode selector.
- [x] Prove the safety boundary with adversarial API and real-browser acceptance tests.
