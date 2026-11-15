# DataPilot OS — Enterprise Startup-Ready Specification

**Status:** FINALIZED  
**Version:** 2.0.0-ENTERPRISE  
**Date:** 2026-11-15  
**Architect:** Principal Systems Architect & VC Technical Partner  
**Target Architecture:** Offline-First, Air-Gapped, Deterministic Data Science Operating System

---

## 1. Executive Summary & Vision

DataPilot OS transforms any local data workspace into a verifiable, deterministic analytical workflow. It physically decouples **probabilistic semantic planning** (handled by local LLMs like Ollama or llama.cpp) from **deterministic mathematical execution** (handled by an embedded Python/DuckDB kernel with Bessel-corrected statistics, scikit-learn pipelines, and cryptographic provenance).

To close the critical market gaps identified in the VC Analysis and ensure enterprise production-readiness, DataPilot OS expands beyond single-file desktop exploration into a complete sovereign data science workstation and private server appliance.

---

## 2. Core Architectural Pillars & Gaps Closed

### Pillar 1: Verifiable Execution Receipts & Provenance (`backend/ds_engine/execution_receipt.py`)
- **Problem Solved:** LLMs hallucinate numbers and charts; business users cannot verify if calculations were done correctly.
- **Specification:**
  - Generates a signed, immutable **DataPilot Execution Receipt** (`.receipt.json` + printable HTML badge) for every completed task.
  - Captures: SHA-256 of all input files, runtime schema snapshots, semantic plan AST, exact executed SQL/Python code, statistical validation check results (Bessel $ddof=1$, Tukey fences, leak guard metrics), prompt & model IDs, and SHA-256 of output artifacts.

### Pillar 2: Enterprise Data Governance & PII Sanitizer (`backend/governance/pii_sanitizer.py`)
- **Problem Solved:** Regulated industries (BFSI, Healthcare) cannot allow raw customer identifiers (PAN, Aadhaar, SSN, Credit Cards, Emails, Phones) to leak into model prompts or unencrypted exports.
- **Specification:**
  - High-throughput regex & algorithmic pattern scanner (Luhn algorithm for credit cards, format checks for Aadhaar/PAN/SSN).
  - Reversible pseudonymization token vault: raw PII is mapped to cryptographic tokens (`PII_EMAIL_001`, `PII_PAN_002`) before text hits any LLM prompt.
  - De-tokenization filter when presenting verified final reports strictly to authorized local operators.

### Pillar 3: Out-of-Core Big Data Engine & Memory Guard (`backend/ds_engine/streaming_engine.py`)
- **Problem Solved:** `pandas` chokes and raises `MemoryError` when loading datasets larger than available RAM (5GB–50GB).
- **Specification:**
  - Streaming execution layer combining DuckDB zero-copy Parquet queries with chunked iterator processing.
  - Memory-pressure monitor: triggers out-of-core disk spilling when dataset size exceeds 40% of physical system RAM.
  - Projection pushdown: only loads requested columns during exploratory analysis.

### Pillar 4: Air-Gapped Node Licensing & Private Server Daemon (`backend/licensing/node_license.py`)
- **Problem Solved:** The "lifetime free / no subscription" trap destroys software startups (no funds for updates), while cloud metering violates air-gapped security.
- **Specification:**
  - Offline Hardware Fingerprint: Combines CPU ID, motherboard UUID, and MAC address into a hardware hash.
  - Air-Gapped Node License: Encrypted HMAC-SHA256 license token containing customer ID, server node ID, max concurrent workers, expiration date, and enterprise tier.
  - 100% offline cryptographic signature verification—zero phone-home network telemetry.
  - Multi-client headless daemon: FastAPI server running on private server IP, serving local browser clients over company intranet.

### Pillar 5: Multi-Model Gateway & Pluggable Providers (`backend/intelligence/model_gateway.py`)
- **Problem Solved:** Hardcoding to Ollama makes the tool fragile; users need local llama.cpp or optional cloud BYOK (OpenAI, Anthropic).
- **Specification:**
  - Unified adapter interface with strict typed contracts (`SemanticIntent`).
  - Supported backends: `ollama` (default local), `llama_cpp` (embedded GGUF server), `openai_compatible` (local vLLM/TGI or cloud BYOK), `anthropic` (BYOK).
  - **Zero Silent Fallback Rule:** If the configured model fails or is unreachable, the system fails loudly with an explicit error explaining the failure. Never silently replace models or fabricate responses.

### Pillar 6: The 10x Hero Workflow — Customer Folder Batch Reconciler (`backend/workflows/folder_reconciler.py`)
- **Problem Solved:** Analysts waste 6+ hours/week manually opening, cleaning, aligning, and merging multi-month Excel/CSV files.
- **Specification:**
  - Ingests an entire directory of mixed CSV/Excel/Parquet files.
  - Schema alignment engine: identifies column synonym mismatches (e.g. `cust_id` vs `customer_number`), discovers type divergences, handles missing monthly fields.
  - Automated anomaly & drift detector across sequential periods.
  - One-click consolidated report synthesizer with an integrated Execution Receipt.

### Pillar 7: High-End Workstation UI ("Zero Ghichpich") (`src/components/`)
- **Problem Solved:** Cluttered, confusing, AI-hype interfaces that overwhelm business users.
- **Specification:**
  - Dark workstation aesthetic (`#090d16` canvas, `#0f172a` containers, `#1e293b` borders, high-contrast `#f8fafc` text).
  - Clean Lucide icons, streamlined tab navigation (Home, Connect, Data Grid, Clean & Transform, EDA & Stats, ML Studio, Time Series, SQL, Workflows, Governance).
  - Real-time Execution HUD with clear status indicators: Engine Status, Model Provider, Node License Validity, Memory Pressure.

---

## 3. Strict Non-Functional Requirements & Anti-Patterns

1. **Zero Hardcoded Logic:** No hardcoded dataset names, columns, or dummy metric stubs.
2. **Zero Silent Fallback:** Fail loudly with structured error objects on invalid data, ambiguous queries, or engine errors.
3. **Deterministic Math:** LLMs never calculate statistics, run regressions, or generate charts directly. All math is executed by verified Python/DuckDB code.
4. **Offline Isolation:** Full functionality operates in a 100% air-gapped environment with no internet access.
5. **Adversarial Robustness:** Tested against hostile inputs (nulls, SQL injection payloads, malformed JSON, out-of-bounds numbers, extreme scale).
