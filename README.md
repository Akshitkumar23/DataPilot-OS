# DataPilot OS

**An AI-Native Data Science & Engineering Operating System** — combining an autonomous ReAct Copilot, deterministic DuckDB/Pandas/Scikit-Learn execution, enterprise HITL security, and flexible Local (`Ollama`) or Remote (`vLLM` / OpenAI-Compatible / Anthropic) LLM support.

![Stack](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Electron%2041-2563eb)
![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2B%20DuckDB-059669)
![AI](https://img.shields.io/badge/Agent-Autonomous%20ReAct-7c3aed)
![License](https://img.shields.io/badge/License-MIT-slate)

---

## System Architecture

```mermaid
flowchart TB
    UI["Desktop UI (React 19 + Electron 41)<br/>DataScienceStudio · SqlStudio · AICoPilot · ReportingStudio"]
    API["FastAPI Runtime (:8011)<br/>/api/chat/stream (SSE) · /api/datasets · /api/models"]

    subgraph Agent["Autonomous ReAct Agent (CopilotReActAgent)"]
        Ctx["Context Assembly<br/>System Rules + Skills + Env + Rolling Compaction"]
        Tools["On-Demand Tool Discovery<br/>19 Core Tools + Dynamic discover_tools (58 total)"]
        Loop["Native ReAct Loop<br/>Direct LLM Reasoning & Tool Calling"]
    end

    subgraph LLM["ModelGateway (Provider-Agnostic)"]
        Ollama["Local Ollama<br/>(Offline / Privacy-First)"]
        VLLM["Remote vLLM / OpenAI-Compatible<br/>(e.g. Kaggle Qwen3-8B)"]
        Cloud["Cloud BYOK<br/>(OpenAI / Anthropic)"]
    end

    subgraph Exec["Governed Local Execution & Security"]
        DS["DS & SQL Engine<br/>DuckDB · Pandas · SciPy · Scikit-Learn · Plotly"]
        WS["Workspace & OS Tools<br/>Path Containment · AST Sandbox · Tree-Kill"]
        Guard["Trust Boundaries<br/>Plan/Act Approvals · PII Redaction · Receipts"]
    end

    UI <-->|SSE Stream / REST| API
    API --> Ctx --> Tools --> Loop
    Loop <-->|HTTPS / Local HTTP| LLM
    Loop <-->|Tool Calls & Observations| Exec
```

---

## How the Copilot ReAct Flow Works

```mermaid
sequenceDiagram
    participant U as Chatbox UI
    participant R as FastAPI + CopilotReActAgent
    participant M as LLM (Qwen3-8B / Ollama / Cloud)
    participant T as Local Tools & DuckDB

    U->>R: POST /api/chat/stream (raw query)
    R->>R: Assemble System Rules + Env + History + 19 Core Tools
    R->>M: Send context + tool schemas
    alt Simple / Conversational Query
        M-->>R: Direct natural reply (0 tools)
        R-->>U: Stream SSE tokens
    else Data / File / Engineering Task
        M-->>R: Structured tool_call (e.g. profile_dataset / read_file)
        R->>T: Validate (Plan/Act policy, path containment, sandbox) & execute
        T-->>R: Real bounded observation or error (e.g. IS_A_DIRECTORY)
        R->>M: Feed observation back (load extra tools via discover_tools if needed)
        M-->>R: Final grounded response
        R-->>U: Stream tokens + interactive charts/tables + save thread
    end
```

---

## Core Capabilities

| Domain | What DataPilot OS Does |
| :--- | :--- |
| **Relational SQL & Storage** | Embedded **DuckDB** zero-copy queries on CSV/Parquet, multi-table joins, schema introspection, fail-closed SQL validator. |
| **Data Cleaning & EDA** | Automated dataset profiling, missingness diagnosis, null imputation, filtering/sorting, group aggregations, pivot tables, interactive **Plotly** charts. |
| **Statistics & ML** | Hypothesis tests (t-test, ANOVA, Chi-Square), correlation/PCA, **AutoML** training & prediction, time-series forecasting, target-leakage checks. |
| **Workspace & OS Agent** | Bounded file/document reading (`.txt`, `.py`, `.md`, `.pdf`, `.xlsx`, `.docx`, `.parquet`), directory search, atomic file edits, sandboxed Python (`run_python`), subprocesses with tree-kill. |
| **On-Demand Tool Discovery** | Preloads **19 essential core tools** (~1.8K tokens) on Turn 1 and dynamically loads specialized ML/Stats/PII/Git/MCP schemas via `discover_tools`. |
| **Multi-Provider LLM** | Switch seamlessly between **Local Ollama**, **Remote vLLM** (including Kaggle 2× T4 setup in `inference_server/`), **OpenAI-compatible**, and **Anthropic**. |

---

## Security & Trust Boundaries

- **Path Containment & Explicit Deny:** Resolves real paths against authorized workspace/drive roots; blocks `.git`, `.venv`, `node_modules`, `.env`, and traversal attempts.
- **Plan / Act Approval Gates:** Destructive actions (`delete_file`, mutations in Plan mode) pause for explicit server-bound user approval.
- **Sandboxed Execution:** Read-only SQL validation (`_FORBIDDEN_SQL_RE`), AST-validated `run_python`, SSRF outbound URL guard, and ZIP-bomb container limits.
- **PII & Secret Redaction:** Scrubs tokens, credentials, and sensitive patterns before sending context to external LLMs.
- **Zero-Hallucination Grounding:** Raw datasets stay local in DuckDB/Pandas; the LLM only sees schemas and bounded tool outputs.

---

## Quick Start

### 1. Run Desktop App (Windows / macOS / Linux)
```powershell
# Windows (starts FastAPI backend + Electron UI)
.\DataPilot-OS.bat
```
```bash
# Linux / macOS
./DataPilot-OS.sh
```

### 2. Development Mode
```powershell
# Backend
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8011

# Frontend (separate terminal)
npm run dev
```

### 3. Configure LLM Provider
Open **Settings → Models** in DataPilot OS:
- **Local (Offline):** Select **Local Ollama** (e.g., `qwen2.5:7b-instruct` or `qwen3:8b`).
- **Remote / Kaggle GPU (`vLLM`):** Select **OpenAI-Compatible**, set Base URL to `https://<your-tunnel>/v1`, Model ID, and API Key. See [`inference_server/README.md`](inference_server/README.md) for standalone server setup.

### 4. Run Tests
```powershell
.\.venv\Scripts\pytest.exe tests/test_copilot_agent.py tests/test_multidrive_path_recovery.py tests/test_copilot_modes_and_approvals.py -v
```
