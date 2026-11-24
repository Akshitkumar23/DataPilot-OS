# DATAPILOT OS — COMPLETE AUTONOMOUS DATA SCIENTIST ROADMAP & REFACTORING PLAN

**Date:** 2026-11-24  
**Architect:** Principal Software Architect & Lead Autonomous Systems Engineer  
**Reference Case Studies:** 
- `C:\Users\Mr\Desktop\Data Scientist ka Complete Kaam Video Early-Exit Investigation.pdf`
- `C:\Users\Mr\Desktop\# Complete industry workflow YouTub.txt`
- `C:\Users\Mr\Desktop\workflow.txt`

---

## 1. Executive Summary & Current Position

### 1.1 Where Are We Right Now?
DataPilot OS is currently at **Phase 18 (Generic Data-Science Investigation Lifecycle Engine)** in the active remediation and closure stage.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                  CURRENT MATURITY MAP                                  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ [x] Phase 0:  Critical Defect Remediation (No mock PII, real HMAC receipts, no fallback)│
│ [x] Phase 16: Unified Plan / Act Execution Contract in Home Copilot                    │
│ [x] Phase 17: Durable Task Spine (SQLite store, in-place path grants, approval binding)│
│ [►] Phase 18: 14-Stage Reversible DS Investigation Engine (Final Wiring & Closure)     │
│ [ ] Phase 19: Safe Autonomous Workspace Execution & Artifact Generation                │
│ [ ] Phase 20: Lean UI & Backend Consolidation (Delete 7,800+ lines of dead code)       │
│ [ ] Phase 21: Local OS & Desktop Application Action Broker                             │
│ [ ] Phase 22: Unseen Adversarial Cross-Industry Benchmark                              │
│ [ ] Phase 23: Evaluation-Driven Local LLM Fine-Tuning Gate                             │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Ground-Truth Verification of Previous Work
- **Phase 16 (Plan/Act):** Implemented in `backend/api/chat.py` and `src/components/AICoPilot.jsx`. Plan mode is strictly non-mutating; Act mode requires confirmed plan approval. (45 tests passed).
- **Phase 17 (Durable Runtime):** SQLite investigation store in `backend/persistence/investigation_store.py` manages tasks, versions, source grants, and cryptographic approvals. Local paths are read in-place without hidden copy or upload. (153 tests passed).
- **Phase 18 Status:** Contracts (`contracts.py`), adapters (`engine_adapters.py`), and persistence (`investigation_store.py`) are implemented. 88 Phase-18 unit and adversarial tests pass. Codex paused during the review remediation of 4 production wiring gaps:
  1. State machine was writing raw snapshots rather than atomic transitions (`commit_investigation_transition`).
  2. Gate evidence payloads were not hash-verified and retrievable on restart (`record_evidence_artifact`).
  3. Mid-investigation pause states risked lost context on server restart.
  4. Final artifact stored only a hash, not the retrievable payload.

---

## 2. The 14-Stage Generic Data Scientist Engine (Zero-Hardcoding)

The reference PDF (`YouTube Video Engagement & Early Exit Investigation`) documents a 15-day senior data scientist workflow. **Under no circumstances will YouTube-specific columns (`watch_time`, `exit_timestamp`, `video_id`) or thresholds be hardcoded.**

The workflow translates into a **14-stage reversible state machine**:

```text
 1. Decision Contract        -> Understand business problem, decision constraints & allowed actions
 2. Authorization/Discovery  -> In-place local scan of granted folder/database (NO upload)
 3. Schema & Semantics       -> Detect physical types, entity IDs, timestamps, categories & keys
 4. Measurement Audit        -> Null analysis, distributions, cardinality, drift, collection bias
 5. Data Quality Gate        -> Reject garbage, referential integrity check, missing value diagnostics
 6. Reversible Prep          -> Deduplication, type casting, outlier isolation, merge & join contracts
 7. Entity/Journey Mapping   -> Funnels, sessions, cohort timelines, event sequences, leakage cutoffs
 8. Metric Contract          -> Exact business formula, numerator/denominator, time windows
 9. Descriptive Baseline     -> Segmentation, cohort comparison, variance, visual distributions
10. Statistical Root Cause   -> Hypothesis testing (t-test, ANOVA, Chi-Square), confounder control
11. ML Feasibility Gate      -> OPTIONAL: Is ML needed? Leakage checks, split strategy, feature importance
12. Causal / A/B Gate        -> OPTIONAL: Power analysis, MDE, Sample Ratio Mismatch, counterfactuals
13. Decision Package         -> Actionable recommendations, ROI/impact estimation, executive report
14. Reproducibility Receipt  -> HMAC-SHA256 cryptographically signed receipt, environment snapshot
```

**Reversible Transitions:** If Phase 7 reveals data leakage, the engine transitions back to Phase 5. If Phase 8 has an ambiguous metric denominator, it pauses in `needs_review` and prompts the user in Home Copilot.

---

## 3. Codex-Like Desktop Autonomy: In-Place Path Access & Zero Uploads

### 3.1 The "In-Place Path Access" Invariant
Users must **never** be forced to click "Open File" and wait for a browser upload to copy gigabytes of data into a temporary web folder.
1. In Home Copilot (`AICoPilot.jsx`), the user types a goal and provides a path:
   > *"Analyze churn in C:\Users\Mr\Desktop\company_data\ and generate a management report"*
2. The backend `source_grants` module validates path containment and issues a scoped read grant.
3. The analytical engine (DuckDB / Polars / Pandas) reads the file directly from its local disk location.
4. Outputs (reports, CSVs, charts) are written to a user-approved output directory (`workspace/output/`).

### 3.2 Plan Mode vs. Act Mode
- **Plan Mode:**
  - Inspects file schemas, profiles row counts, detects data issues.
  - Generates the 14-stage investigation DAG and presents it in Copilot chat.
  - Lists: Target Files, Identified Steps, Hypotheses to Test, Approvals Required.
  - **Zero data mutation, zero file deletion, zero arbitrary script execution.**
- **Act Mode:**
  - Runs the approved plan version step-by-step.
  - Shows real-time progress, intermediate charts, and statistical findings in the HUD.
  - Halts at sensitive boundaries (deletions, file writes, external API calls) for explicit confirmation.
  - Emits verifiable execution receipts upon completion.

---

## 4. Lean UI & Backend Consolidation: What to Delete

DataPilot OS currently suffers from "studio sprawl" — 10+ visual studio tabs that duplicate functionality and create maintenance debt. Like Codex or Cursor, DataPilot's power lies in a **single, intelligent Copilot workstation backed by a powerful headless analytical kernel.**

### 4.1 Dead / Unrendered Frontend Files to Delete (~4,300 Lines)
These components are not rendered in `App.jsx` or are obsolete legacy tabs:

| Component | Lines | Reason for Deletion |
| :--- | :---: | :--- |
| `src/components/AgentStudio.jsx` | ~1,200 | Dead standalone agent tab. Replaced by Home Copilot. |
| `src/components/WorkflowsStudio.jsx` | ~800 | Dead workflow builder. Replaced by dynamic Plan/Act DAGs. |
| `src/components/GovernancePanel.jsx` | ~600 | Dead standalone panel. PII scanning runs natively in backend/chat. |
| `src/components/DataGrid.jsx` | ~300 | Unreferenced duplicate grid component. |
| `src/components/Header.jsx` | ~80 | Legacy header replaced by `TitleBar.jsx`. |
| `src/components/ObjectExplorer.jsx` | ~250 | Dead left-hand explorer. Replaced by `Sidebar.jsx`. |
| `src/components/PropertiesPanel.jsx` | ~180 | Dead right-hand properties sidebar. |
| **Total Frontend Deletions** | **~3,410** | **Massive reduction in bundle size and UI complexity.** |

### 4.2 Legacy Backend Files to Delete (~3,500 Lines)
| Backend File | Lines | Reason for Deletion |
| :--- | :---: | :--- |
| `backend/api/legacy.py` | ~3,500 | Deprecated v1 API endpoints replaced by `/api/chat` and `/api/agent`. |
| `backend/api/intent.py` | ~220 | Dead endpoint returning HTTP 410. |
| `backend/api/execution.py` | ~180 | Obsolete synchronous execution router. |
| `modules/template_engine.py` | ~300 | Hardcoded analytical templates (conflicts with dynamic planning). |
| **Total Backend Deletions** | **~4,200** | **Removes attack surface and dead legacy code.** |

### 4.3 The Streamlined Workstation UI
Keep ONLY 4 tightly integrated UI elements:
1. **Home Copilot (`AICoPilot.jsx`)**: The unified conversation, plan review, approval broker, and execution feed.
2. **Result & Artifact Viewer (`ResultPanel.jsx` / `DataPreview.jsx`)**: Clean preview of generated charts, summary tables, and markdown reports.
3. **Activity & Memory HUD (`TerminalHUD.jsx` / `StatusBar.jsx`)**: Live memory, token metrics, and active task status.
4. **Window Shell (`TitleBar.jsx`)**: Clean desktop frame.

---

## 5. Local LLM Fine-Tuning Strategy (Phase 23)

### Why We Do NOT Fine-Tune Yet:
Fine-tuning an LLM before the underlying deterministic architecture (tools, state machine, sandbox, receipts) is finished is a critical mistake:
1. It bakes current architectural bugs and hallucinations directly into model weights.
2. It makes debugging impossible because code bugs masquerade as model errors.

### The Correct Fine-Tuning Roadmap:
1. **Engine First (Phases 18–21):** The deterministic Python kernel must execute perfectly via standard structured tool calling (Ollama / Qwen / Llama 3).
2. **Trace Collection (Phase 22):** Run 100+ complete, real-world data science investigations across varied datasets (e-commerce churn, healthcare trials, fraud detection, server logs). Record every successful step: `(User Query, Schema Context) -> (Accurate Plan DAG, Tool Calls, Hypotheses)`.
3. **LoRA Fine-Tuning (Phase 23):** Fine-tune a local 8B or 14B model (e.g., `Qwen2.5-Coder-14B` or `Llama-3.1-8B-Instruct`) using Axolotl/Unsloth on these curated, verified traces.
4. **Outcome:** The local model gains senior data scientist reasoning capabilities: generating high-quality hypotheses, choosing correct statistical tests, and avoiding rookie mistakes without needing cloud APIs.

---

## 6. Immediate Next Steps & Execution Order

1. **Step 1: Close Phase 18**
   - Wire `commit_investigation_transition` and `record_evidence_artifact` into `backend/investigation/orchestrator.py`.
   - Run adversarial lifecycle suite and verify 100% pass.
2. **Step 2: Execute Phase 20 (Dead Code Purge)**
   - Remove candidate dead UI components (`AgentStudio`, `WorkflowsStudio`, etc.) and backend routes.
   - Verify `npm run build` passes with zero errors and test suite passes.
3. **Step 3: Execute Phase 19 (Autonomous In-Place Workspace Execution)**
   - Wire local path detection directly into Home Copilot.
   - Connect the 14-stage lifecycle to automatic report and chart export.
