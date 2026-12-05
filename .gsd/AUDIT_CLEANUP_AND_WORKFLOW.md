# DataPilot OS — Codebase Cleanup & Industry Workflow Audit Report

**Audit Target:** DataPilot OS Codebase  
**Auditor:** GSD Researcher  
**References:**
- `C:\Users\Mr\Desktop\Data Scientist ka Complete Kaam Video Early-Exit Investigation.pdf`
- `C:\Users\Mr\Desktop\# Complete industry workflow YouTub.txt`
- Full Codebase Scan: `backend/`, `modules/`, `src/`, `templates/`, `training/`, `docs/`, `scratch/`

---

## 1. Dead, Unused, Legacy Files & Duplicate Components

### A. Dead / Quarantined Python Backend Code
1. `backend/api/legacy.py`: 3,518 lines of unmounted code containing unsafe duckdb f-strings and arbitrary code execution. Compiled bytecode still sits in `backend/api/__pycache__/legacy.*.pyc`. Multiple clones exist in `training/artifacts/`.
2. `backend/persistence/workflow_store_legacy.py`: 167 lines of dead code. Completely unimported anywhere in the codebase.
3. `modules/execution_engine.py`: 479 lines of subprocess code runner (`execute_code_subprocess`). Quarantined in Phase 0; endpoint `/api/execution` returns 410.

### B. Unreferenced / Dead Modules in `modules/` (17 candidate files)
- `modules/context_builder.py` (63 lines): 0 references anywhere.
- `modules/dataset_intelligence.py` (247 lines): 0 references anywhere.
- `modules/domain_packs.py` (309 lines): 0 references anywhere.
- `modules/knowledge_engine.py` (313 lines): 0 references anywhere.
- `modules/nlp_genai.py` (233 lines): 0 references anywhere.
- `modules/query_repair.py` (102 lines): 0 references anywhere.
- `modules/schema_analyzer.py` (85 lines): 0 references anywhere.
- `modules/security_cache.py` (176 lines): 0 references anywhere.
- `modules/validation_engine.py` (169 lines): 0 references anywhere.
- `modules/result_validator.py` (12 lines): 12-line stub only imported by dead `workflow_store_legacy.py`.
- `modules/report_generator.py` (70 lines): Superseded by `backend/reporting/report_generator.py`.
- `modules/ml_engine.py` (184 lines): Superseded by `backend/dataset_engine/ml_engine.py`.
- `modules/auto_eda.py` (140 lines): Superseded by `backend/dataset_engine/eda_engine.py`.
- `modules/auto_insights.py` (163 lines): Superseded by `backend/investigation/report_synthesizer.py`.
- `modules/data_engineering.py` (232 lines): Superseded by `backend/api/operations.py`.
- `modules/forecasting.py` (472 lines): Superseded by `backend/ds_engine/timeseries_engine.py`.
- `modules/execution_plan_compiler.py` (101 lines): Only in 2 obsolete tests.

### C. Dead Legacy Templates
- Entire `templates/` folder (13 `.j2` Jinja2 files, 712 lines total):
  - `cleaning.j2`, `correlation_heatmap.j2`, `data_profiling.j2`, `distribution_hist.j2`, `eda_dashboard.j2`, `encoding_scaling.j2`, `forecast.j2`, `kmeans_elbow.j2`, `ml_training.j2`, `outlier_boxplot.j2`, `pca.j2`, `scatter_plot.j2`, `top_n_bar.j2`.
  - **Status:** Exactly 0 references across the codebase. Candidate for complete deletion.

### D. Dead & Obsolete Frontend Components
- `src/components/ReportView.jsx` (213 lines): Imported in `App.jsx` line 31, but **never rendered** anywhere. Superseded by `ReportingStudio.jsx`.
- `src/components/TerminalHUD.jsx` (537 lines): Execution hardcoded disabled; tab removed from `App.jsx`; dead JSX in `App.jsx`.
- `src/components/ProductionPanel.jsx` (160 lines): Tab removed from `App.jsx`; backend execute disabled by default.

### E. Overlapping / Colliding API Routers
- `backend/api/governance.py` vs `backend/api/governance_routes.py`:
  Both mount `/api/governance` and both define `GET /api/governance/audit`. `governance.py` shadows `governance_routes.py`.
- `backend/api/workflows.py` vs `backend/api/workflow_routes.py`:
  Both mount `/api/workflows`. Need unified router or distinct subpaths.

### F. Massive Storage Bloat
- `training/artifacts/` (**1.51 GB**): 18 duplicate unzipped repos and matching `.zip` files.
- `scratch/` (**387 MB**): Large debug trace JSON files (102 MB, 59 MB, 48 MB, etc.).
- Root clutter: 10 loose `INVESTIGATION_REPORT_*.md` files, `run_electron.log`, `test_run_phase13.log`.

---

## 2. Working vs Missing: Industry Data Science Workflow Alignment

| Workflow Stage | Working in DataPilot OS | Missing / Gap in DataPilot OS |
|---|---|---|
| **1. Data Ingestion & Zero-Copy** | • Magic byte sniffing (Parquet, SQLite, OLE xls, PKzip xlsx, UTF-8/16 BOMs)<br>• Binary file rejection (PE, ELF, PDF, images, archives)<br>• SHA-256 fingerprinting<br>• In-place zero-copy DuckDB views (`read_csv_auto`, `read_parquet`)<br>• Recursive folder scanning (`FolderScanner`) | • Chunked streaming for massive multi-GB JSONL event logs. |
| **2. Schema Grounding & Semantic Inference** | • Advanced 10-type semantic inference (`SemanticTypeInference`)<br>• Token-boundary regex avoiding substring false-positives<br>• Natural language schema grounding in `dataset_grounding.py` | • Ingesting external documentation / data dictionaries (`field_mapping.yaml`, `data_dictionary.md`) to guide grounding. |
| **3. Profiling, Quality Audit & Imputation** | • ColumnProfile with nulls, uniqueness, min/max/mean/median/std<br>• Outlier detection via IQR<br>• Cleaning operators (mean, median, mode, constant, drop nulls, IQR clipping)<br>• IterativeImputer (MICE) comparison<br>• PII scanning and vault tokenization | • **MCAR / MAR / MNAR Missingness Diagnosis**<br>• **Group-Stratified Imputation** (by cohort/category)<br>• **Missingness Indicator Flags** (`col_is_missing`)<br>• Time-series gap interpolation (forward/backward fill, linear). |
| **4. EDA, Statistical Distributions, Outliers** | • Descriptive statistics, skewness, kurtosis, correlation matrices<br>• Welch's t-test, Mann-Whitney U, One-Way ANOVA, Chi-Square test of independence<br>• Outlier clipping and Plotly visualization | • **Survival Analysis (Kaplan-Meier, hazard rate, log-rank test)** for censored duration/early-exit analysis (currently disclaimed in `report_generator.py`)<br>• **Simpson's Paradox & Confounder Adjustment**<br>• **Dose-Response Curve modeling**<br>• **A/B Experiment Sample Ratio Mismatch (SRM) Check**. |
| **5. SQL & Multi-File Tabular Reconciliation** | • Embedded DuckDB SQL engine with join planning and cardinality validation<br>• `CustomerFolderReconciler`: Levenshtein header matching, supertype resolution, consolidated Parquet output<br>• Cross-file drift detection (volume, metric drift, schema evolution) | • **Sessionization & Playback State Machine Reconstruction** (reconstructing sessions from raw event telemetry: PLAY, PAUSE, BUFFER, SEEK, EXIT). |
| **6. ML Leaderboards, Explainability & Go/No-Go Gate** | • Supervised AutoML across 5 algorithms with CV leaderboards<br>• Target leakage detector<br>• Tree & permutation feature importance<br>• Threshold optimization with FP/FN cost matrix and ECE calibration curves<br>• Deterministic ML Go/No-Go Gate (`evaluate_ml_gate` in `gates.py`) | • **Automated Heuristic Baseline Comparison** (proving ML beats simple 1-line SQL heuristic)<br>• **SHAP summary plots** (TreeSHAP / KernelSHAP)<br>• **Standardized Model Card Generation** (Markdown/HTML). |
| **7. Cryptographic Receipts & Executive Reporting** | • Tamper-evident execution receipts (`.receipt.json`) with HMAC-SHA256 signatures<br>• Standalone offline HTML audit receipts<br>• Immutable provenance store with before/after state snapshots<br>• `ExecutiveReportSynthesizer` generating executive HTML audit reports<br>• Receipts modal and reporting studio in UI | • Headless PDF Report Export pipeline<br>• Jupyter Notebook Reproducibility Package (`.ipynb` generation). |
