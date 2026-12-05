# Phase 24 Research: Codebase Hygiene, Legacy Purge & Complete Industry Workflow Alignment

## Executive Summary
This audit cross-references the current **DataPilot OS** implementation against:
1. Dead, unused, legacy files, obsolete endpoints, and duplicate components.
2. The complete Data Scientist industry workflow documented in:
   - `C:\Users\Mr\Desktop\Data Scientist ka Complete Kaam Video Early-Exit Investigation.pdf`
   - `C:\Users\Mr\Desktop\# Complete industry workflow YouTub.txt`

---

## Part 1: Dead, Unused, Legacy Files & Component Inventory

### 1.1 Quarantined & Dead Code Execution Architecture
| File | Size / Lines | Status | Justification / Finding |
|---|---|---|---|
| `backend/api/legacy.py` | 3,518 lines (cached in `__pycache__` & `training/artifacts/`) | **DEAD** | Quarantined monolith from early phase. Contains raw duckdb f-strings, 20+ silent exception swallows, and arbitrary code execution. Bytecode still sits in `backend/api/__pycache__/legacy.*.pyc`. |
| `backend/persistence/workflow_store_legacy.py` | 167 lines | **DEAD** | Completely unimported, unreferenced legacy JSON workflow loader/saver. |
| `modules/execution_engine.py` | 479 lines | **DEAD / QUARANTINED** | Subprocess arbitrary Python code execution engine (`execute_code_subprocess`). Quarantined in Phase 0; endpoint `/api/execution/{path}` returns HTTP 410. |
| `backend/api/execution.py` & `backend/api/intent.py` | N/A | **PURGED** | Referenced in `docs/architecture/legacy-path-audit.json`, but already absent from `backend/api/`. Quarantined route handlers in `main.py` return 410. |

### 1.2 Dead & Unreferenced Modules in `modules/`
DataPilot OS has migrated core business logic to `backend/ds_engine/`, `backend/dataset_engine/`, `backend/investigation/`, and `backend/sql_engine/`. The following 17 modules in `modules/` are unreferenced or dead:
| Module File | Lines | Total External Callers | Justification / Counterpart |
|---|---|---|---|
| `modules/context_builder.py` | 63 | 0 | 0 references across entire codebase. Dead stub. |
| `modules/dataset_intelligence.py` | 247 | 0 | 0 references across entire codebase. Dead legacy analyzer. |
| `modules/domain_packs.py` | 309 | 0 | 0 references across entire codebase. Dead static domain definitions. |
| `modules/knowledge_engine.py` | 313 | 0 | 0 references across entire codebase. Dead stub. |
| `modules/nlp_genai.py` | 233 | 0 | 0 references across entire codebase. Superseded by `backend/intelligence/`. |
| `modules/query_repair.py` | 102 | 0 | 0 references across entire codebase. Superseded by `backend/ds_engine/repair_engine.py`. |
| `modules/schema_analyzer.py` | 85 | 0 | 0 references across entire codebase. Superseded by `backend/dataset_engine/semantic_schema.py`. |
| `modules/security_cache.py` | 176 | 0 | 0 references across entire codebase. Dead cache. |
| `modules/validation_engine.py` | 169 | 0 | 0 references across entire codebase. Superseded by `backend/results/validator.py`. |
| `modules/result_validator.py` | 12 | 0 (except dead legacy store) | 12-line stub. Authoritative validator is `backend/ds_engine/result_validator.py`. |
| `modules/report_generator.py` | 70 | 0 (only legacy engine) | Superseded by `backend/reporting/report_generator.py`. |
| `modules/ml_engine.py` | 184 | 0 (only legacy engine) | Superseded by `backend/dataset_engine/ml_engine.py` and `backend/ds_engine/automl_operator.py`. |
| `modules/auto_eda.py` | 140 | 0 (only legacy engine) | Superseded by `backend/dataset_engine/eda_engine.py`. |
| `modules/auto_insights.py` | 163 | 0 (only legacy engine) | Superseded by `backend/investigation/report_synthesizer.py`. |
| `modules/data_engineering.py` | 232 | 0 (only legacy engine) | Superseded by `backend/api/operations.py` and `backend/ds_engine/typed_operators.py`. |
| `modules/forecasting.py` | 472 | 0 (only legacy engine) | Superseded by `backend/ds_engine/timeseries_engine.py` and `backend/api/timeseries.py`. |
| `modules/execution_plan_compiler.py` | 101 | 0 in backend | Only referenced in 2 outdated tests. |

*Note on modules that remain ACTIVE:*
- `modules/capability_registry.py` (registers 24 ToolSpecs and capability drivers)
- `modules/query_orchestrator.py` (authoritative query orchestration pipeline)
- `modules/models/execution_plan.py` (Pydantic models for execution plans)
- `modules/planning_agent.py` & `modules/semantic_planner.py` (intent decomposition and planning)

### 1.3 Dead Jinja2 Templates (`templates/*.j2`)
The entire `templates/` directory contains 13 Jinja2 templates (712 lines) created during early prototyping:
- `cleaning.j2`, `correlation_heatmap.j2`, `data_profiling.j2`, `distribution_hist.j2`, `eda_dashboard.j2`, `encoding_scaling.j2`, `forecast.j2`, `kmeans_elbow.j2`, `ml_training.j2`, `outlier_boxplot.j2`, `pca.j2`, `scatter_plot.j2`, `top_n_bar.j2`.
- **Finding:** There is **0** reference to `.j2` or Jinja template loading across the entire backend and frontend codebase. All 13 templates are completely dead and should be purged.

### 1.4 Dead & Obsolete Frontend Components
| Component | Location | Status | Finding / Action |
|---|---|---|---|
| `ReportView.jsx` | `src/components/ReportView.jsx` (213 lines) | **DEAD** | Imported at line 31 of `src/App.jsx`, but **never rendered** anywhere in the JSX. Superseded by `ReportingStudio.jsx`. Safe to purge. |
| `TerminalHUD.jsx` | `src/components/TerminalHUD.jsx` (537 lines) | **QUARANTINED** | Direct code execution is hardcoded to return a disabled warning. The bottom tab for 'terminal' was removed from `App.jsx`, leaving dead unreachable JSX in lines 1261-1287. |
| `ProductionPanel.jsx` | `src/components/ProductionPanel.jsx` (160 lines) | **OBSOLETE** | Bottom tab removed from `App.jsx`. Backend endpoint `/api/production/execute` is disabled by default (returns HTTP 403 unless legacy env var is toggled). |

### 1.5 Duplicate / Overlapping API Routers & Endpoints
| Router A | Router B | Conflict / Overlap | Recommendation |
|---|---|---|---|
| `backend/api/governance.py` | `backend/api/governance_routes.py` | Both define `prefix="/api/governance"` and both define `GET /api/governance/audit`. `governance.py` shadows `governance_routes.py` in `main.py`. | Merge into a unified governance router where PII tokenization audit ledger is `/api/governance/pii-audit` and data transformation audit is `/api/governance/audit`. |
| `backend/api/workflows.py` | `backend/api/workflow_routes.py` | Both mount `prefix="/api/workflows"`. `workflows.py` does CRUD; `workflow_routes.py` does folder reconciliation. | Consolidate under `backend/api/workflows.py` or give folder reconciler distinct subpath `/api/workflows/reconcile-folder`. |
| `backend/api/code.py` | `backend/api/chat.py` | `/api/code/generate` generates standalone Python script independent of `/api/chat` orchestration. | Retain as compatibility-only for Code Inspector, or mark explicitly secondary. |
| `backend/api/results.py` | `backend/api/chat.py` | `/api/results/interpret` and `/api/results/validate` are redundant with QueryOrchestrator validation. | Mark compatibility-only or retire unused sub-routes. |

### 1.6 Massive Disk Storage Bloat (Candidate Folders for Purge/Cleanup)
- `training/artifacts/` (**1,515 MB / 1.51 GB**): Contains 18 duplicated unzipped repository snapshots and duplicate zip archives (`DataPilot-Kaggle-*.zip` and unzipped folders) containing legacy copies of `legacy.py` and the entire backend.
- `scratch/` (**387 MB**): Contains giant JSON dumps (`source_evidence_bundle.json` at 102 MB, `canonical_evidence_bundle.json` at 59 MB, `antigravity_detailed_graph.json` at 48 MB, `compare_versions_input.json` at 44 MB, `antigravity_2files_graph.json` at 35 MB).
- `build/` (**532 MB**) & `dist-electron/` (**758 MB**): Build artifacts from past PyInstaller/Electron builds.
- Root clutter: 10 loose `INVESTIGATION_REPORT_*.md` files, old logs (`run_electron.log`, `test_run_phase13.log`), old test results JSON files.

---

## Part 2: Cross-Reference against the Complete Data Scientist Industry Workflow

Cross-referencing the DataPilot OS implementation against the 17-stage Google-style Product Data Science workflow from `Data Scientist ka Complete Kaam Video Early-Exit Investigation.pdf` and `# Complete industry workflow YouTub.txt`:

### Pillar 1: Data Ingestion & Zero-Copy In-Place Connection
- **Working:**
  - Robust content-aware magic byte detection (Parquet `PAR1`, SQLite `SQLite format 3`, OLE compound `xls`, PKzip `xlsx`, UTF-8/16 BOMs) in `DatasetLoader.detect_format`.
  - Rejection of non-tabular binaries (PE executables, ELF, PDF, images, compressed 7z/RAR).
  - SHA-256 fingerprinting on raw source file bytes (`file_hash`).
  - True zero-copy in-place connection via `connect_dataset` (no file copying to `uploads/`).
  - DuckDB direct scan via `CREATE OR REPLACE VIEW {alias} AS SELECT * FROM read_csv_auto('{path}') / read_parquet('{path}')`.
  - Recursive folder scanning and file inventory generation in `FolderScanner`.
- **Missing / Gap:**
  - Streaming chunked ingestion for massive multi-gigabyte JSONL event logs without reading the entire dataset into memory at once.

### Pillar 2: Schema Grounding & Semantic Type Inference
- **Working:**
  - Advanced multi-dimensional semantic type inference in `SemanticTypeInference`: IDENTIFIER, DATETIME, CATEGORICAL, NUMERIC_MEASURE, MONETARY, PERCENTAGE, BOOLEAN, TEXT, GEOSPATIAL.
  - Token boundary parsing avoiding substring pitfalls (e.g. distinguishing `is_paid` from `valid`).
  - Natural language schema grounding in `dataset_grounding.py` resolving ambiguous prompt entities to verified dataset columns.
- **Missing / Gap:**
  - External Documentation / Data Dictionary Grounding: In the industry workflow (PDF Step 2, YouTube Step 2.2), data scientists parse external `field_mapping.yaml` or `data_dictionary.md` to reconcile vendor schemas with canonical definitions. DataPilot OS currently infers semantics solely from dataframe heuristics without ingesting external documentation files.

### Pillar 3: Data Profiling, Quality Audit & Missing Value Imputation
- **Working:**
  - Automated column profiling (`ColumnProfile`) with null counts, uniqueness ratios, min/max/mean/median/std, and sample values.
  - Outlier detection via IQR bounds.
  - Core cleaning & imputation operators in `operations.py` & `capability_drivers.py`: Mean, Median, Mode, Constant, Drop Nulls, IQR Clipping, and IterativeImputer (MICE) benchmark comparison.
  - Automated PII scanning and tokenization vault (`PIIScanner`, `PIIVault`).
- **Missing / Gap:**
  - **Missingness Mechanism Diagnosis (MCAR vs MAR vs MNAR)**: Testing whether missingness is completely random or correlated with other covariates (e.g. Little's MCAR test or missingness correlation heatmap).
  - **Group-Stratified Imputation**: Imputing missing values conditioned on categorical segments (e.g., imputing missing watch duration by video category or user cohort rather than global median).
  - **Missingness Indicator Flags**: Automatically generating binary indicator columns (`col_is_missing`) during imputation so models and analysts preserve the missingness signal.
  - **Time-Series Gap Interpolation**: Forward-fill, backward-fill, and linear interpolation for time-indexed datasets.

### Pillar 4: Exploratory Data Analysis (EDA), Statistical Distributions, Outliers
- **Working:**
  - Automated summary statistics, skewness, kurtosis, and correlation matrices (Pearson, Spearman) in `EDAEngine`.
  - Inferential statistical hypothesis testing in `typed_operators.py`:
    - Independent Two-Sample Welch's t-test (`ttest_ind`)
    - Mann-Whitney U test (`mannwhitneyu`)
    - One-way ANOVA (`f_oneway`)
    - Chi-Square test of independence (`chi2_contingency`)
  - Outlier clipping and detection.
- **Missing / Gap:**
  - **Survival Analysis (Kaplan-Meier, hazard rate, log-rank test)**: Explicitly highlighted in the YouTube workflow Step 15 & PDF Page 16 for time-to-exit analysis (where completed videos are right-censored). DataPilot OS explicitly disclaims survival analysis in `report_generator.py:297`!
  - **Simpson's Paradox & Confounder Adjustment**: Automated subgroup stratification to detect if correlation signs or treatment effects reverse across confounder segments (YouTube Step 19, PDF Step 12).
  - **Dose-Response Modeling**: Modeling continuous treatment intensity curves (e.g. startup buffering duration vs early-exit probability).
  - **A/B Experiment Sample Ratio Mismatch (SRM) Check**: Chi-square test verifying traffic allocation in experiment buckets (PDF Step 14 / Page 19).

### Pillar 5: SQL Querying & Multi-file Tabular Reconciliation
- **Working:**
  - Embedded DuckDB SQL engine with relationship resolution, join planning, and execution verification.
  - `CustomerFolderReconciler` (2,270 lines): recursive directory discovery, multi-format loading (CSV, TSV, Excel, Parquet), Levenshtein & synonym schema alignment, type supertype resolution, and consolidation.
  - Cross-file drift detection: Missing period detection, volume spikes/drops, metric mean/std shifts, and schema evolution tracking.
- **Missing / Gap:**
  - **Sessionization & Playback State Machine Reconstruction**: In event-level telemetry (PDF Step 6, YouTube Step 11), raw event sequences (`PLAY`, `PAUSE`, `BUFFER`, `SEEK`, `HEARTBEAT`, `EXIT`) must be sessionized into playback instances with active watch duration vs wall-clock duration calculation and invalid state transition filtering.

### Pillar 6: Machine Learning Leaderboards, Explainability & Go/No-Go Gate
- **Working:**
  - Deterministic ML Go/No-Go Gate (`evaluate_ml_gate` in `gates.py`) checking leakage, contracts, and required inputs.
  - Target leakage detection in `target_leakage.py`.
  - Supervised AutoML across Random Forest, Gradient Boosting, Extra Trees, Logistic Regression, and Ridge.
  - Cross-validated leaderboards and feature importance (tree-based and permutation importance).
  - Classification threshold optimization with cost matrices (FP cost vs FN cost) and ECE calibration curves.
- **Missing / Gap:**
  - **Automated Heuristic Baseline Comparison**: Testing whether a simple heuristic or 1-line SQL decision rule beats the complex ML model before approving ML deployment (PDF Step 14).
  - **SHAP (SHapley Additive exPlanations)**: TreeSHAP / KernelSHAP summary plots for local and global interpretability.
  - **Standardized Model Card Generation**: Auto-generating a standardized markdown/HTML Model Card documenting training distribution, performance by demographic slice, limitations, and ethical considerations.

### Pillar 7: Cryptographic Audit Receipts, Provenance & Executive Reporting
- **Working:**
  - Cryptographic execution receipts (`.receipt.json`) with HMAC-SHA256 signatures, dataset hashes, AST hashes, and output digests in `backend/ds_engine/execution_receipt.py`.
  - Standalone offline HTML audit receipts.
  - Immutable provenance store tracking data transformations with before/after state snapshots.
  - Executive HTML report synthesis (`ExecutiveReportSynthesizer`) with executive summaries, KPI metrics, drift tables, and embedded receipts.
  - Receipts modal and reporting studio in the React frontend.
- **Missing / Gap:**
  - Headless PDF Report Export (currently HTML and JSON are generated, but no automated PDF compilation).
  - Jupyter Notebook Reproducibility Package: Auto-generating a clean, runnable `.ipynb` notebook containing the exact reproducible pipeline steps and data provenance (PDF Step 16).

---

## Priority Recommendations for Cleanup & Alignment
1. **Purge Dead Code & Templates:**
   - Delete the 17 dead modules in `modules/` (or archive them to an archive folder).
   - Delete the entire unreferenced `templates/` directory (13 `.j2` files).
   - Delete `src/components/ReportView.jsx` and remove its dead import in `App.jsx`.
   - Clean unreachable JSX for `TerminalHUD` and `ProductionPanel` in `App.jsx`.
   - Delete `backend/persistence/workflow_store_legacy.py`.
2. **Reconcile API Routes:**
   - Merge `backend/api/governance.py` and `backend/api/governance_routes.py` to eliminate the `/api/governance/audit` route conflict.
   - Clean up `workflows.py` vs `workflow_routes.py`.
3. **Reclaim Disk Space:**
   - Purge or compress the 1.51 GB of redundant archives in `training/artifacts/`.
   - Clear the 387 MB of obsolete JSON dumps in `scratch/`.
4. **Implement Missing Industry Data Science Capabilities:**
   - Add Survival Analysis operator (Kaplan-Meier & Log-Rank).
   - Add Simpson's Paradox & Confounder Adjustment check.
   - Add Missingness Mechanism Analysis (MCAR/MAR test) and Group-Stratified Imputation.
   - Add Event Sessionization & Playback State Machine operator for raw event telemetry.
