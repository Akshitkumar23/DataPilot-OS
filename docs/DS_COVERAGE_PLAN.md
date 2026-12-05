# DataPilot OS — Data-Science Coverage Plan

**Question this document answers:** *How do we make DataPilot Copilot solve **all** data-science problem classes, and route every output to the right UI section?*

**Status:** planning document only. No source file was modified to produce it.
**Verification method:** every claim below was read from the working tree (not from memory or from other docs). Where a capability is declared in a schema but absent in the engine, both sides are cited.

**Code surfaces read:**

| Surface | Files |
| :-- | :-- |
| Deterministic operators | `backend/ds_engine/operators/*.py`, `backend/ds_engine/typed_operators.py` (14-line facade), `backend/ds_engine/operators/registry.py` |
| Domain operators | `backend/ds_engine/industry_ds_operators.py` (2 314 lines) |
| Time series | `backend/ds_engine/timeseries_engine.py` (822 lines) |
| ML | `backend/dataset_engine/ml_engine.py` (1 299 lines) |
| Out-of-core | `backend/ds_engine/streaming_engine.py` (1 006 lines) |
| Governance | `backend/governance/pii_sanitizer.py`, `backend/ds_engine/execution_receipt.py` |
| Reporting | `backend/reporting/report_generator.py`, `backend/reporting/evidence_collector.py` |
| Copilot tools | `backend/agent/copilot_tools.py` (4 951 lines, **43 tools** confirmed by parsing `_build_catalog()` at line 4596) |
| Agent run loop | `backend/agent/copilot_agent.py`, `backend/api/chat.py` |
| REST | `backend/api/{ml,reports,receipt_routes,datasets,timeseries,eda,unsupervised,sql,graph}.py` |
| UI routing | `src/utils/runStreamClient.js`, `src/App.jsx`, `src/components/{ResultPanel,ReportingStudio,ReceiptsModal}.jsx`, `src/state/workflowStore.js` |
| Local planner | `backend/intelligence/ollama_service.py`, `backend/agent/config.py` |

**Percentage rubric** (used in Section 1, so the numbers are auditable rather than rhetorical):

> `% = (operation classes that can be *asked for in natural language through a Copilot tool*, executed deterministically, verified, and displayed in a labelled UI section) / (operation classes an experienced DS practitioner expects from a mature desktop workbench in that domain)`.
>
> An operator that exists in the registry but is unreachable from the 43-tool catalog counts at **half weight** (the capability is real but the Copilot cannot route to it). A schema enum value with no engine implementation counts as **0 %**.

---

## Section 1 — Current coverage map

### 1.0 The three-layer architecture that already exists (and must be respected by every new tool)

```
LLM (qwen2.5:3b-instruct, ollama_service.py:18-20)
   │  emits tool call / semantic command
   ▼
COPILOT_TOOL_CATALOG (copilot_tools.py:4596-4645)  ── 43 tools, 18 DS-facing
   │  handler resolves real columns, builds AnalysisIntentV2
   ▼
TypedOperatorRegistry.execute_tool / execute_intent (operators/registry.py:116 / :160)
   │  20 TaskFamily operators + 5 industry tool operators
   ▼
OperatorOutput { dataframe, plotly_spec, plot_image_base64, written_finding,
                 reproducible_code, manifest }  (operators/base.py)
   │
   ▼
artifact dict { "type": …, "table": …, "plotly_spec": …, "receipt_id": … }
   │  copilot_agent.py:1412 → chat.py:2644-2679 → register_artifact (run_events.py:238)
   ▼
GET /api/artifacts/{id} (chat.py:2939) → artifactDocToPresentation (runStreamClient.js:435)
   → handleOpenArtifact (App.jsx:804) → UI section
```

Two hard architectural facts:

1. **The LLM never writes analysis code.** `command_resolver.py` / `code_generator.py` compile a validated `AnalysisSpecV3` into Python/SQL; `code_validator.py` gates it. New capabilities must therefore be *typed operators + typed tool args*, not prompt tweaks.
2. **Zero-silent-fallback is enforced.** `registry.py:116-141` returns `UNSUPPORTED_OPERATION` for any unregistered tool; `operators/cleaning.py:46-50` rejects unsupported methods; `timeseries_engine.py:426-429` rejects unknown `model_type`. Any new tool must fail closed the same way.

### 1.1 Domain coverage table

| # | DS domain | Covered operations (verified) | Engine / tool | Evidence (file:line) | Est. % |
| :-- | :-- | :-- | :-- | :-- | ---: |
| 1 | **Profiling & tabular EDA** | Full schema profile, dtype/semantic roles, null counts, cardinality, descriptive stats, missingness, distributions, skew/kurtosis, Pearson/Spearman/Kendall matrix + pairwise, heatmap/scatter | `DatasetProfiler`; `EDAEngine`; `GeneralEDAOperator`, `CorrelationOperator`; tool `profile_dataset`, `run_statistical_analysis(eda_data, correlate_data)` | `dataset_engine/eda_engine.py:50,131,187,351,434`; `ds_engine/operators/eda.py:35`; `operators/aggregation.py` (CorrelationOperator); `copilot_tools.py:236-241,2768` | **90** |
| 2 | **Cleaning & feature prep** | drop missing, drop duplicates, impute mean/median/mode/constant, IQR clip, MCAR/MAR diagnosis with BH-FDR, group-stratified imputation + `_is_missing` indicators, standardize, minmax, one-hot, log, Yeo-Johnson, lags, rolling | `DataCleaningOperator`, `FeatureTransformationOperator`, `MissingnessDiagnosticOperator`; tools `clean_nulls`, `transform_features`, `diagnose_missingness` | `operators/cleaning.py:42-50,109,865-881`; `industry_ds_operators.py:1976-2011,2132-2183` | **72** |
| 3 | **Classical statistics & inference** | Welch/Student/paired t, Mann-Whitney U, Wilcoxon, one-way ANOVA, Kruskal-Wallis, Fisher exact, chi² independence, ADF/KPSS stationarity, effect sizes (Cohen's d, d_z, rank-biserial, eta², epsilon²), multiple-comparison correction (fdr_bh/fdr_by/bonferroni/holm), cost-sensitive decision-threshold optimisation | `StatisticalTestOperator`, `CategoricalOutcomeAssociationOperator`; `MLEngine.optimize_classification_threshold`; tool `run_statistical_analysis(statistical_test)` | `operators/stats.py:172,310-314,379,413`; `operators/stats.py:31`; `ml_engine.py:914`; `api/ml.py:248` | **78** |
| 4 | **Experimentation (A/B)** | SRM chi² gate, ITT user/cluster aggregation, lift + CI, guardrails with directions, rollout verdict, exact per-arm sample size, cluster DEFF, Simpson's-paradox / confounder strata | `ABExperimentOperator`, `SimpsonParadoxAndConfounderOperator`; tool `run_statistical_analysis(ab_experiment, simpson_paradox_check)` | `industry_ds_operators.py:790-800,971,1272-1328` | **65** |
| 5 | **Survival analysis** | Kaplan-Meier curve, Greenwood SE + 95 % CI, median survival, hazard bin table, multi-group log-rank | `SurvivalAnalysisOperator` | `industry_ds_operators.py:450,226,313,367` | **50** |
| 6 | **Supervised ML** | classification + regression, auto task inference, leakage guards (explicit target, near-deterministic signal, temporal `__lag_`/`__roll_` guard), stratified/grouped/`TimeSeriesSplit` splits, AutoML tournament, rich metrics (bal acc, PR-AUC, Brier, confusion matrix; R²/RMSE/MAE, Breusch-Pagan, DW, JB, VIF, Cook's D), joblib persistence, `predict_with_model`, listing | `MLEngine`; tool `train_automl` | `ml_engine.py:101,172,219,253,269,301,336,487,540,586,817,861,1277`; `copilot_tools.py:277-286,3114`; `api/ml.py:96,381,419` | **55** |
| 7 | **Unsupervised learning** | K-Means (+ elbow), PCA (+ explained variance/loadings), isolation-forest / IQR / Z-score anomaly detection | `ClusteringOperator`, `PCADimensionalityReductionOperator`, `AnomalyDetectionOperator`, `UnsupervisedEngine`; tool `run_statistical_analysis(cluster_data, pca_analysis, detect_anomalies)` | `operators/ml.py` (ClusteringOperator); `operators/dimred.py:31`; `operators/anomaly.py`; `ds_engine/unsupervised_engine.py:61,204,344` | **45** |
| 8 | **Explainability** | Held-out permutation importance with explicit task type; tree/linear `feature_importances_` / `coef_` extracted in training | `FeatureExplainabilityOperator` (**registered but not exposed to Copilot**), `MLEngine.extract_feature_importances` | `operators/dimred.py:230-341`; `operators/registry.py:74`; `ml_engine.py:487`; **no tool**: `copilot_tools.py:236-241` enum lacks `explainability`; no `bridge_map` entry at `:4783` | **30** |
| 9 | **Time series** | ADF/KPSS, ACF/PACF, seasonal decomposition, chronological-holdout evaluation with naive baseline, naive/autoreg/ARIMA/SARIMAX + 95 % PI, grain/duplicate-timestamp feasibility, damped-Holt ETS-A **in the typed operator only**, event-window analysis, sessionization | `TimeSeriesEngine`, `TimeSeriesForecastOperator`, `AutocorrelationOperator`, `TimeSeriesDecompositionOperator`, `SessionizationOperator`; tool `forecast_timeseries`, `run_statistical_analysis(sessionize_events)` | `timeseries_engine.py:54,147,228,330,402,426`; `operators/forecasting.py:216`; `operators/decomposition.py:43`; `operators/autocorrelation.py:112`; `copilot_tools.py:269-274,3058` | **45** |
| 10 | **Visualization** | Plotly `bar`/`line`/`scatter` via validated spec; matplotlib box/histogram/heatmap/violin/line inside operators; interactive SVG chart rendering in Results | `build_visualization_spec`; tool `generate_chart`; `InteractiveChart.jsx` | `copilot_tools.py:301-307,3228-3336`; `agent/visualization.py`; `src/components/ResultPanel.jsx:236,834`; `src/components/InteractiveChart.jsx:9` | **55** |
| 11 | **Governance & PII** | Luhn card, Verhoeff Aadhaar, PAN, SSN, email, phone, IPv4/IPv6 detection with checksum validation; masking; token vault + detokenize; audit ledger; PII scan on DataFrame | `PIIScanner`, `PIITokenVault`; tool `audit_pii`; `/api/governance/pii` | `governance/pii_sanitizer.py:67,117,148,321,498,574`; `copilot_tools.py:3337` | **85** |
| 12 | **Provenance, receipts, versioning** | HMAC-SHA256 signed ExecutionReceipt (payload hash + AST hash + dataset fingerprint), verification, HTML audit badge, dataset version stack with undo/redo, mutation provenance store, outbound network policy audit | `ReceiptSigner`, `verify_receipt`, `ReceiptHTMLExporter`; `DatasetVersionManager`; tools `export_receipt`, `reconcile_folder`; APIs `/api/receipts/*`, `/api/datasets/{id}/versions` | `execution_receipt.py:272,381,389,469`; `core/run_events.py:947`; `persistence/provenance_store.py`; `api/receipt_routes.py:38,81,95,122`; `api/datasets.py:1302,1315` | **85** |
| 13 | **Reporting** | Evidence-collected governed report (overview, governance, eda, statistics, ml, unsupervised, timeseries, sql, survival, experimentation, causal_diagnostics, sessionization), JSON/HTML export, zero-fabricated-metric guard | `GovernedReportGenerator`, `ReportEvidenceCollector`; tool `generate_report`; `/api/reports/*` | `reporting/report_generator.py:25-29,110-361`; `reporting/evidence_collector.py:15`; `api/reports.py:53,60,108,125`; `copilot_tools.py:3448-3482` | **80** |
| 14 | **Model lifecycle (registry / predict / deploy)** | joblib artefacts with metadata, `predict_with_model`, `list_models`, cost-threshold model variant; REST `/api/ml/models`, `/models/{id}/predict`, `/algorithms` | `MLEngine` + `api/ml.py` | `ml_engine.py:792-817,861,1191-1214,1277`; `api/ml.py:381,419,430` | **45** |
| 15 | **SQL analytics** | Governed read-only DuckDB, dialect normalisation, CTE/identifier grounding, injection-hardened validator, NL→SQL intent, joins, schema/relationships, export | `GovernedSQLOperator`, `backend/sql_engine/*`; tool `query_sql` | `operators/sql.py:30-60`; `api/sql.py:60,67,200,338`; `copilot_tools.py:2187` | **80** |
| 16 | **Big-data / out-of-core** | RAM guard, ingest-strategy selection, DuckDB-on-disk query, columnar projection pushdown, chunked iterator, CSV→Parquet, streaming aggregation/profiling | `MemoryGuard`, `StreamingEngine`, `StreamingAggregator`, `StreamingProfiler` | `streaming_engine.py:1-14,147,357,670,1002`; `api/streaming_routes.py` | **70** |
| 17 | **Causal inference** | Confounder stratification + Simpson's reversal detection; A/B causal lift under randomisation | `SimpsonParadoxAndConfounderOperator`, `ABExperimentOperator` | `industry_ds_operators.py:1272,790` | **15** |
| 18 | **Statistical power (general)** | Exact per-arm sample size for A/B proportions/means only (`action="power_sample_size"`) | `ABExperimentOperator` | `industry_ds_operators.py:783-793` | **30** |
| 19 | **Imbalanced learning** | Detection only (imbalance ratio, switches primary metric to balanced accuracy). No weighting, no resampling | `MLEngine.evaluate_model` | `ml_engine.py:335-336,353-358` | **12** |
| 20 | **Hyperparameter tuning** | None. Fixed hyperparameters hard-coded per estimator | `MLEngine.create_estimator` | `ml_engine.py:269-299` | **0** |
| 21 | **Bayesian inference** | None (closed-form Bayes *threshold* rule in cost optimisation is decision theory, not posterior inference) | — | `ml_engine.py:914-960` | **2** |
| 22 | **NLP / text analytics** | None. Tokenisation exists only for PII scanning and outbound redaction; TF-IDF exists only to *rank tool descriptions* | — | `governance/pii_sanitizer.py`; `copilot_tools.py:4748-4755` | **3** |
| 23 | **Computer vision** | None | — | no torch/tf/opencv in `requirements.txt` | **0** |
| 24 | **Geospatial** | None (lat/lon columns are plain numerics) | — | — | **0** |
| 25 | **Graph / network analytics** | None. `api/graph.py` is the *workflow DAG* API and `POST /api/graph/run` returns **501** | — | `api/graph.py:27-31` | **0** |
| 26 | **Streaming / real-time** | None. `streaming_engine.py` is out-of-core batch I/O, not streaming windows | — | `streaming_engine.py:1-14` | **0** |
| 27 | **Deep learning** | None | — | `requirements.txt` | **0** |
| 28 | **Recommender systems** | None | — | — | **0** |
| 29 | **Optimization / OR** | None (scipy.optimize unused anywhere in `ds_engine` / `dataset_engine`) | — | grep: no `scipy.optimize` hits | **5** |
| 30 | **Sequential / always-valid testing** | None (single-look analysis + SRM gate only) | — | `industry_ds_operators.py:790-975` | **0** |
| 31 | **Multivariate time series (VAR/VECM)** | None (single-series only; SARIMAX accepts no exogenous regressors through the tool) | — | `timeseries_engine.py:402-429`; `copilot_tools.py:269-274` | **0** |
| 32 | **Imputation beyond mean/median/mode/constant** | None (no KNN, no iterative/MICE, no interpolation, no time-aware ffill) | — | `operators/cleaning.py:46-50`; `industry_ds_operators.py:2010` | **45** |

### 1.2 Operating summary

| Bucket | Domains | Weighted coverage |
| :-- | :-- | ---: |
| **Tabular core** (1, 2, 3, 15, 16) | EDA, cleaning, stats, SQL, big-data | **≈ 78 %** (mean of 90/72/78/80/70) |
| **Modeling** (6, 7, 8, 14, 19, 20) | ML, unsupervised, explainability, lifecycle, imbalance, tuning | **≈ 31 %** (55/45/30/45/12/0) |
| **Time series** (9, 31) | forecast, decomposition, ACF, stationarity, multivariate | **≈ 23 %** (45/0) |
| **Inference & experiments** (4, 5, 17, 18, 21, 30) | A/B, survival, causal, power, Bayes, sequential | **≈ 27 %** (65/50/15/30/2/0) |
| **Governance** (11, 12, 13) | PII, receipts, versioning, reporting | **≈ 83 %** (85/85/80) |
| **Non-tabular classes** (22–28) | NLP, CV, geo, graph, streaming, DL, recommender | **≈ 0 %** (3/0/0/0/0/0/0) |
| **Singletons** (10, 29, 32) | visualization, optimization, imputation depth | 55 / 5 / 45 |
| **Overall — all 32 domains** | unweighted mean of the 32 domain scores | **≈ 36 %** (1 142 / 32) |
| **Overall excluding the 5 permanent non-goals** (21, 23, 26, 27, 28) | 27 domains | **≈ 42 %** (1 140 / 27) |

**Interpretation.** DataPilot is already an unusually rigorous *tabular* analyst — the deterministic operator layer, leakage guards, receipt chain and evidence-only reporting are stronger than most commercial notebooks. The deficit is not correctness; it is **breadth of method classes** and **UI routing of the artifacts that already exist**.

---

## Section 2 — Gap register

Severity: **P0** = blocks a mainstream DS problem class a user will hit this week; **P1** = blocks an important class or makes an existing capability unusable from Copilot; **P2** = niche/expensive/optional.

| ID | Gap | DS problems it blocks today | Sev | Offline-feasible approach |
| :-- | :-- | :-- | :--: | :-- |
| G-01 | **No class weighting / resampling** | Fraud, churn, rare-disease, defect detection: model predicts majority class; balanced-accuracy warning appears but cannot be acted on (`ml_engine.py:336`) | **P0** | `class_weight="balanced"` on the three existing estimators; deterministic random over/under-sampling via `numpy.random.default_rng(42)` stratified by target. No new dependency. |
| G-02 | **Explainability operator unreachable** | "Why did the model flag this customer?" — permutation importance is implemented and registered (`operators/dimred.py:230`, `registry.py:74`) but no tool/`analysis_type` reaches it | **P0** | Add `analysis_type="explain_features"` to `RunStatisticalAnalysisArgs` (`copilot_tools.py:236`) and a `bridge_map` entry; reuse the existing operator. No new dependency. |
| G-03 | **No hyperparameter search** | Tuned-model expectation; every RF is `n_estimators=100, max_depth=8` (`ml_engine.py:275`) | **P0** | `sklearn.model_selection.RandomizedSearchCV` / `GridSearchCV` with explicit grids and a wall-clock budget. scikit-learn already pinned. |
| G-04 | **Model artefacts invisible to Copilot and to the UI** — partial fix 2026-12-02: `model_id` now travels in the `train_automl` observation; list/predict tools still missing | "Load the model we trained on Tuesday and score today's file"; no model list surface, `model_id` was dropped from the tool observation (`copilot_tools.py:3191-3201` vs `ml_engine.py:824`) | **P0** | New tools `list_models` / `predict_model` / `describe_model` wrapping existing `list_models`/`predict_with_model` (`ml_engine.py:1277,861`); add a model card artifact type. |
| G-05 | **Power analysis only for A/B** | "How many samples do I need for this t-test / ANOVA / correlation?" | **P0** | `statsmodels.stats.power` (statsmodels ≥ 0.14 already pinned) for t, proportion, ANOVA, correlation; reuse the existing `power_sample_size` contract shape. |
| G-06 | **No multivariate / ETS-rich time series** | Demand across 40 SKUs; VAR impulse response; seasonal ETS | **P0** | `statsmodels.tsa.statespace.VARMAX` (VAR) and `statsmodels.tsa.holtwinters.ExponentialSmoothing` (ETS add/mul trend+season). Already vendored. |
| G-07 | **Declared-but-missing algorithm enum** — ✅ **fixed 2026-12-02**: `GradientBoosting{Classifier,Regressor}` + `Ridge` implemented in `create_estimator`, advertised via `get_supported_algorithms`, covered by `tests/test_ml_advertised_algorithms.py` (10 tests) | `algorithm="gradient_boosting"` / `"ridge"` were advertised to the LLM (`copilot_tools.py:281`) then rejected by `create_estimator` → `UNSUPPORTED_ALGORITHM` — a live user-facing dead end | **P0** | Done. `train_automl` observation now also carries `model_id`. |
| G-08 | **Artifact typing is partial; UI routing is hard-coded for two types** — ✅ **fixed 2026-12-02 for chart / analysis / forecast / ml_model / report / receipt**: plotly specs and metrics carried by the adapter, report→Reporting Studio, receipt→Receipts modal; remaining: typed `dataset_mutation` artefact for mutating cleans | Charts/forecasts/models all landed in one Results tab; an analysis receipt could not be opened from the run that produced it; a mutating clean does not refresh or focus the dataset table | **P0** | Remaining: make mutating tools emit typed `dataset_mutation` artifacts. Completed contract in Section 4; covered by `tests/test_artifact_contract.py`. |
| G-09 | **No causal design beyond Simpson / A-B** | "Did the campaign cause the lift?" on observational data; pre/post policy evaluation | **P1** | Difference-in-differences (two-way FE via `statsmodels` OLS), propensity-score matching (logistic `sklearn` + 1:1 nearest-neighbour with caliper in numpy), event-study leads/lags. No new dependency. |
| G-10 | **No sequential / always-valid testing** | Peeking during an experiment inflates type-I error; can't answer "can I stop early?" | **P1** | mSPRT / group-sequential alpha-spending implemented in numpy; integrate as `ab_experiment(action="sequential")`. |
| G-11 | **No density/hierarchy/mixture clustering, no manifold embedding** | Arbitrary-shape segments, taxonomy building, 2-D embedding for exploration | **P1** | `sklearn.cluster.DBSCAN/AgglomerativeClustering/GaussianMixture` + `sklearn.manifold.TSNE` (all in the pinned wheel). |
| G-12 | **No text analytics** | Support-ticket themes, review sentiment, survey open-ends, category normalisation | **P1** | Pure `scikit-learn`: `CountVectorizer`/`TfidfVectorizer`, top-n-gram tables, per-class term lift (log-odds), plus deterministic text stats (length, tokens, language-agnostic punctuation ratios). Optional lexicon scoring implemented as a vendored TSV word list — no download at runtime. |
| G-13 | **No graph/network analytics** | Fraud rings, referral trees, dependency impact, co-purchase networks | **P1** | Edge-list → adjacency in `numpy`/`scipy.sparse`: degree, connected components (union-find), PageRank (power iteration), Louvain-lite via label propagation, centrality. No `networkx` needed. |
| G-14 | **No geospatial primitives** | Store catchments, delivery radius, regional rates | **P1** | Haversine distance matrix, grid/geohash bucketing, nearest-neighbour radius counts, KMeans-on-spherical-coords, `scattergeo` choropleth via existing Plotly spec. No `geopandas`. |
| G-15 | **No imputation beyond 4 constant strategies** | Sensor gaps, longitudinal panels, MNAR-aware workflows | **P1** | `sklearn.impute.KNNImputer` + `IterativeImputer` (already available), time-aware `ffill/bfill/interpolate` with explicit grain, plus an "impute-then-verify" adversarial check. |
| G-16 | **No optimization / OR** | Staffing, routing, budget allocation, assortment | **P2** | `scipy.optimize.linprog` (HiGHS) for LP/transportation/assignment; knapsack via DP; a small MILP only if a pinned pure-Python solver is acceptable. scipy already pinned. |
| G-17 | **No recommender baseline** | "Which product next?" | **P2** | Item-item cosine co-occurrence from the active table (`scipy.sparse`), popularity baseline, held-out precision@k/recall@k/NCDG. No new dependency. |
| G-18 | **No Bayesian inference** | Uncertainty-first decisions, small-sample A/B, hierarchical segments | **P2** | Conjugate Beta-Binomial / Normal-Normal posteriors in numpy; credible intervals; optional PyMC is **not** recommended (heavy, compiles at install, offline-hostile). |
| G-19 | **No deep learning / CV / streaming** | Image classification, OCR, sequence models, live event windows | **P2** | Deliberate non-goal (Section 5). Boundary: CPU-only ONNX Runtime *if* a user supplies a model; never train in-app. |
| G-20 | **Dangling documentation reference** | `docs/PROFESSIONAL_DS_DECISION_BOUNDARY_MATRIX.md` points to `docs/FUTURE_WORK.md`, which does not exist in the tree | **P2** | Fold that content into this file's Section 2/3 and repoint the link. |
| G-21 | **Two divergent forecasting surfaces** | Copilot reaches `timeseries_engine` (naive/autoreg/arima/sarimax) while the typed operator only serves `holt_linear`/`naive_last_value` (`operators/forecasting.py:216`) — ETS exists but is not what Copilot uses | **P1** | Single source of truth: extend `timeseries_engine` with `ets` and point the operator at it (or the reverse), then delete the duplicate. |
| G-22 | **`plotly_spec` and `plot_image` are both produced; UI prefers image** | Charts render as static PNG in Results although an interactive spec exists | **P1** | `ArtifactDocToPresentation` already carries `plotly_spec` (`runStreamClient.js:453`) and `ResultPanel` already renders it (`:236`); preference order needs to be explicit. |

---

## Section 3 — Phased roadmap

Ordering rule: **value ÷ effort**, with two constraints — (a) Phase A is the tabular hardening set; (b) every phase ships a UI route for anything it emits.

Effort: **S** ≤ 2 dev-days · **M** ≈ 3–6 dev-days · **L** ≈ 7–15 dev-days.

### Phase A — Tabular hardening (P0 gaps G-01…G-07, G-15, G-21)

**Goal:** close every gap that a mainstream tabular analyst hits in the first week, using only already-pinned dependencies.

| # | Work item | Files (new / changed) | Effort |
| :-- | :-- | :-- | :-- |
| A1 | **Imbalanced learning** — `class_weight="balanced"`, deterministic stratified random over/under-sampling, optional SMOTE-style synthetic minority interpolation implemented directly (k-NN within minority class, numpy) | new `backend/ds_engine/operators/imbalance.py`; change `backend/dataset_engine/ml_engine.py` (`create_estimator` signature, `train_model`), `backend/ds_engine/operators/registry.py` (new TaskFamily), `copilot_tools.py` | M |
| A2 | **Explainability surface** — expose the existing permutation-importance operator; add model-agnostic local explanation (per-row drop in holdout score) and "top drivers" table | change `copilot_tools.py` (`RunStatisticalAnalysisArgs`, handler), `operators/registry.py`; reuse `operators/dimred.py:230` | S |
| A3 | **Hyperparameter search** — explicit search spaces per algorithm, `RandomizedSearchCV` with `n_iter`, `cv`, `scoring`, wall-clock budget; returns best params + CV spread + comparison to default | new `backend/ds_engine/hp_search.py`; change `ml_engine.train_model` (optional `search_space`) | M |
| A4 | **Model registry & scoring** — expose `list_models`, `predict_model`, `describe_model`; keep `model_id` in the `train_automl` observation; model card artifact; write predictions as a first-class dataset result | change `copilot_tools.py`, `ml_engine.py`; reuse `api/ml.py:381,419`, `api/datasets.py:1193` | M |
| A5 | **Statistical power** — t (one/two-sample, paired), proportion, ANOVA, correlation power + MDE inversion; reuse the `power_sample_size` response shape | new `backend/ds_engine/statistical_power.py`; change `copilot_tools.py` | S |
| A6 | **Time-series method breadth** — `ets` (add/mul trend × season), `var` (multivariate, returns IRF + FEVD tables), optional exog for `sarimax`; single engine used by both operator and tool (kills G-21) | change `backend/ds_engine/timeseries_engine.py` (`run_forecast`, new `run_var`), `operators/forecasting.py`, `copilot_tools.py` | L |
| A7 | **Imputation breadth** — KNN / iterative / time-aware fill with explicit grain, plus leakage-safe "fit on train only" guarantee inside pipelines | change `operators/cleaning.py`, industry missingness operator, `ml_engine.build_preprocessor` | M |

**Proposed Copilot tool specs (Phase A)** — all follow the existing `_CopilotArgModel` + `CopilotToolSpec` pattern (`copilot_tools.py:4596`) and must return `(observation, artifacts)`:

| Tool | Args | Artifact `type` | Artifact payload keys | UI destination |
| :-- | :-- | :-- | :-- | :-- |
| `balance_classes` | `target_column: str`, `strategy: Literal["class_weight","random_over","random_under","smote"]`, `sampling_ratio: float = 1.0`, `k_neighbors: int = 5`, `random_state: int = 42` | `dataset_mutation` | `table`, `updated_df`(internal), `code`, `receipt_id`, `rows_before`, `rows_after`, `class_distribution_before`, `class_distribution_after` | Dataset table (refresh + focus) + Results ▸ Metrics |
| `explain_model` | `target_column: str`, `feature_columns: List[str]`, `task: Literal["classification","regression"]`, `method: Literal["permutation","local_drop"] = "permutation"`, `row_index: Optional[int]`, `top_k: int = 15` | `explanation` | `table`, `plotly_spec` (bar), `plot_image`, `code`, `receipt_id`, `held_out_score`, `baseline_score` | Results ▸ Charts + ▸ Tables |
| `tune_hyperparameters` | `target_column`, `feature_columns`, `task`, `algorithm`, `search_space: Optional[Dict]`, `n_iter: int = 30`, `cv_folds: int = 5`, `scoring: Optional[str]`, `time_budget_s: int = 120` | `ml_model` (variant `tuned`) | `table` (leaderboard), `plotly_spec` (CV spread), `metrics`, `receipt_id`, `model_id`, `best_params`, `search_summary` | Results ▸ Metrics + ▸ Tables |
| `list_models` | `dataset_id: Optional[str]`, `limit: int = 50` | `model_list` | `table`, `models: List[{model_id, target, algorithm, task, created_at, metrics}]` | Results ▸ Tables (Model Registry view) |
| `predict_model` | `model_id: str`, `dataset_id: Optional[str]`, `save_as_new_dataset: bool = True`, `output_column: str = "prediction"` | `predictions` | `table`, `row_count`, `code`, `receipt_id`, `new_dataset_id`, `distribution_summary` | Dataset table (new result dataset) + Results ▸ Tables |
| `power_analysis` | `test_family: Literal["ttest","proportion","anova","correlation","chi2"]`, `effect_size: float`, `alpha: float = 0.05`, `power: float = 0.8`, `alternative: Literal["two-sided","larger","smaller"]`, `ratio: float = 1.0` | `power_report` | `table`, `plotly_spec` (power curve), `required_n_per_group`, `achieved_power_at_current_n` | Results ▸ Metrics |
| `forecast_timeseries` (extended) | existing args + `model_type` gains `"ets" \| "var"`, `target_columns: Optional[List[str]]`, `exog_columns: Optional[List[str]]`, `seasonal_periods: Optional[int]` | `forecast` | existing keys + `coefficients`, `irf_table`, `fevd_table`, `seasonal_components` | Results ▸ Charts (interactive spec) + ▸ Tables |
| `impute_data` (or `clean_nulls` extension) | `columns: List[str]`, `method: Literal["knn","iterative","ffill","bfill","interpolate_linear","mean","median","mode","constant"]`, `group_by`: optional, `add_indicators: bool = True`, `train_only: bool = False` | `dataset_mutation` | `table`, `code`, `receipt_id`, `rows_before/after`, `imputed_counts`, `indicator_columns` | Dataset table + Results ▸ Tables |

**Dependencies:** none new. scikit-learn ≥ 1.2 (KNNImputer/IterativeImputer/GradientBoosting/Ridge/RandomizedSearchCV), statsmodels ≥ 0.14 (`statsmodels.stats.power`, `VARMAX`, `ExponentialSmoothing`), numpy/pandas. All CPU-only.

**Adversarial tests (new file `tests/test_phase_a_tabular_hardening.py`):**
- `balance_classes` on a 99:1 target must not crash, must report both distributions, must refuse when a class has 1 member (fail closed: `INSUFFICIENT_MINORITY_CLASS`), must refuse `smote` when minority < `k_neighbors`.
- `explain_model` on a target that is a deterministic function of one column must return that column rank-1 and must never report importance for the target itself.
- `tune_hyperparameters` with `n_iter` > grid size, `time_budget_s=1`, a single-class target, all-null feature column, and a feature that is `df.index` cast to string (leakage trap) — must either refuse or surface the guard.
- `predict_model` with a model trained on different columns (schema drift), unknown `model_id`, NaN-only rows, and a 1 Million-row frame (timing guard).
- `power_analysis` with `effect_size=0`, negative, `alpha=0`, `alpha=1`, `power=0.999999` — must clamp or fail with explicit codes.
- `forecast_timeseries` with `model_type="var"` on a table with 1 numeric column (must refuse `MULTIVARIATE_REQUIRES_2_SERIES`), with duplicate timestamps, with a 3-row series, and with a non-numeric second series.
- Cross-cutting: every new tool appears in `build_ollama_tool_schemas` and in `COPILOT_TOOL_CATALOG`; `is_mutating_tool_call` correctly classifies `balance_classes`/`impute_data`/`predict_model(save_as_new_dataset=True)` as mutating; no tool may write a `receipt_id` without a real receipt (assert `receipt_repo.get_receipt`).

**Acceptance criteria (Phase A):**
1. ~~`train_automl` accepts all eight algorithms~~ — ✅ done 2026-12-02; covered by `tests/test_ml_advertised_algorithms.py`. No advertised value raises `UNSUPPORTED_ALGORITHM`.
2. `model_id` travels from `ml_engine.train_model` through the `train_automl` observation (✅ done 2026-12-02) to `predict_model` in a single Copilot conversation (pending).
3. An imbalanced dataset produces a model that reports `class_weight`/resampling provenance in its receipt and whose balanced accuracy is computed on the resampled-or-weighted model, not the unweighted one.
4. `explain_model` is reachable by natural language ("why is this customer churn risk high") with no `analysis_type` error.
5. `forecast_timeseries` supports exactly one implementation path for each model family (no duplicate Holt operator).
6. Every Phase A tool emits a typed artifact that Section 4's router can send to a specific section.
7. `pytest tests/ -k "phase_a or all_copilot_tools"` exits 0.

---

### Phase B — Artifact typing & UI routing contract (P0 gap G-08, G-22)

**Goal:** every artifact declares what it is, and every declared type has exactly one destination. This is the phase that makes Phases C–G *visible* rather than merely computable.

| # | Work item | Files | Effort |
| :-- | :-- | :-- | :-- |
| B1 | Canonical artifact-type registry (single Python enum + JSON schema of payload keys per type) | new `backend/core/artifact_types.py` | S |
| B2 | Every DS tool returns an explicit `type` (today only 7 do: `copilot_tools.py:2187,3048,3105,3219,3330,3480,3505`) | change `copilot_tools.py` | M |
| B3 | Router table in the UI keyed on `artifact_type`, replacing the two hard-coded branches at `App.jsx:816,822` | change `src/App.jsx` (`handleOpenArtifact`), `src/utils/runStreamClient.js` | M |
| B4 | `ResultPanel` gains an explicit initial-tab prop (`tables`/`charts`/`metrics`) so a chart artifact lands on Charts, not Tables | change `src/components/ResultPanel.jsx:615` | S |
| B5 | Mutating artifacts trigger `fetchTableData` + dataset-version refresh (the plumbing already exists: `App.jsx` `fetchDatasetVersions`, `SET_ARTIFACTS` in `workflowStore.js:30`) | change `src/App.jsx`, `src/state/workflowStore.js` | S |
| B6 | Receipt linkage: any artifact carrying `receipt_id` offers "Open receipt" → `ReceiptsModal` (today only `type:"receipt"` does) | change `App.jsx:822`, `ResultPanel.jsx` | S |
| B7 | Chart preference: interactive `plotly_spec` renders before static `plot_image`; PNG remains the fallback and the zoom/export source | change `ResultPanel.jsx:236,834` | S |

**Effort:** M overall. **Dependencies:** none.

**Adversarial tests (`tests/test_artifact_routing_contract.py`):** artifact with unknown `type` → `unsupported: true`, never silently dropped; artifact with `table` as list-of-records vs `{columns,rows}` (`runStreamClient.js:440-449` handles both) — assert both normalise; artifact with `receipt_id` pointing at a non-existent receipt → UI must show an error, not an empty modal; artifact with 0 rows and 0 columns must still route (empty-state), not throw; a `report` artifact must never be pushed into `SET_EXECUTION` (that would show a report inside Results).

**Acceptance:** a screenshot-equivalent assertion per type (type → expected `activeModule` / `centerBottomTab` / `ResultPanel` tab) covered by a JS unit test, plus a manual matrix in Section 4.3 executed once per release.

---

### Phase C — Causal inference & experimentation rigor (G-09, G-10)

**Goal:** answer "did X cause Y" on observational data and "can I stop the test early" without lying.

| # | Work item | Files | Effort |
| :-- | :-- | :-- | :-- |
| C1 | Difference-in-differences + event-study (two-way fixed effects via `statsmodels` OLS with dummies; parallel-trends pre-test; clustered SE) | new `backend/ds_engine/causal_engine.py` | M |
| C2 | Propensity-score matching (logistic on observed covariates, 1:1 nearest neighbour with caliper, balance table with standardised mean differences, ATT estimate + bootstrap CI) | same file | M |
| C3 | Sequential testing: mSPRT and group-sequential alpha-spending, "peek" correction, stopping boundary table | new `backend/ds_engine/sequential_testing.py`; extend `ABExperimentOperator` (`industry_ds_operators.py:790`) | M |
| C4 | CUPED variance reduction (pre-period covariate adjustment) for A/B | extend `industry_ds_operators.py` | S |

**Proposed tools:**

| Tool | Args | Artifact `type` | Payload keys | UI |
| :-- | :-- | :-- | :-- | :-- |
| `causal_inference` | `design: Literal["did","psm","event_study"]`, `outcome_column`, `treatment_column`, `time_column`, `post_period: str \| int`, `covariates: List[str]`, `cluster_column: Optional[str]`, `caliper: float = 0.05`, `bootstrap_iters: int = 200` | `causal_estimate` | `table` (estimates + CI), `balance_table`, `plotly_spec` (parallel trends / love plot), `code`, `receipt_id`, `assumption_checks: Dict`, `point_estimate`, `ci_low`, `ci_high`, `n_treated`, `n_control` | Results ▸ Metrics + ▸ Charts + Reporting Studio (`causal_diagnostics` section already exists, `report_generator.py:346`) |
| `ab_experiment` (extended) | existing + `action="sequential"`, `looks: int`, `spending: Literal["obrien_fleming","pocock"]` | `experiment_result` | `table`, `boundaries`, `plotly_spec`, `receipt_id`, `stopping_recommendation` | Results ▸ Charts + Reporting Studio (`experimentation` section) |

**Dependencies:** statsmodels (pinned). **Adversarial tests:** no pre-period → refuse; treatment column with 1 level; post-period covering 100 % of rows; propensity overlap = 0 (must report `NO_OVERLAP` rather than extrapolate); sequential look schedule with 0 looks; DiD with non-parallel pre-trends (must flag, not hide).
**Acceptance:** every estimate carries an explicit `assumptions` block and a `design` label; no tool returns a causal claim without either randomisation provenance or an assumption check table.
**Effort:** L.

---

### Phase D — Unsupervised breadth & text analytics (G-11, G-12)

**Goal:** cover segmentation/taxonomy problems and the entire "my data is text" class.

| # | Work item | Files | Effort |
| :-- | :-- | :-- | :-- |
| D1 | Density / hierarchy / mixture clustering + internal validation (silhouette, Davies-Bouldin, Calinski-Harabasz, bootstrap stability) | extend `operators/ml.py`, `ds_engine/unsupervised_engine.py` | M |
| D2 | Manifold embedding for exploration (t-SNE; PCA already there) | extend `operators/dimred.py` | S |
| D3 | Text analytics operator: text column profiling, TF-IDF top terms per class, n-gram tables, log-odds term lift, length/punctuation stats, duplicate-near-duplicate detection | new `backend/ds_engine/operators/text.py` | L |
| D4 | Text→features bridge so `train_automl` accepts a text column (hashing vectorizer inside the preprocessor, leakage-safe) | change `ml_engine.build_preprocessor` | M |

**Proposed tools:** `cluster_data` (extended: `algorithm: Literal["kmeans","dbscan","hierarchical","gmm"]`, `eps`, `min_samples`, `linkage`, `validate: bool`), `embed_data` (`method: Literal["pca","tsne"]`, `perplexity`), `analyze_text` (`text_column`, `label_column: Optional[str]`, `top_k: int = 20`, `min_df: int = 2`, `ngram_range: [1,2]`, `method: Literal["tfidf_terms","class_lift","profile"]`).

| Artifact `type` | Payload keys | UI |
| :-- | :-- | :-- |
| `clustering` | `table`, `plotly_spec` (2-D projection), `metrics` (silhouette/DB/CH), `stability`, `code`, `receipt_id` | Results ▸ Charts + ▸ Metrics |
| `text_analysis` | `table` (terms/lift), `plotly_spec` (bar), `profile` (docs, vocab, sparsity), `code`, `receipt_id` | Results ▸ Tables + ▸ Charts |

**Dependencies:** scikit-learn only. **Adversarial tests:** single-cluster data (k=1), all-identical text column, empty strings/emoji/RTL/CJK, 200 k distinct tokens on 500 rows (perf guard), label column with 50 classes.
**Acceptance:** text features never leak the label (vectorizer fit inside the sklearn `Pipeline`); clustering validation numbers reproduce on a fixed seed.
**Effort:** L.

---

### Phase E — Graph / network analytics (G-13)

**Goal:** cover relational-topology problems without importing a graph library.

| # | Work item | Files | Effort |
| :-- | :-- | :-- | :-- |
| E1 | Edge-list → `scipy.sparse` adjacency; degree, components (union-find), PageRank (power iteration, tolerance-based), betweenness approximation (sampled Brandes), clustering coefficient, community detection by label propagation | new `backend/ds_engine/graph_engine.py`, new `backend/ds_engine/operators/graph.py` | L |
| E2 | Graph artifacts rendered with the existing Plotly spec contract (`scatter` with edge segments) so no new renderer is needed | reuse `build_visualization_spec` | S |

**Tool:** `analyze_graph` — args `source_column`, `target_column`, `weight_column: Optional[str]`, `analysis: Literal["centrality","communities","components","neighbors"]`, `entity: Optional[str]`, `top_k: int = 20`, `max_iterations: int = 100`, `damping: float = 0.85`.
**Artifact `type`:** `graph_analysis` — `table` (node rankings), `plotly_spec`, `metrics` (n_nodes, n_edges, density, n_components, modularity), `code`, `receipt_id`.
**UI:** Results ▸ Charts + ▸ Tables.
**Dependencies:** scipy (pinned). **Adversarial tests:** self-loops, duplicate edges, isolated nodes, 1 M edges (perf guard with `max_iterations` cap), non-existent columns, single-node graph (must not divide by zero in density).
**Acceptance:** PageRank sums to 1 ± 1e-6; components count matches a brute-force reference on 1 000 random graphs.
**Effort:** L.

---

### Phase F — Geospatial & optimization (G-14, G-16)

**Goal:** cover location-based and allocation problems with zero heavy geospatial stack.

| # | Work item | Files | Effort |
| :-- | :-- | :-- | :-- |
| F1 | Geospatial operator: lat/lon validation (range, null, swapped-axis detection), haversine matrix, grid/geohash bucketing, radius aggregation, spherical KMeans, `scattergeo`/choropleth spec builder | new `backend/ds_engine/geospatial_engine.py`, new `operators/geospatial.py` | L |
| F2 | Optimization operator: LP / transportation / assignment via `scipy.optimize.linprog` (HiGHS), knapsack via DP, sensitivity/duals surfaced; infeasibility explained (which constraint) | new `backend/ds_engine/optimization_engine.py` | M |

**Tools:** `geo_analyze` (`lat_column`, `lon_column`, `analysis: Literal["cluster","radius","grid_aggregate","distance_matrix"]`, `k`, `radius_km`, `grid_deg`, `value_column`), `solve_optimization` (`problem: Literal["lp","transportation","assignment","knapsack"]`, `objective`, `constraints`, `supply`, `demand`, `cost_matrix_column`).
**Artifact types:** `geo_analysis`, `optimization_result` — both `{table, plotly_spec, metrics, code, receipt_id}`; `optimization_result` adds `optimal_value`, `binding_constraints`, `duals`, `infeasibility_reason`.
**UI:** Results ▸ Charts + ▸ Metrics + Reporting Studio.
**Dependencies:** scipy (pinned). **Adversarial tests:** lat=91 / lon=200 (must refuse), swapped axis heuristic, all null coordinates, infeasible transportation (must return `INFEASIBLE` + the violated constraint, never a zero-cost fake solution), unbounded LP.
**Acceptance:** no optimization result is ever returned when the solver status ≠ optimal; geo clusters never emit NaN centroids.
**Effort:** L.

---

### Phase G — Deferred / explicitly out of scope for now (G-18, G-19)

| Item | Decision | Rationale |
| :-- | :-- | :-- |
| Deep learning training (torch/tf) | **Non-goal** | ~2.5 GB install, CUDA variance, CPU-only means 30+ min fits that break the "interactive analyst" contract |
| Computer vision / OCR | **Non-goal** | Same, plus label-annotation UI is a product of its own |
| Real-time streaming windows | **Non-goal** | Out-of-core batch already covers 5–50 GB (`streaming_engine.py:1-14`); true streaming needs a broker |
| Bayesian inference (PyMC/Stan) | **Optional, P2** | Conjugate models in numpy are safe; a compiled sampler is not offline-shippable |
| Recommenders | **Optional, P2** | Item-item cosine + popularity covered inside Phase F budget if demand appears |
| ONNX inference | **Boundary, not a feature** | Allow scoring a user-supplied ONNX via CPU-only runtime as a *file* operation; never train |

---

## Section 4 — UI routing contract

### 4.1 Current mechanism (verified)

```
tool handler returns (observation, artifacts)
        └─ artifacts includes "type" for only 7 tools:
           sql_result  copilot_tools.py:2187   (query_sql)
           analysis    copilot_tools.py:3048   (run_statistical_analysis)
           forecast    copilot_tools.py:3105   (forecast_timeseries)
           ml_model    copilot_tools.py:3219   (train_automl)
           chart       copilot_tools.py:3330   (generate_chart)
           report      copilot_tools.py:3480   (generate_report)
           receipt     copilot_tools.py:3505   (export_receipt)

copilot_agent.py:1220 `_record_artifact` → :1412 yield {"type":"artifact","artifacts":safe_art}
api/chat.py:2644-2679        → register_artifact(artifact_type = art.get("type") or "result")
core/run_events.py:238       → writes art_<run>_<hex>.json, returns artifact_id
SSE: artifact_created        → src/App.jsx:974 → handleOpenArtifact(ev.artifact_id)
GET /api/artifacts/{id}      → backend/api/chat.py:2939
artifactDocToPresentation    → src/utils/runStreamClient.js:435  (artType at :438)
handleOpenArtifact           → src/App.jsx:804
```

Existing routing branches:

| Condition | Effect | Evidence |
| :-- | :-- | :-- |
| `artifact_type === 'report'` | `setActiveModule('reports')` → ReportingStudio | `App.jsx:816` |
| `artifact_type === 'receipt' && receipt_id` | fetch `/api/receipts/{id}` → `handleOpenReceiptModal(...)` | `App.jsx:822-840`, modal at `:2164`, state at `:104` |
| `reproducible_code` present | `SET_CODE` → Code editor (`codeVersion`, `workflowStore.js:28`) | `App.jsx:843` |
| tables / plot / metrics present | `SET_EXECUTION` + `setCenterBottomTab('results')` → ResultPanel | `App.jsx:845-847`, panel at `:1619` |

Everything else collapses into ResultPanel, and ResultPanel opens on its first tab (`ResultPanel.jsx:615`), so a pure chart or pure metrics artifact can land on an empty Tables tab. Nothing refreshes the dataset table after a mutating tool.

### 4.2 Target routing table (the contract Phases A–F must implement)

| Artifact `type` | Destination section | Exact hook to extend |
| :-- | :-- | :-- |
| `analysis` | ResultPanel ▸ Summary + Charts (plotly first) + Tables | `App.jsx:846` `SET_EXECUTION`; add `resultFocus: 'charts'` |
| `sql_result` | ResultPanel ▸ Tables (+ Code editor for SQL) | `SET_EXECUTION` + `SET_CODE` (`copilot_tools.py:2191` already ships `code`) |
| `chart` | ResultPanel ▸ Charts, focus that tab | `App.jsx:845` → new `SET_RESULT_FOCUS` action in `workflowStore.js` |
| `forecast` | ResultPanel ▸ Charts (PI band) + ▸ Metrics (MAE/RMSE/MAPE vs baseline) | same |
| `ml_model` | ResultPanel ▸ Metrics (leaderboard + CV) + Model Registry row | new `SET_MODEL_CARD`; leaderboard already in `ml_model.table` (`copilot_tools.py:3219`) |
| `model_list` | ResultPanel ▸ Tables (Model Registry view) | new artifact type; reuse table renderer |
| `predictions` | Dataset table (new result dataset) + Results ▸ Tables | `SET_ACTIVE_DATASET` + `fetchTableData`; backend `api/datasets.py:1193` |
| `dataset_mutation` | Dataset table (refresh + focus) + Results ▸ Tables | `fetchDatasetVersions` + `fetchTableData` (`App.jsx`) |
| `explanation` | ResultPanel ▸ Charts (importance bar) + ▸ Tables | `SET_EXECUTION` + `resultFocus:'charts'` |
| `causal_estimate` | ResultPanel ▸ Metrics + ▸ Charts; also pushed to Reporting Studio `causal_diagnostics` | `App.jsx:816` pattern (`setActiveModule('reports')` only when the user asks) |
| `experiment_result` | ResultPanel ▸ Metrics (lift/CI/guardrails) + Reporting Studio `experimentation` | `report_generator.py:333` section id |
| `power_report` | ResultPanel ▸ Metrics (power curve as plotly) | `SET_EXECUTION` |
| `clustering` / `text_analysis` / `graph_analysis` / `geo_analysis` | ResultPanel ▸ Charts + ▸ Tables | `SET_EXECUTION` + `resultFocus` |
| `optimization_result` | ResultPanel ▸ Metrics (optimal value, duals, binding constraints) | `SET_EXECUTION` |
| `report` | Reporting Studio | `App.jsx:816` (already correct) |
| `receipt` | ReceiptsModal | `App.jsx:822` (already correct) |
| `audit` (PII scan / ledger) | ResultPanel ▸ Tables + ReceiptsModal link when `receipt_id` present | new type; `App.jsx:822` pattern |

### 4.3 Implementation rules (to avoid a second hard-coded fork)

1. **One registry.** `backend/core/artifact_types.py` exports `ARTIFACT_TYPES: Dict[str, ArtifactSpec]` where each spec lists required payload keys. `register_artifact` (`run_events.py:238`) validates against it; an unknown type is stored with `status:"unsupported"` rather than dropped.
2. **Types, not guesses.** Every DS handler must return an explicit `type`. `chat.py:2664`'s `or "result"` default stays as a safety net but a lint test asserts no DS tool falls through to it.
3. **One router.** A `ROUTES` map in `App.jsx` (`artifact_type → handler`) replaces the `if` chain at `:816/:822`. Adding a capability must never require touching `handleOpenArtifact` again.
4. **Focus, not just render.** `SET_EXECUTION` gains a `focus` field consumed by `ResultPanel`'s initial-tab logic (`:615`).
5. **Dataset freshness.** `dataset_mutation` and `predictions` must call `fetchTableData(activeDatasetId)` and `fetchDatasetVersions(dsId)`; the endpoints exist (`api/datasets.py:991` (`GET /data`), `:1302` (`versions`)).
6. **Receipt affordance everywhere.** Any artifact carrying `receipt_id` renders an "Open receipt" control wired to `handleOpenReceiptModal` (`App.jsx:104`), not only `type:"receipt"`.
7. **Static vs interactive.** `plotly_spec` wins when present (`runStreamClient.js:453`), `plot_image` is the fallback and the zoom source (`PlotZoomModal`).

---

## Section 5 — Non-goals, risks, and definition of done

### 5.1 Non-goals (deliberate, documented, testable)

| Non-goal | Why | Guard that keeps it true |
| :-- | :-- | :-- |
| Training deep-learning models in-app | GPU absence; multi-GB wheels destroy the offline installer; minutes-long fits break interactivity | `requirements.txt` must never gain `torch`/`tensorflow`; a CI check asserts their absence |
| Real-time streaming ingestion | No broker in an air-gapped desktop app; out-of-core batch already handles 5–50 GB | `streaming_engine.py` remains an I/O strategy layer only |
| Cloud model calls as a *default* path | Air-gap default (`air_gap_mode`, `network_policy_manager`); every outbound call is audited and PII-redacted | `web_search`/`fetch_web_page` already fail closed with `AIRGAP_BLOCKED` (`copilot_tools.py:4431-4436`) |
| Auto-installing analyses that hard-code column names or thresholds | Violates the zero-hardcoding rule; every operator grounds against the live schema | `dataset_grounding.py`, `_resolve_columns_exist` (`copilot_tools.py:789`) |
| Silent fallbacks when a method fails | Would corrupt the receipt chain's meaning | `registry.py:116-141` returns `UNSUPPORTED_OPERATION` instead of degrading; `backend/core/error_contract.py` keeps error shapes uniform |

### 5.2 Risks

| Risk | Impact | Mitigation |
| :-- | :-- | :-- |
| **3B planner limits** — default `qwen2.5:3b-instruct` (`ollama_service.py:18`) | Tool-arg hallucination rises with catalog size; 43 → 60+ tools will stress selection. `select_copilot_tools` already caps at 14 and pins 8 (`copilot_tools.py:4740-4749`), and `_TOOL_DEPENDENCIES` (`:4705`) forces prerequisites | Keep tool *names* semantically distinct; add each new tool to `_TOOL_DEPENDENCIES`; require `profile_dataset` before modelling; extend the TF-IDF/bridge path (`copilot_tools.py:4772`, `:4783`) for every new capability; never let the catalog exceed ~65 tools without retiring merged ones |
| **Schema-arg drift** between LLM output and pydantic models | Runtime `VALIDATION` failures that read as product bugs | Every new args model uses `_CopilotArgModel` with `Literal` enums and `_normalize_aliases` validators (pattern at `copilot_tools.py:256-266`) |
| **Duplicate analysis paths** (two forecasters, two explainability surfaces) | Inconsistent numbers for the same question — the worst failure mode for a "governed" product | Phase A6 and G-21 explicitly collapse duplicates; add a test asserting one implementation per capability family |
| **Large-artifact payloads** through SSE | UI jank, memory spikes | `_df_to_table_artifact` already caps rows (`copilot_tools.py:647`, 50/200); new artifact types must respect the same cap and never embed `updated_df` in the artifact (it is stripped at `copilot_agent.py:1222`) |
| **License drift** when adding packages | Enterprise distribution blocker | Preferred set is already commercially clean (BSD/MIT/Apache). Any addition needs a license check; `shap` (MIT) is acceptable, `PyMC`/CUDA stacks are not |
| **Security regressions from new tools** | A new tool that writes files or SQL would bypass hardening | All SQL keeps going through `GovernedSQLOperator` + `sql_validator` (`operators/sql.py:30-60`); workspace mutations keep using `_resolve_mutation_path` (`copilot_tools.py:3512`) and the `is_destructive_tool_call` path (`:4682`) |
| **UI routing regressions** | Silent mis-display of correct math | One assertion per artifact type in a routing test; the matrix in 4.2 becomes the release checklist |

### 5.3 Definition of done — checklist applied to **every** phase

- [ ] New capability exists as a **typed operator** registered in `TypedOperatorRegistry` and reachable through exactly one tool in `COPILOT_TOOL_CATALOG`.
- [ ] Tool args are a `_CopilotArgModel` with `Literal` enums, explicit units, and alias normalisation.
- [ ] Handler resolves every column via `_resolve_columns_exist` / `_resolve_column_name` and fails closed with a machine-readable `error_code`.
- [ ] Failure modes are enumerated and tested (empty frame, single class, all-null column, 1-row input, duplicate keys, 10⁶ rows, wrong dtype).
- [ ] An `ExecutionReceipt` is written for every invocation that produces a result (`_record_mutation_provenance`, `create_execution_receipt`), and the receipt id appears in the observation **and** the artifact.
- [ ] `written_finding` is a deterministic sentence (no LLM prose) and `reproducible_code` regenerates the number.
- [ ] Artifact carries an explicit `type` from `ARTIFACT_TYPES` with the documented payload keys, and Section 4.2 routes it to exactly one section.
- [ ] Result verification covers the new operator (`result_verification_registry.py`) — numerical oracles where a closed form exists.
- [ ] Adversarial pytest file added; `pytest -q tests/` exits 0; no test weakens a production assertion.
- [ ] No new dependency, or a pinned, offline-installable, CPU-only, license-checked one recorded in `requirements.txt`.
- [ ] Method documented in `docs/ANALYTICAL_METHOD_SELECTION_MATRIX.md` (row added) and in `docs/PROFESSIONAL_DS_DECISION_BOUNDARY_MATRIX.md` (boundary class A/B/C assigned).
- [ ] Copilot can reach it from natural language: one prompt in `tests/` asserts the intended tool is selected by `select_copilot_tools`.
- [ ] Reporting Studio picks it up in the correct section (`report_generator.py`) when it is evidence-bearing, and correctly *stays silent* when it is not.

### 5.4 Suggested sequencing summary

| Phase | Theme | Effort | Unlocks (domains → coverage) |
| :-- | :-- | :--: | :-- |
| A | Tabular hardening | L | ML 55→80, imbalance 12→85, tuning 0→80, explainability 30→80, power 30→80, lifecycle 45→75, imputation 45→80, TS 45→70 |
| B | Artifact routing | M | every artifact lands correctly; unblocks visibility of C–F (viz 55→75) |
| C | Causal & experiments | L | causal 15→70, A/B 65→90, sequential 0→80 |
| D | Unsupervised & text | L | unsupervised 45→85, NLP 3→70 |
| E | Graph analytics | L | graph 0→75 |
| F | Geospatial & optimization | L | geo 0→70, OR 5→70, recommender 0→30 |
| G | Deferred boundaries | — | DL/CV/streaming stay 0 **with documented reasons** |

Projected after A–F: **≈ 66 % across all 32 tracked domains** (2 120 / 32), **≈ 77 %** if the five permanent non-goals (Bayesian, CV, streaming, DL, recommender-deep) are excluded from the denominator (2 088 / 27), and **≈ 80 % of the tabular core** (90/78/80/80/70). Recompute both numbers whenever a domain score changes — the arithmetic is the audit trail.