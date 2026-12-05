"""
DataPilot OS — Deterministic Typed Operators: PCA and explainability operators.
Split from the original typed_operators module; behaviour is unchanged.
"""

import io
import re
import base64
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field

from backend.ds_engine.intent_schema import (
    AnalysisIntentV2, CorrelationSpec, TaskFamily, FilterSpec, FilterOperator,
    ExecutionManifest, VisualizationSpec, TimeContext
)
from backend.ds_engine.dataset_profiler import DatasetProfile, DatasetProfiler
from backend.ds_engine.time_frequency import canonicalize_pandas_frequency

logger = logging.getLogger(__name__)

from backend.ds_engine.operators.base import (
    BaseTypedOperator, OperatorOutput, _event_predicate_value_required,
)

class PCADimensionalityReductionOperator(BaseTypedOperator):
    """Principal Component Analysis (PCA)."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        if not intent.subjects:
            return OperatorOutput(
                status="FAILED",
                error_code="SUBJECT_COLUMNS_REQUIRED",
                error_message="PCA dimensionality reduction requires explicit numerical subject columns.",
                manifest=ExecutionManifest(
                    operator="pca_dimensionality_reduction",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        subjects = [c for c in intent.subjects if c in df.columns and c in num_cols]

        if len(subjects) < 2:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_NUMERIC_COLUMNS",
                error_message="PCA dimensionality reduction requires at least 2 numerical columns.",
                manifest=ExecutionManifest(
                    operator="pca_dimensionality_reduction",
                    columns_used=subjects,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        clean_df = df[subjects].dropna()
        if len(clean_df) < 2:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_DATA",
                error_message="PCA requires at least 2 valid data rows.",
                manifest=ExecutionManifest(
                    operator="pca_dimensionality_reduction",
                    columns_used=subjects,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        tool_args = getattr(intent, "arguments", {}) or {}
        n_components = tool_args.get("n_components")
        if n_components is None:
            return OperatorOutput(
                status="FAILED",
                error_code="N_COMPONENTS_REQUIRED",
                error_message="PCA dimensionality reduction requires an explicit n_components parameter.",
                manifest=ExecutionManifest(
                    operator="pca_dimensionality_reduction",
                    columns_used=subjects,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        max_allowed_components = min(len(clean_df), len(subjects))
        if not isinstance(n_components, int) or isinstance(n_components, bool) or n_components < 1 or n_components > max_allowed_components:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_COMPONENT_COUNT",
                error_message=f"n_components must be an integer between 1 and {max_allowed_components} for the supplied data.",
                manifest=ExecutionManifest(
                    operator="pca_dimensionality_reduction",
                    columns_used=subjects,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        scaling = tool_args.get("scaling", "standard")
        if scaling not in {"standard", "none"}:
            return OperatorOutput(
                status="FAILED",
                error_code="SCALING_REQUIRED",
                error_message="PCA requires scaling='standard' or scaling='none'.",
                manifest=ExecutionManifest(
                    operator="pca_dimensionality_reduction",
                    columns_used=subjects,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        scaled = StandardScaler().fit_transform(clean_df) if scaling == "standard" else clean_df.to_numpy(dtype=float)
        pca = PCA(n_components=n_components)
        components = pca.fit_transform(scaled)

        var_ratio = pca.explained_variance_ratio_
        cum_var = np.cumsum(var_ratio)

        res_records = []
        for i in range(n_components):
            res_records.append({
                "component": f"PC{i+1}",
                "explained_variance_ratio": round(float(var_ratio[i]), 4),
                "cumulative_variance_ratio": round(float(cum_var[i]), 4)
            })

        res_df = pd.DataFrame(res_records)

        loadings = [
            {
                "component": f"PC{i+1}",
                **{subj: round(float(pca.components_[i, j]), 4) for j, subj in enumerate(subjects)}
            }
            for i in range(n_components)
        ]

        plt.figure(figsize=(8, 4))
        plt.bar(range(1, n_components + 1), var_ratio * 100, alpha=0.7, color="#6366f1", label="Individual Variance")
        plt.step(range(1, n_components + 1), cum_var * 100, where="mid", color="#ef4444", label="Cumulative Variance")
        plt.xlabel("Principal Component")
        plt.ylabel("Percentage of Variance Explained (%)")
        plt.title("PCA Explained Variance (Scree Plot)")
        plt.legend(loc="best")
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close()
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode("utf-8")

        manifest = ExecutionManifest(
            operator="pca_dimensionality_reduction",
            columns_used=subjects,
            statistics_computed=["explained_variance_ratio", "cumulative_variance", "loadings"],
            chart_type="bar",
            row_count_in=len(df),
            row_count_out=len(res_df),
            assumptions=[f"Declared scaling={scaling}"]
        )

        finding = f"Performed PCA on `{len(subjects)}` features with `{scaling}` scaling. First **{n_components} components** explain **{cum_var[-1]*100:.2f}%** of total variance (PC1: {var_ratio[0]*100:.1f}%)."

        code = (
            "# DataPilot DS Engine: PCA Dimensionality Reduction\n"
            "from sklearn.decomposition import PCA\n"
            "from sklearn.preprocessing import StandardScaler\n"
            f"subjects = {repr(subjects)}\n"
            f"n_components = {n_components!r}\n"
            f"scaling = {scaling!r}\n"
            "result_df = df[subjects].dropna().copy()\n"
            "X = StandardScaler().fit_transform(result_df) if scaling == 'standard' else result_df.to_numpy(dtype=float)\n"
            "pca = PCA(n_components=n_components)\n"
            "transformed = pca.fit_transform(X)\n"
            "print('Explained Variance Ratio:', pca.explained_variance_ratio_)\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={
                "records": res_df.to_dict(orient="records"),
                "columns": list(res_df.columns),
                "row_count": len(res_df),
                "explained_variance_ratio": [round(float(v), 4) for v in var_ratio],
                "cumulative_variance_ratio": [round(float(c), 4) for c in cum_var],
                "explained_variance": [round(float(v), 4) for v in pca.explained_variance_],
                "singular_values": [round(float(s), 4) for s in pca.singular_values_],
                "feature_loadings": loadings,
                "n_components": n_components,
                "scaling": scaling,
                "projections": pd.DataFrame(components, columns=[f"PC{i+1}" for i in range(n_components)]).to_dict(orient="records")
            },
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            written_finding=finding,
            reproducible_code=code
        )


class FeatureExplainabilityOperator(BaseTypedOperator):
    """Held-out permutation importance over explicitly assigned column roles."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder

        args = intent.arguments or {}
        target_col = intent.target_column or args.get("target_column") or args.get("target")

        if not target_col or target_col not in df.columns:
            return OperatorOutput(
                status="FAILED",
                error_code="TARGET_COLUMN_REQUIRED",
                error_message="Feature explainability requires an explicit target column.",
                manifest=ExecutionManifest(
                    operator="feature_explainability",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        feature_cols = args.get("feature_columns") or args.get("features") or args.get("columns") or []
        if isinstance(feature_cols, str):
            feature_cols = [feature_cols]
        feature_cols = list(dict.fromkeys(feature_cols))
        if not feature_cols:
            return OperatorOutput(
                status="FAILED",
                error_code="FEATURE_COLUMNS_REQUIRED",
                error_message="Feature explainability requires explicit predictor feature columns.",
                manifest=ExecutionManifest(
                    operator="feature_explainability",
                    columns_used=[target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        if target_col in feature_cols:
            return OperatorOutput(
                status="FAILED", error_code="TARGET_LEAKAGE_RISK",
                error_message="The target column cannot also be used as an explanatory feature.",
                manifest=ExecutionManifest(operator="feature_explainability", columns_used=[target_col] + feature_cols, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        missing = [column for column in feature_cols if column not in df.columns]
        if missing:
            return OperatorOutput(
                status="FAILED", error_code="COLUMN_NOT_FOUND",
                error_message=f"Feature column(s) {missing} not found in dataset.",
                manifest=ExecutionManifest(operator="feature_explainability", columns_used=[target_col] + feature_cols, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        task_type = args.get("task_type")
        method = args.get("method")
        if task_type not in {"classification", "regression"} or method != "permutation_importance":
            return OperatorOutput(
                status="FAILED", error_code="EXPLAINABILITY_CONTRACT_REQUIRED",
                error_message="Feature explanation requires explicit task_type and method='permutation_importance'.",
                manifest=ExecutionManifest(operator="feature_explainability", columns_used=[target_col] + feature_cols, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        clean_df = df[[target_col] + feature_cols].dropna(subset=[target_col]).copy()
        X = clean_df[feature_cols]
        y = clean_df[target_col]
        if len(clean_df) < 10:
            return OperatorOutput(
                status="FAILED", error_code="INSUFFICIENT_DATA",
                error_message="Feature explanation requires at least 10 rows with a non-missing target.",
                manifest=ExecutionManifest(operator="feature_explainability", columns_used=[target_col] + feature_cols, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        if task_type == "classification" and y.nunique(dropna=True) < 2:
            return OperatorOutput(
                status="FAILED", error_code="INSUFFICIENT_TARGET_CLASSES",
                error_message="Classification explanation requires at least two observed target classes.",
                manifest=ExecutionManifest(operator="feature_explainability", columns_used=[target_col] + feature_cols, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        if task_type == "regression" and not pd.api.types.is_numeric_dtype(y):
            return OperatorOutput(
                status="FAILED", error_code="TARGET_COLUMN_NOT_NUMERIC",
                error_message=f"Regression explanation target '{target_col}' must be numeric.",
                manifest=ExecutionManifest(operator="feature_explainability", columns_used=[target_col] + feature_cols, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        numeric = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical = [column for column in feature_cols if column not in numeric]
        transformers = []
        if numeric:
            transformers.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric))
        if categorical:
            transformers.append(("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical))
        model = RandomForestClassifier(n_estimators=100, random_state=42) if task_type == "classification" else RandomForestRegressor(n_estimators=100, random_state=42)
        stratify = y if task_type == "classification" and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=stratify)
        pipeline = Pipeline([("preprocess", ColumnTransformer(transformers)), ("model", model)])
        pipeline.fit(X_train, y_train)
        measured = permutation_importance(pipeline, X_test, y_test, n_repeats=10, random_state=42, n_jobs=1)
        importances = measured.importances_mean
        importance_std = measured.importances_std
        held_out_score = float(pipeline.score(X_test, y_test))

        imp_df = pd.DataFrame({"feature": feature_cols, "importance": importances, "importance_std": importance_std}).sort_values(by="importance", ascending=False)

        plt.figure(figsize=(8, 4.5))
        plt.barh(imp_df["feature"].head(10)[::-1], imp_df["importance"].head(10)[::-1], color="#6366f1", edgecolor="black")
        plt.xlabel("Feature Importance Score")
        plt.title(f"Feature Importance for Target: {target_col}")
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close()
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode("utf-8")

        manifest = ExecutionManifest(
            operator="feature_explainability",
            columns_used=[target_col] + feature_cols,
            statistics_computed=["held_out_score", "permutation_importance_mean", "permutation_importance_std", "feature_rankings"],
            chart_type="bar",
            row_count_in=len(df),
            row_count_out=len(imp_df)
        )

        finding = f"Computed held-out permutation importance for `{target_col}` (model score `{held_out_score:.4f}`). Top selected feature: `{imp_df['feature'].iloc[0]}` (mean score decrease `{imp_df['importance'].iloc[0]:.4f}`)."

        code = (
            "# DataPilot DS Engine: held-out permutation importance\n"
            "import pandas as pd\n"
            "from sklearn.compose import ColumnTransformer\n"
            "from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor\n"
            "from sklearn.impute import SimpleImputer\n"
            "from sklearn.inspection import permutation_importance\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import OneHotEncoder\n"
            f"target_col = {target_col!r}\n"
            f"features = {repr(feature_cols)}\n"
            f"task_type = {task_type!r}\n"
            "work = df[[target_col] + features].dropna(subset=[target_col]).copy()\n"
            "X, y = work[features], work[target_col]\n"
            "if len(work) < 10: raise ValueError('Feature explanation requires at least 10 rows with a non-missing target')\n"
            "if task_type == 'classification' and y.nunique(dropna=True) < 2: raise ValueError('Classification explanation requires at least two target classes')\n"
            "if task_type == 'regression' and not pd.api.types.is_numeric_dtype(y): raise TypeError(f'Regression target {target_col!r} must be numeric')\n"
            "numeric = X.select_dtypes(include='number').columns.tolist()\n"
            "categorical = [column for column in features if column not in numeric]\n"
            "transformers = []\n"
            "if numeric: transformers.append(('numeric', Pipeline([('impute', SimpleImputer(strategy='median'))]), numeric))\n"
            "if categorical: transformers.append(('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), categorical))\n"
            "estimator = RandomForestClassifier(n_estimators=100, random_state=42) if task_type == 'classification' else RandomForestRegressor(n_estimators=100, random_state=42)\n"
            "stratify = y if task_type == 'classification' and y.value_counts().min() >= 2 else None\n"
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=stratify)\n"
            "pipeline = Pipeline([('preprocess', ColumnTransformer(transformers)), ('model', estimator)])\n"
            "pipeline.fit(X_train, y_train)\n"
            "measured = permutation_importance(pipeline, X_test, y_test, n_repeats=10, random_state=42)\n"
            "result_df = pd.DataFrame({'feature': features, 'importance': measured.importances_mean, 'importance_std': measured.importances_std}).sort_values(by='importance', ascending=False)\n"
            "print(result_df)\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": imp_df.to_dict(orient="records"), "columns": list(imp_df.columns), "row_count": len(imp_df)},
            dataframe=imp_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            written_finding=finding,
            reproducible_code=code
        )
