"""
DataPilot OS — Deterministic Typed Operators: Supervised ML and clustering operators.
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

class SupervisedMLOperator(BaseTypedOperator):
    """Typed RandomForest supervised learning with schema-preserving preprocessing."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict, KFold, StratifiedKFold
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.dummy import DummyClassifier, DummyRegressor
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.metrics import (
            accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, r2_score, mean_squared_error, mean_absolute_error, confusion_matrix,
            brier_score_loss, average_precision_score
        )

        target_col = intent.target_column if intent.target_column in df.columns else None
        if intent.target_column is None and intent.subjects:
            # Compatibility with previously persisted typed intents only. New
            # plans always carry target_column explicitly from TrainModelArgs.
            candidate = intent.subjects[0]
            target_col = candidate if candidate in df.columns else None

        if not target_col or target_col not in df.columns:
            return OperatorOutput(
                status="FAILED",
                error_code="TARGET_COLUMN_REQUIRED",
                error_message="Supervised ML requires an explicit target column.",
                manifest=ExecutionManifest(
                    operator="supervised_ml",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        requested_features = [
            column for column in intent.subjects
            if column != target_col
        ]
        if not requested_features:
            requested_features = [
                column for column in intent.arguments.get("feature_columns", [])
                if column != target_col
            ]
        missing_features = [column for column in requested_features if column not in df.columns]
        if missing_features:
            return OperatorOutput(
                status="FAILED",
                error_code="COLUMN_NOT_FOUND",
                error_message=f"Supervised ML feature column(s) not found: {missing_features}.",
                manifest=ExecutionManifest(
                    operator="supervised_ml",
                    columns_used=[target_col] + [c for c in requested_features if c in df.columns],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                ),
            )

        if not requested_features:
            return OperatorOutput(
                status="FAILED",
                error_code="FEATURE_COLUMNS_REQUIRED",
                error_message="Supervised ML requires explicit predictor feature columns.",
                manifest=ExecutionManifest(
                    operator="supervised_ml",
                    columns_used=[target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        clean_data = df[[target_col] + requested_features].dropna(subset=[target_col]).copy()
        if len(clean_data) < 5:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_TRAINING_ROWS",
                error_message="Supervised ML requires at least five rows with a non-null target.",
                manifest=ExecutionManifest(
                    operator="supervised_ml", columns_used=[target_col] + requested_features,
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )
        X = clean_data[requested_features]
        y = clean_data[target_col]

        task_type = str(intent.arguments.get("task_type") or "").lower().strip()
        if task_type not in {"classification", "regression"}:
            return OperatorOutput(
                status="FAILED",
                error_code="TASK_TYPE_REQUIRED",
                error_message="Supervised ML requires the planner to specify task_type as 'classification' or 'regression'.",
                manifest=ExecutionManifest(
                    operator="supervised_ml", columns_used=[target_col] + requested_features,
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = [column for column in requested_features if column not in numeric_features]
        transformers = []
        if numeric_features:
            transformers.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric_features))
        if categorical_features:
            transformers.append(("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical_features))
        if not transformers:
            return OperatorOutput(
                status="FAILED", error_code="FEATURE_COLUMNS_REQUIRED",
                error_message="No usable predictor columns were supplied for supervised ML.",
                manifest=ExecutionManifest(operator="supervised_ml", columns_used=[target_col], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )

        if task_type == "classification":
            if y.nunique(dropna=True) < 2:
                return OperatorOutput(
                    status="FAILED", error_code="INSUFFICIENT_TARGET_CLASSES",
                    error_message=f"Classification target '{target_col}' requires at least two classes.",
                    manifest=ExecutionManifest(operator="supervised_ml", columns_used=[target_col] + requested_features, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            metric_name = "Accuracy"
        else:
            if not pd.api.types.is_numeric_dtype(y):
                return OperatorOutput(
                    status="FAILED", error_code="TARGET_COLUMN_NOT_NUMERIC",
                    error_message=f"Regression target '{target_col}' must be numeric.",
                    manifest=ExecutionManifest(operator="supervised_ml", columns_used=[target_col] + requested_features, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            metric_name = "R² Score"

        min_class_count = int(y.value_counts().min()) if task_type == "classification" else 0
        stratify = y if task_type == "classification" and min_class_count >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify,
        )
        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        pipeline = Pipeline([
            ("preprocess", preprocessor),
            ("model", model),
        ])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        score = accuracy_score(y_test, preds) if task_type == "classification" else r2_score(y_test, preds)

        # 1. Deterministic Baseline Model (Contextual benchmark)
        baseline_model = DummyClassifier(strategy="most_frequent") if task_type == "classification" else DummyRegressor(strategy="mean")
        baseline_pipeline = Pipeline([("preprocess", preprocessor), ("model", baseline_model)])
        baseline_pipeline.fit(X_train, y_train)
        baseline_preds = baseline_pipeline.predict(X_test)
        baseline_score = accuracy_score(y_test, baseline_preds) if task_type == "classification" else r2_score(y_test, baseline_preds)

        # 2. Comprehensive Primary & Evaluation Metrics
        extended_metrics: Dict[str, float] = {
            metric_name: round(float(score), 4),
            "Baseline Score": round(float(baseline_score), 4),
            "Improvement vs Baseline": round(float(score - baseline_score), 4)
        }
        threshold_tuning_payload = None
        class_imbalance_warning = None
        if task_type == "classification":
            extended_metrics["Balanced Accuracy"] = round(float(balanced_accuracy_score(y_test, preds)), 4)
            avg_mode = "binary" if y.nunique() == 2 else "weighted"
            pos_label = np.unique(y_test)[-1] if avg_mode == "binary" else 1
            extended_metrics["Precision"] = round(float(precision_score(y_test, preds, average=avg_mode, pos_label=pos_label, zero_division=0)), 4)
            extended_metrics["Recall"] = round(float(recall_score(y_test, preds, average=avg_mode, pos_label=pos_label, zero_division=0)), 4)
            extended_metrics["F1 Score"] = round(float(f1_score(y_test, preds, average=avg_mode, pos_label=pos_label, zero_division=0)), 4)

            # Class distribution imbalance detection
            try:
                majority_pct = float(y.value_counts(normalize=True).max())
                if majority_pct > 0.80:
                    class_imbalance_warning = (
                        f"Class imbalance detected: majority class comprises {majority_pct * 100:.1f}% of observations. "
                        "Standard accuracy may be inflated; evaluate Balanced Accuracy, PR-AUC, and cost-sensitive threshold tuning."
                    )
            except Exception:
                pass

            if y.nunique() == 2 and hasattr(pipeline, "predict_proba"):
                try:
                    fitted_classes = list(pipeline.named_steps["model"].classes_)
                    pos_class = fitted_classes[1]
                    probs = pipeline.predict_proba(X_test)[:, 1]
                    y_test_binary = [1 if val == pos_class else 0 for val in y_test]

                    # Safe AUC calculation (guarded against single-class evaluation splits)
                    if len(set(y_test_binary)) >= 2:
                        roc_auc = float(roc_auc_score(y_test_binary, probs))
                        extended_metrics["ROC-AUC"] = round(roc_auc, 4)
                        pr_auc = float(average_precision_score(y_test_binary, probs))
                        extended_metrics["PR-AUC"] = round(pr_auc, 4)
                    else:
                        roc_auc = None
                        pr_auc = None

                    brier = float(brier_score_loss(y_test_binary, probs))
                    extended_metrics["Brier Score"] = round(brier, 4)

                    # Out-of-fold cross-validation probabilities on training data
                    # (Prevents test-set leakage: threshold tuning occurs on CV, evaluation on test set)
                    train_class_cnt = int(y_train.value_counts().min())
                    cv_tune_splitter = (
                        StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                        if train_class_cnt >= 5
                        else KFold(n_splits=5, shuffle=True, random_state=42)
                    )
                    try:
                        cv_pred_probs = cross_val_predict(
                            pipeline, X_train, y_train, cv=cv_tune_splitter, method="predict_proba"
                        )[:, 1]
                        y_train_binary = [1 if val == pos_class else 0 for val in y_train]
                    except Exception:
                        cv_pred_probs = None
                        y_train_binary = None

                    threshold_tuning_payload = {
                        "tuning_split": {
                            "split_name": "5-Fold Cross-Validation (Training Split)",
                            "sample_size": len(y_train_binary) if y_train_binary else 0,
                            "y_true": y_train_binary if y_train_binary else [],
                            "probs": [round(float(p), 4) for p in cv_pred_probs] if cv_pred_probs is not None else [],
                            "description": "Out-of-fold probability predictions on training data used for threshold selection without test-set leakage"
                        },
                        "eval_split": {
                            "split_name": "Pristine Held-Out Test Split",
                            "sample_size": len(y_test_binary),
                            "y_true": y_test_binary,
                            "probs": [round(float(p), 4) for p in probs],
                            "description": "Held-out test split reserved exclusively for unbiased final generalization evaluation"
                        },
                        "classes": [str(c) for c in fitted_classes],
                        "positive_class": str(pos_class),
                        "baseline_threshold": 0.50,
                        "brier_score": round(brier, 4),
                        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
                        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
                        "y_test": y_test_binary,
                        "test_probs": [round(float(p), 4) for p in probs],
                    }
                except Exception:
                    pass
        else:
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            extended_metrics["RMSE"] = round(rmse, 4)
            extended_metrics["MSE"] = round(float(mean_squared_error(y_test, preds)), 4)
            extended_metrics["MAE"] = round(float(mean_absolute_error(y_test, preds)), 4)
            residuals = (y_test.values if hasattr(y_test, "values") else np.array(y_test)) - preds
            res_mean = float(np.mean(residuals))
            res_std = float(np.std(residuals))
            res_skew = float(pd.Series(residuals).skew()) if len(residuals) > 2 else 0.0
            extended_metrics["Residual Std"] = round(res_std, 4)
            extended_metrics["Residual Skew"] = round(res_skew, 4)

            residual_diagnostics = {
                "rmse": round(rmse, 4),
                "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "mean": round(res_mean, 4),
                "std": round(res_std, 4),
                "skewness": round(res_skew, 4),
            }

            try:
                from statsmodels.stats.stattools import durbin_watson
                dw_val = float(durbin_watson(residuals))
                extended_metrics["Durbin-Watson"] = round(dw_val, 4)
                residual_diagnostics["durbin_watson"] = round(dw_val, 4)
            except Exception:
                pass

            try:
                import scipy.stats as sp_stats
                r_het, p_het = sp_stats.spearmanr(np.abs(residuals), preds)
                if pd.notna(p_het):
                    extended_metrics["Heteroscedasticity p-val"] = round(float(p_het), 4)
                    residual_diagnostics["heteroscedasticity_p"] = round(float(p_het), 4)
            except Exception:
                pass

        # 3. 5-Fold Cross-Validation Breakdown strictly evaluated on training split
        # (Preserves held-out test split pristine and prevents cross-validation leakage)
        train_class_count = int(y_train.value_counts().min()) if task_type == "classification" else 0
        cv_splitter = (
            StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            if task_type == "classification" and train_class_count >= 5
            else KFold(n_splits=5, shuffle=True, random_state=42)
        )
        try:
            cv_scores = cross_val_score(
                pipeline, X_train, y_train, cv=cv_splitter,
                scoring="accuracy" if task_type == "classification" else "r2"
            )
            cv_folds = [round(float(s), 4) for s in cv_scores]
            cv_mean = round(float(np.mean(cv_scores)), 4)
            cv_std = round(float(np.std(cv_scores)), 4)
        except Exception:
            cv_folds = [round(float(score), 4)]
            cv_mean = round(float(score), 4)
            cv_std = 0.0

        fitted_model = pipeline.named_steps["model"]
        feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
        importances = fitted_model.feature_importances_
        grouped_importances: Dict[str, float] = {column: 0.0 for column in requested_features}
        for encoded_name, importance in zip(feature_names, importances):
            source = encoded_name.split("__", 1)[-1]
            matching = [column for column in requested_features if source == column or source.startswith(f"{column}_")]
            if matching:
                grouped_importances[matching[0]] += float(importance)
        imp_df = pd.DataFrame({
            "feature": list(grouped_importances),
            "importance": [round(value, 6) for value in grouped_importances.values()],
        }).sort_values(by="importance", ascending=False)

        requested_artifact = str(intent.arguments.get("evaluation_artifact") or "").lower()
        if requested_artifact not in {"confusion_matrix", "feature_importance", "none"}:
            return OperatorOutput(
                status="FAILED", error_code="EVALUATION_ARTIFACT_REQUIRED",
                error_message="Supervised ML requires an explicit evaluation_artifact.",
                manifest=ExecutionManifest(operator="supervised_ml", columns_used=[target_col] + requested_features, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        if requested_artifact == "confusion_matrix" and task_type != "classification":
            return OperatorOutput(
                status="FAILED", error_code="INVALID_EVALUATION_ARTIFACT",
                error_message="A confusion matrix is only valid for classification.",
                manifest=ExecutionManifest(operator="supervised_ml", columns_used=[target_col] + requested_features, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )

        if requested_artifact == "confusion_matrix":
            labels = list(fitted_model.classes_)
            matrix = confusion_matrix(y_test, preds, labels=labels)
            result_df = pd.DataFrame(matrix, index=[f"actual_{label}" for label in labels], columns=[f"predicted_{label}" for label in labels]).reset_index().rename(columns={"index": "actual_class"})
            plt.figure(figsize=(7, 6))
            plt.imshow(matrix, cmap="Blues")
            plt.colorbar(label="Record count")
            plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
            plt.yticks(range(len(labels)), labels)
            plt.xlabel("Predicted class")
            plt.ylabel("Actual class")
            plt.title(f"RandomForest Confusion Matrix ({metric_name}: {score:.4f})")
            threshold = matrix.max() / 2 if matrix.size else 0
            for row in range(matrix.shape[0]):
                for col in range(matrix.shape[1]):
                    plt.text(col, row, str(matrix[row, col]), ha="center", va="center", color="white" if matrix[row, col] > threshold else "black")
            plt.tight_layout()
            chart_type = "confusion_matrix"
            statistics = [metric_name, "confusion_matrix", "feature_importances"]
            finding = f"Trained RandomForest classifier for `{target_col}` using {len(requested_features)} selected features. Test-set {metric_name}: **{score:.4f}**; the confusion matrix shows class-level prediction errors."
        elif requested_artifact == "feature_importance":
            result_df = imp_df
            plt.figure(figsize=(9, 4.5))
            plt.barh(imp_df["feature"].head(10), imp_df["importance"].head(10), color="#6366f1", edgecolor="black")
            plt.title(f"RandomForest Feature Importance ({metric_name}: {score:.4f})")
            plt.xlabel("Importance Score")
            plt.gca().invert_yaxis()
            plt.tight_layout()
            chart_type = "feature_importance"
            statistics = [metric_name, "feature_importances"]
            finding = f"Trained RandomForest {task_type} model targeting `{target_col}`. Test-set **{metric_name}: {score:.4f}**. Top predictor: `{imp_df['feature'].iloc[0]}` ({imp_df['importance'].iloc[0]*100:.1f}%)."
        else:
            result_df = pd.DataFrame([{"metric": metric_name, "value": round(float(score), 6)}])
            chart_type = "none"
            statistics = [metric_name]
            finding = f"Trained RandomForest {task_type} model targeting `{target_col}`. Test-set **{metric_name}: {score:.4f}**."

        img_b64 = None
        if requested_artifact != "none":
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            plt.close()
            buf.seek(0)
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        manifest = ExecutionManifest(
            operator="supervised_ml",
            columns_used=[target_col] + requested_features,
            statistics_computed=statistics,
            chart_type=chart_type,
            row_count_in=len(df),
            row_count_out=len(result_df),
        )
        if class_imbalance_warning:
            manifest.warnings.append(class_imbalance_warning)

        leakage_assessment = intent.arguments.get("target_leakage_assessment")
        if isinstance(leakage_assessment, dict) and leakage_assessment.get("has_deterministic_signal"):
            leaked_features = [signal.get("feature") for signal in leakage_assessment.get("signals", []) if signal.get("feature")]
            if leaked_features:
                excluded = intent.arguments.get("excluded_leakage_features") or []
                if excluded:
                    manifest.warnings.append(
                        "Prospective safe baseline: excluded deterministic leakage feature(s) "
                        f"({', '.join(excluded)}) before training; the reported score uses only the retained predictors."
                    )
                    finding += f" Safety audit excluded `{', '.join(excluded)}` before fitting this prospective baseline."
                else:
                    manifest.warnings.append(
                        "Retrospective result: selected feature(s) have deterministic target-leakage evidence "
                        f"({', '.join(leaked_features)}); this score is not prospective predictive performance."
                    )

        model_constructor = "RandomForestClassifier(n_estimators=100, random_state=42)" if task_type == "classification" else "RandomForestRegressor(n_estimators=100, random_state=42)"
        score_import = "accuracy_score, confusion_matrix" if task_type == "classification" else "r2_score"
        score_expression = "accuracy_score(y_test, predictions)" if task_type == "classification" else "r2_score(y_test, predictions)"
        split_stratify = "y if y.value_counts().min() >= 2 else None" if task_type == "classification" else "None"
        artifact_code = (
            "labels = list(pipeline.named_steps['model'].classes_)\n"
            "matrix = confusion_matrix(y_test, predictions, labels=labels)\n"
            "result_df = pd.DataFrame(matrix, index=[f'actual_{label}' for label in labels], columns=[f'predicted_{label}' for label in labels]).reset_index().rename(columns={'index': 'actual_class'})\n"
            "plt.figure(figsize=(7, 6))\n"
            "plt.imshow(matrix, cmap='Blues')\n"
            "plt.colorbar(label='Record count')\n"
            "plt.xticks(range(len(labels)), labels, rotation=45, ha='right')\n"
            "plt.yticks(range(len(labels)), labels)\n"
            "plt.xlabel('Predicted class'); plt.ylabel('Actual class')\n"
            "plt.title(f'RandomForest Confusion Matrix (Accuracy: {score:.4f})')\n"
            "plt.tight_layout(); plt.show()\n"
        ) if requested_artifact == "confusion_matrix" else (
            "feature_names = pipeline.named_steps['preprocess'].get_feature_names_out()\n"
            "encoded_importances = pipeline.named_steps['model'].feature_importances_\n"
            "result_df = pd.DataFrame({'encoded_feature': feature_names, 'importance': encoded_importances}).sort_values('importance', ascending=False)\n"
            "result_df.head(10).plot.barh(x='encoded_feature', y='importance', legend=False)\n"
            "plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()\n"
        ) if requested_artifact == "feature_importance" else "result_df = pd.DataFrame({'metric': ['held_out_score'], 'value': [score]})\n"
        code = (
            "# DataPilot DS Engine: reproducible supervised ML execution\n"
            "# `df` is the active dataset supplied by DataPilot.\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from sklearn.compose import ColumnTransformer\n"
            "from sklearn.impute import SimpleImputer\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import OneHotEncoder\n"
            "from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor\n"
            f"from sklearn.metrics import {score_import}\n"
            f"target_col = {target_col!r}\n"
            f"features = {repr(requested_features)}\n"
            f"task_type = '{task_type}'\n"
            f"evaluation_artifact = '{requested_artifact}'\n"
            "data = df[[target_col] + features].dropna(subset=[target_col]).copy()\n"
            "X, y = data[features], data[target_col]\n"
            "numeric_features = X.select_dtypes(include='number').columns.tolist()\n"
            "categorical_features = [c for c in features if c not in numeric_features]\n"
            "transformers = []\n"
            "if numeric_features:\n"
            "    transformers.append(('numeric', Pipeline([('impute', SimpleImputer(strategy='median'))]), numeric_features))\n"
            "if categorical_features:\n"
            "    transformers.append(('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), categorical_features))\n"
            f"X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify={split_stratify})\n"
            f"pipeline = Pipeline([('preprocess', ColumnTransformer(transformers=transformers, remainder='drop')), ('model', {model_constructor})])\n"
            "pipeline.fit(X_train, y_train)\n"
            "predictions = pipeline.predict(X_test)\n"
            f"score = {score_expression}\n"
            + artifact_code
            + "print(result_df)\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={
                "records": result_df.to_dict(orient="records"),
                "columns": list(result_df.columns),
                "row_count": len(result_df),
                "extended_metrics": extended_metrics,
                "cv_folds": cv_folds,
                "cv_mean": cv_mean,
                "cv_std": cv_std,
                "task_type": task_type,
                "residual_diagnostics": residual_diagnostics if task_type == "regression" else None,
                "threshold_tuning_payload": threshold_tuning_payload,
                "class_imbalance_warning": class_imbalance_warning,
            },
            dataframe=result_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            written_finding=finding,
            reproducible_code=code
        )


class ClusteringOperator(BaseTypedOperator):
    """Vectorized KMeans / Clustering Analysis."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler

        if not intent.subjects:
            return OperatorOutput(
                status="FAILED",
                error_code="SUBJECT_COLUMNS_REQUIRED",
                error_message="Clustering requires explicit numerical subject columns.",
                manifest=ExecutionManifest(
                    operator="clustering",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        subjects = [c for c in intent.subjects if c in df.columns and c in num_cols]

        if not subjects or len(subjects) == 0:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_NUMERIC_COLUMNS",
                error_message="Clustering requires numerical feature columns.",
                manifest=ExecutionManifest(
                    operator="clustering",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        clean_df = df[subjects].dropna()
        if len(clean_df) < 3:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_DATA",
                error_message="Clustering requires at least 3 valid data points.",
                manifest=ExecutionManifest(
                    operator="clustering",
                    columns_used=subjects,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        tool_args = getattr(intent, "arguments", {}) or {}
        if tool_args.get("mode") == "elbow":
            if len(subjects) < 2:
                return OperatorOutput(
                    status="FAILED",
                    error_code="INSUFFICIENT_FEATURES",
                    error_message="Elbow evaluation requires at least 2 numerical feature columns.",
                    manifest=ExecutionManifest(
                        operator="elbow_analysis",
                        columns_used=subjects,
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=len(df),
                        row_count_out=0
                    )
                )
            min_k = int(tool_args.get("min_k", 2))
            max_k = int(tool_args.get("max_k", 8))
            scaling = tool_args.get("scaling", "standard")
            if scaling not in {"standard", "none"}:
                scaling = "standard"
            from backend.ds_engine.unsupervised_engine import unsupervised_engine
            try:
                elbow_res = unsupervised_engine.compute_elbow(
                    df, features=subjects, min_k=min_k, max_k=max_k, scaling=scaling
                )
            except Exception as e:
                return OperatorOutput(
                    status="FAILED",
                    error_code="ELBOW_ANALYSIS_FAILED",
                    error_message=str(e),
                    manifest=ExecutionManifest(
                        operator="elbow_analysis",
                        columns_used=subjects,
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=len(df),
                        row_count_out=0
                    )
                )
            curve_points = elbow_res.get("curve", [])
            curve_df = pd.DataFrame(curve_points)
            best_k = elbow_res.get("best_k_silhouette")

            plt.figure(figsize=(8, 4.5))
            ks = [p["k"] for p in curve_points]
            inertias = [p["inertia"] for p in curve_points]
            plt.plot(ks, inertias, marker="o", color="#6366f1", linewidth=2, label="Inertia (Elbow)")
            if best_k:
                plt.axvline(x=best_k, color="#10b981", linestyle="--", label=f"Optimal k={best_k}")
            plt.xlabel("Number of Clusters (k)")
            plt.ylabel("Inertia (Sum of Squared Distances)")
            plt.title("K-Means Elbow Curve Analysis")
            plt.legend()
            plt.tight_layout()
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            plt.close()
            buf.seek(0)
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

            finding = f"Elbow analysis evaluated k={min_k} to k={max_k} across {len(subjects)} features. Optimal cluster count by silhouette score is **k={best_k}**."
            repro_code = (
                "# DataPilot DS Engine: K-Means Elbow Curve Analysis\n"
                "from sklearn.cluster import KMeans\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "import pandas as pd\n\n"
                f"features = {subjects}\n"
                f"clean_df = df[features].dropna()\n"
                f"X = StandardScaler().fit_transform(clean_df) if '{scaling}' == 'standard' else clean_df.to_numpy()\n"
                f"for k in range({min_k}, {max_k + 1}):\n"
                "    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)\n"
                "    print(f'k={k}: inertia={km.inertia_:.2f}')\n"
            )
            manifest = ExecutionManifest(
                operator="elbow_analysis",
                columns_used=subjects,
                statistics_computed=["inertia", "silhouette_score"],
                chart_type="line",
                row_count_in=len(df),
                row_count_out=len(curve_df),
            )
            return OperatorOutput(
                status="SUCCEEDED",
                data={
                    "records": curve_df.to_dict(orient="records"),
                    "columns": list(curve_df.columns),
                    "row_count": len(curve_df),
                    "curve": curve_points,
                    "best_k_silhouette": best_k,
                    "scaling": scaling,
                    "features": subjects,
                },
                dataframe=curve_df,
                manifest=manifest,
                plot_image_base64=img_b64,
                written_finding=finding,
                reproducible_code=repro_code
            )

        n_clusters = tool_args.get("n_clusters") or tool_args.get("k")
        if n_clusters is None:
            return OperatorOutput(
                status="FAILED",
                error_code="N_CLUSTERS_REQUIRED",
                error_message="Clustering requires an explicit number of clusters (e.g. n_clusters=3 or k=3).",
                manifest=ExecutionManifest(
                    operator="clustering",
                    columns_used=subjects,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        if not isinstance(n_clusters, int) or isinstance(n_clusters, bool) or n_clusters < 2 or n_clusters >= len(clean_df):
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_CLUSTER_COUNT",
                error_message=f"n_clusters must be an integer from 2 through {len(clean_df) - 1} for the supplied data.",
                manifest=ExecutionManifest(operator="clustering", columns_used=subjects, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        scaling = tool_args.get("scaling")
        if scaling not in {"standard", "none"}:
            return OperatorOutput(
                status="FAILED",
                error_code="SCALING_REQUIRED",
                error_message="Clustering requires scaling='standard' or scaling='none'.",
                manifest=ExecutionManifest(operator="clustering", columns_used=subjects, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        feature_matrix = StandardScaler().fit_transform(clean_df) if scaling == "standard" else clean_df.to_numpy(dtype=float)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(feature_matrix)

        res_df = clean_df.copy()
        res_df["cluster_label"] = labels

        # Centroids are intentionally reported in the same units selected by
        # the contract.  Standardized centroids are scientifically meaningful
        # for comparing feature influence; original values remain in res_df.
        centroids = kmeans.cluster_centers_
        centroid_df = pd.DataFrame(centroids, columns=subjects)
        centroid_df.insert(0, "cluster_label", range(n_clusters))

        sil_score = float(silhouette_score(feature_matrix, labels))

        plt.figure(figsize=(8, 4.5))
        if len(subjects) >= 2:
            plt.scatter(clean_df[subjects[0]], clean_df[subjects[1]], c=labels, cmap="tab10", alpha=0.7)
            plt.xlabel(subjects[0])
            plt.ylabel(subjects[1])
            plt.title(f"K-Means Clustering (k={n_clusters})")
        else:
            plt.hist(clean_df[subjects[0]], bins=15, color="#6366f1", edgecolor="black")
            plt.title(f"Clustering Distribution on {subjects[0]}")
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close()
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode("utf-8")

        manifest = ExecutionManifest(
            operator="clustering",
            columns_used=subjects,
            statistics_computed=["inertia", "silhouette_score", "cluster_centroids"],
            chart_type="scatter" if len(subjects) >= 2 else "hist",
            row_count_in=len(df),
            row_count_out=len(centroid_df),
            assumptions=[f"Declared scaling={scaling}", "KMeans n_init=10, random_state=42"],
        )

        finding = f"Performed K-Means Clustering (k={n_clusters}) on `{subjects}` with declared `{scaling}` scaling. **Silhouette Score: {sil_score:.3f}**, **Inertia: {kmeans.inertia_:.2f}**."

        code = (
            "# DataPilot DS Engine: Clustering Analysis\n"
            "from sklearn.cluster import KMeans\n"
            "from sklearn.preprocessing import StandardScaler\n"
            f"subjects = {repr(subjects)}\n"
            f"n_clusters = {n_clusters!r}\n"
            f"scaling = {scaling!r}\n"
            "result_df = df[subjects].dropna().copy()\n"
            "X = StandardScaler().fit_transform(result_df) if scaling == 'standard' else result_df.to_numpy(dtype=float)\n"
            "kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)\n"
            "labels = kmeans.fit_predict(X)\n"
            "result_df['cluster_label'] = labels\n"
            "print(result_df.groupby('cluster_label').mean())\n"
        )

        cluster_sizes = {int(k): int(v) for k, v in res_df["cluster_label"].value_counts().to_dict().items()}
        return OperatorOutput(
            status="SUCCEEDED",
            data={
                "records": centroid_df.to_dict(orient="records"),
                "columns": list(centroid_df.columns),
                "row_count": len(centroid_df),
                "inertia": round(float(kmeans.inertia_), 4),
                "silhouette_score": round(float(sil_score), 4),
                "cluster_sizes": cluster_sizes,
                "n_clusters": n_clusters,
                "scaling": scaling
            },
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            written_finding=finding,
            reproducible_code=code
        )
