"""
DataPilot OS — Deterministic Typed Operators: Anomaly detection operator.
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

class AnomalyDetectionOperator(BaseTypedOperator):
    """Explicit-method anomaly detection with no hidden algorithm choice."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        if not intent.subjects:
            return OperatorOutput(
                status="FAILED",
                error_code="SUBJECT_COLUMNS_REQUIRED",
                error_message="Anomaly detection requires explicit numerical subject columns.",
                manifest=ExecutionManifest(
                    operator="anomaly_detection",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        subjects = [c for c in intent.subjects if c in df.columns and c in num_cols]

        if not subjects:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_NUMERIC_COLUMNS",
                error_message="Anomaly detection requires numerical feature columns.",
                manifest=ExecutionManifest(
                    operator="anomaly_detection",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        clean_df = df[subjects].dropna()
        if clean_df.empty:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_VALID_ROWS",
                error_message="Anomaly detection requires at least one complete numeric row across all requested features.",
                manifest=ExecutionManifest(
                    operator="anomaly_detection",
                    columns_used=subjects,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                ),
            )
        tool_args = intent.arguments or {}
        method = tool_args.get("method")
        sensitivity = tool_args.get("sensitivity")
        if method not in {"isolation_forest", "iqr", "zscore"} or not isinstance(sensitivity, (int, float)) or isinstance(sensitivity, bool):
            return OperatorOutput(
                status="FAILED", error_code="ANOMALY_METHOD_REQUIRED",
                error_message="Anomaly detection requires an explicit method and numeric sensitivity.",
                manifest=ExecutionManifest(operator="anomaly_detection", columns_used=subjects, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        sensitivity = float(sensitivity)
        if method == "isolation_forest":
            if not 0 < sensitivity < 0.5:
                return OperatorOutput(
                    status="FAILED", error_code="INVALID_ANOMALY_SENSITIVITY",
                    error_message="Isolation Forest contamination must be between 0 and 0.5.",
                    manifest=ExecutionManifest(operator="anomaly_detection", columns_used=subjects, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            from sklearn.ensemble import IsolationForest
            clf = IsolationForest(contamination=sensitivity, random_state=42)
            preds = clf.fit_predict(clean_df)
            scores = clf.decision_function(clean_df)
            flags = preds == -1
            method_statistic = "isolation_forest_decision_score"
        elif method == "iqr":
            q1, q3 = clean_df.quantile(0.25), clean_df.quantile(0.75)
            scale = (q3 - q1).replace(0, np.nan)
            lower_distance = ((q1 - clean_df) / scale).clip(lower=0).max(axis=1)
            upper_distance = ((clean_df - q3) / scale).clip(lower=0).max(axis=1)
            normalized_distance = pd.concat([lower_distance, upper_distance], axis=1).max(axis=1).fillna(0.0)
            scores = -normalized_distance.to_numpy()
            flags = normalized_distance > sensitivity
            method_statistic = "max_iqr_distance"
        else:
            if sensitivity <= 0:
                return OperatorOutput(
                    status="FAILED", error_code="INVALID_ANOMALY_SENSITIVITY",
                    error_message="Z-score sensitivity must be greater than zero.",
                    manifest=ExecutionManifest(operator="anomaly_detection", columns_used=subjects, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            std = clean_df.std(ddof=0).replace(0, np.nan)
            max_abs_z = ((clean_df - clean_df.mean()) / std).abs().max(axis=1).fillna(0.0)
            scores = -max_abs_z.to_numpy()
            flags = max_abs_z > sensitivity
            method_statistic = "max_absolute_zscore"

        # Predictions correspond only to complete feature rows. Preserve that
        # index alignment instead of assigning a shorter vector to all input rows.
        res_df = df.loc[clean_df.index].copy()
        res_df["anomaly_flag"] = np.where(flags, 1, 0)
        res_df["anomaly_score"] = scores

        anomalies_found = int((res_df["anomaly_flag"] == 1).sum())
        pct = round((anomalies_found / max(len(res_df), 1)) * 100, 2)

        summary_data = [
            {"metric": "Total Records", "value": len(df)},
            {"metric": "Complete Feature Rows Analysed", "value": len(res_df)},
            {"metric": "Anomalies Flagged", "value": anomalies_found},
            {"metric": "Observed Flag Rate", "value": f"{pct}%"},
            {"metric": "Declared Method", "value": method},
            {"metric": "Declared Sensitivity", "value": sensitivity},
            {"metric": "Features Used", "value": ", ".join(subjects)}
        ]
        res_table = pd.DataFrame(summary_data)

        plt.figure(figsize=(9, 4.5))
        plt.hist(scores, bins=30, color="#ef4444", alpha=0.7, edgecolor="black")
        plt.axvline(x=0, color="black", linestyle="--", label="Decision Boundary (0.0)")
        plt.title(f"{method} anomaly score distribution ({anomalies_found:,} rows flagged)")
        plt.xlabel("Anomaly Score (Lower = More Anomalous)")
        plt.ylabel("Frequency")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close()
        buf.seek(0)
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        manifest = ExecutionManifest(
            operator="anomaly_detection",
            columns_used=subjects,
            statistics_computed=[method_statistic, "observed_flag_rate"],
            chart_type="histogram",
            row_count_in=len(df),
            row_count_out=len(res_df),
            warnings=[f"Excluded {len(df) - len(res_df):,} row(s) with missing values in requested anomaly features."] if len(res_df) != len(df) else [],
        )

        finding = f"Declared `{method}` detection (sensitivity `{sensitivity:g}`) flagged **{anomalies_found:,} records** ({pct}% of complete rows) across: {', '.join(subjects)}."

        method_code = {
            "isolation_forest": (
                "from sklearn.ensemble import IsolationForest\n"
                "detector = IsolationForest(contamination=sensitivity, random_state=42)\n"
                "flags = detector.fit_predict(complete_rows) == -1\n"
                "scores = detector.decision_function(complete_rows)\n"
            ),
            "iqr": (
                "q1, q3 = complete_rows.quantile(.25), complete_rows.quantile(.75)\n"
                "scale = (q3 - q1).replace(0, np.nan)\n"
                "lower = ((q1 - complete_rows) / scale).clip(lower=0).max(axis=1)\n"
                "upper = ((complete_rows - q3) / scale).clip(lower=0).max(axis=1)\n"
                "distance = pd.concat([lower, upper], axis=1).max(axis=1).fillna(0)\n"
                "flags, scores = distance > sensitivity, -distance.to_numpy()\n"
            ),
            "zscore": (
                "std = complete_rows.std(ddof=0).replace(0, np.nan)\n"
                "distance = ((complete_rows - complete_rows.mean()) / std).abs().max(axis=1).fillna(0)\n"
                "flags, scores = distance > sensitivity, -distance.to_numpy()\n"
            ),
        }[method]
        code = (
            "# DataPilot DS Engine: explicit-method anomaly detection\n"
            "import numpy as np\nimport pandas as pd\n"
            f"features = {repr(subjects)}\n"
            f"method = {method!r}\nsensitivity = {sensitivity!r}\n"
            "complete_rows = df[features].dropna()\n"
            + method_code +
            "result_df = df.loc[complete_rows.index].copy()\n"
            "result_df['anomaly_flag'] = np.where(flags, 1, 0)\n"
            "result_df['anomaly_score'] = scores\n"
            "print(f'Anomalies found: {result_df[\"anomaly_flag\"].sum()}')\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": res_table.to_dict(orient="records"), "columns": list(res_table.columns), "row_count": len(res_table)},
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            written_finding=finding,
            reproducible_code=code
        )
