"""
DataPilot OS — Deterministic Typed Operators: Autocorrelation operator.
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

class AutocorrelationOperator(BaseTypedOperator):
    """Vectorized Autocorrelation (ACF & PACF) Analysis."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        target_col = (intent.subjects[0] if intent.subjects and intent.subjects[0] in df.columns else None) or (intent.target_column if intent.target_column and intent.target_column in df.columns else None)
        if not target_col:
            return OperatorOutput(
                status="FAILED",
                error_code="TARGET_COLUMN_REQUIRED",
                error_message="Autocorrelation analysis requires an explicit target column.",
                manifest=ExecutionManifest(
                    operator="autocorrelation",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        if not pd.api.types.is_numeric_dtype(df[target_col]):
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_COLUMN_TYPE",
                error_message=f"Autocorrelation analysis requires a numeric target column. '{target_col}' is non-numeric.",
                manifest=ExecutionManifest(
                    operator="autocorrelation",
                    columns_used=[target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        tool_args = getattr(intent, "arguments", {}) or {}
        time_col = intent.time_column or tool_args.get("time_column")
        if time_col and time_col in df.columns:
            work_df = df[[time_col, target_col]].dropna().copy()
            work_df[time_col] = pd.to_datetime(work_df[time_col], errors="coerce")
            work_df = work_df.dropna(subset=[time_col]).sort_values(by=time_col)
            series = work_df[target_col].to_numpy(dtype=float)
        else:
            series = df[target_col].dropna().to_numpy(dtype=float)

        if len(series) < 10:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_DATA",
                error_message="Autocorrelation analysis requires at least 10 valid data points.",
                manifest=ExecutionManifest(
                    operator="autocorrelation",
                    columns_used=[target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        n_lags = tool_args.get("max_lags") or tool_args.get("lag") or tool_args.get("lags")
        if n_lags is None:
            return OperatorOutput(
                status="FAILED",
                error_code="MAX_LAGS_REQUIRED",
                error_message="Autocorrelation analysis requires an explicit max_lags parameter.",
                manifest=ExecutionManifest(
                    operator="autocorrelation",
                    columns_used=[target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        from statsmodels.tsa.stattools import acf, pacf
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

        acf_vals = acf(series, nlags=n_lags)
        pacf_vals = pacf(series, nlags=n_lags)

        res_df = pd.DataFrame({
            "lag": list(range(len(acf_vals))),
            "acf": [round(float(v), 4) for v in acf_vals],
            "pacf": [round(float(v), 4) for v in pacf_vals]
        })

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        plot_acf(series, ax=axes[0], lags=n_lags, title=f"ACF: {target_col}")
        plot_pacf(series, ax=axes[1], lags=n_lags, title=f"PACF: {target_col}")
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close()
        buf.seek(0)
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        sig_level = 1.96 / np.sqrt(len(series))
        sig_lags = [i for i, val in enumerate(acf_vals) if abs(val) > sig_level and i > 0]
        if sig_lags:
            finding = f"Autocorrelation analysis for `{target_col}`: Significant ACF lag periods detected at lags {sig_lags[:10]} (95% confidence threshold ±{sig_level:.4f})."
        else:
            finding = f"Autocorrelation analysis for `{target_col}`: No strongly significant lag periods detected (95% confidence threshold ±{sig_level:.4f})."

        cols_used = [time_col, target_col] if (time_col and time_col in df.columns) else [target_col]
        manifest = ExecutionManifest(
            operator="autocorrelation",
            columns_used=cols_used,
            statistics_computed=["acf", "pacf", "significant_lags"],
            chart_type="acf",
            row_count_in=len(df),
            row_count_out=len(res_df),
            sorted_by=time_col if (time_col and time_col in df.columns) else None
        )

        code = (
            "# DataPilot DS Engine: AutoCorrelation (ACF & PACF)\n"
            "from statsmodels.tsa.stattools import acf, pacf\n"
            f"target_col = '{target_col}'\n"
            "series = df[target_col].dropna()\n"
            "n_lags = min(40, max(2, len(series) // 2 - 1))\n"
            "acf_vals = acf(series, nlags=n_lags)\n"
            "pacf_vals = pacf(series, nlags=n_lags)\n"
            "print(f'ACF values: {acf_vals}')\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": res_df.to_dict(orient="records"), "columns": list(res_df.columns), "row_count": len(res_df)},
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            written_finding=finding,
            reproducible_code=code
        )
