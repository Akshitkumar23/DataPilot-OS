"""
DataPilot OS — Deterministic Typed Operators: Time-series decomposition operator.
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

class TimeSeriesDecompositionOperator(BaseTypedOperator):
    """
    Scientific Time Series Decomposition:
    Decomposes temporal signals into Trend, Seasonal, and Residual components.
    """

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        from statsmodels.tsa.seasonal import seasonal_decompose

        tc = intent.time_context
        tool_args = getattr(intent, "arguments", {}) or {}

        # 1. Validate Time Column
        time_col = (tc.time_column if tc else None) or intent.time_column or tool_args.get("time_column")
        if not time_col:
            return OperatorOutput(
                status="FAILED",
                error_code="NO_TEMPORAL_COLUMN",
                error_message="Time-series decomposition requires an explicit datetime/temporal column.",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        if time_col not in df.columns:
            return OperatorOutput(
                status="FAILED",
                error_code="NO_TEMPORAL_COLUMN",
                error_message=f"Temporal column '{time_col}' not found in dataset.",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        # 2. Validate Target / Metric Column
        target_col = intent.target_column or (intent.subjects[0] if intent.subjects else None) or tool_args.get("value_column") or tool_args.get("target_column")
        if not target_col:
            return OperatorOutput(
                status="FAILED",
                error_code="TARGET_COLUMN_REQUIRED",
                error_message="Time-series decomposition requires an explicit numerical target/value column.",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[time_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        if target_col not in df.columns:
            return OperatorOutput(
                status="FAILED",
                error_code="TARGET_COLUMN_REQUIRED",
                error_message=f"Target column '{target_col}' not found in dataset.",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[time_col],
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
                error_message=f"Time-series decomposition target column '{target_col}' must be numeric.",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[time_col, target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        # 3. Prepare Temporal Data & Sort
        work_df = df[[time_col, target_col]].dropna().copy()
        work_df[time_col] = pd.to_datetime(work_df[time_col], errors="coerce")
        work_df = work_df.dropna(subset=[time_col]).sort_values(by=time_col)

        if len(work_df) < 4:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_DATA",
                error_message="Time-series decomposition requires at least 4 temporal observations.",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[time_col, target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    sorted_by=time_col
                )
            )

        # 4. Period & Model Validation (Strict Zero Magic Fallbacks)
        # A seasonal period is a scientific modeling assumption. It must come
        # from the validated tool arguments, never from an event window or a
        # guessed calendar-frequency map.
        period = tool_args.get("period") or tool_args.get("seasonal_period")

        if period is not None:
            try:
                period = int(period)
            except (ValueError, TypeError):
                period = None

        if period is None or period <= 1:
            return OperatorOutput(
                status="FAILED",
                error_code="PERIOD_REQUIRED",
                error_message="Time-series decomposition requires an explicit seasonal period (e.g. period=7 for weekly cycles).",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[time_col, target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    sorted_by=time_col
                )
            )

        model_raw = tool_args.get("model") or tool_args.get("decomposition_model") or tool_args.get("type")
        if not model_raw:
            return OperatorOutput(
                status="FAILED",
                error_code="MODEL_REQUIRED",
                error_message="Time-series decomposition requires an explicit decomposition model ('additive' or 'multiplicative').",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[time_col, target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    sorted_by=time_col
                )
            )

        model_type = str(model_raw).strip().lower()
        if model_type not in ("additive", "multiplicative"):
            return OperatorOutput(
                status="FAILED",
                error_code="MODEL_REQUIRED",
                error_message="Time-series decomposition requires an explicit decomposition model ('additive' or 'multiplicative').",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[time_col, target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    sorted_by=time_col
                )
            )

        if model_type == "multiplicative" and (work_df[target_col] <= 0).any():
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_MODEL_FOR_DATA",
                error_message="Multiplicative decomposition requires strictly positive values (> 0).",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[time_col, target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    sorted_by=time_col
                )
            )

        # 5. Decomposition Computation
        try:
            decomp = seasonal_decompose(work_df[target_col], model=model_type, period=period)
        except Exception as e:
            return OperatorOutput(
                status="FAILED",
                error_code="DECOMPOSITION_ERROR",
                error_message=f"Time-series decomposition failed: {str(e)}",
                manifest=ExecutionManifest(
                    operator="time_series_decomposition",
                    columns_used=[time_col, target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    sorted_by=time_col
                )
            )

        trend_filled = decomp.trend.bfill().ffill()
        resid_filled = decomp.resid.fillna(0)

        decomp_df = pd.DataFrame({
            time_col: work_df[time_col],
            "observed": work_df[target_col].values,
            "trend": np.round(trend_filled.values, 4),
            "seasonal": np.round(decomp.seasonal.values, 4),
            "residual": np.round(resid_filled.values, 4)
        })

        # Summary statistics
        obs_var = float(np.var(work_df[target_col]))
        resid_var = float(np.var(decomp.resid.dropna())) if len(decomp.resid.dropna()) > 0 else 0.0
        trend_strength = round(max(0.0, 1.0 - (resid_var / max(obs_var, 1e-6))), 3)
        seasonal_strength = round(max(0.0, float(np.var(decomp.seasonal)) / max(obs_var, 1e-6)), 3)

        # 6. Generate 4-panel Decomposition Plot
        fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
        axes[0].plot(work_df[time_col], work_df[target_col], color="#3b82f6", label="Observed")
        axes[0].set_ylabel("Observed")
        axes[0].set_title(f"Time Series Decomposition ({model_type.capitalize()}): {target_col}", fontweight="bold")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(work_df[time_col], decomp.trend, color="#10b981", label="Trend")
        axes[1].set_ylabel("Trend")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(work_df[time_col], decomp.seasonal, color="#f59e0b", label="Seasonal")
        axes[2].set_ylabel("Seasonal")
        axes[2].grid(True, alpha=0.3)

        axes[3].plot(work_df[time_col], decomp.resid, color="#ef4444", label="Residual", marker="o", linestyle="None", markersize=3)
        axes[3].set_ylabel("Residual")
        axes[3].grid(True, alpha=0.3)

        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close()
        buf.seek(0)
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        plotly_spec = {
            "data": [
                {"x": list(work_df[time_col].astype(str)), "y": [round(float(v), 3) for v in work_df[target_col]], "name": "Observed", "type": "scatter", "mode": "lines"},
                {"x": list(work_df[time_col].astype(str)), "y": [round(float(v), 3) if pd.notna(v) else None for v in decomp.trend], "name": "Trend", "type": "scatter", "mode": "lines"},
                {"x": list(work_df[time_col].astype(str)), "y": [round(float(v), 3) for v in decomp.seasonal], "name": "Seasonal", "type": "scatter", "mode": "lines"},
                {"x": list(work_df[time_col].astype(str)), "y": [round(float(v), 3) if pd.notna(v) else None for v in decomp.resid], "name": "Residual", "type": "scatter", "mode": "markers"}
            ],
            "layout": {
                "title": f"Time Series Decomposition ({model_type.capitalize()}): {target_col}",
                "xaxis": {"title": time_col},
                "yaxis": {"title": "Value"}
            }
        }

        finding = (
            f"Decomposed time series `{target_col}` over `{time_col}` ({model_type} model, period={period}):\n"
            f"• **Trend Strength**: `{trend_strength:.3f}`\n"
            f"• **Seasonality Strength**: `{seasonal_strength:.3f}`\n"
            f"• **Residual Variance Ratio**: `{(resid_var/max(obs_var, 1e-6)):.4f}`"
        )

        manifest = ExecutionManifest(
            operator="time_series_decomposition",
            columns_used=[time_col, target_col],
            statistics_computed=["trend_strength", "seasonality_strength", "residual_variance"],
            chart_type="line",
            row_count_in=len(df),
            row_count_out=len(decomp_df),
            sorted_by=time_col
        )

        code = (
            "# DataPilot DS Engine: Time Series Decomposition\n"
            "from statsmodels.tsa.seasonal import seasonal_decompose\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "\n"
            f"time_col = '{time_col}'\n"
            f"target_col = '{target_col}'\n"
            f"period = {period}\n"
            f"model = '{model_type}'\n"
            "\n"
            f"work_df = df[[time_col, target_col]].dropna().copy()\n"
            f"work_df[time_col] = pd.to_datetime(work_df[time_col], errors='coerce')\n"
            f"work_df = work_df.dropna(subset=[time_col]).sort_values(by=time_col)\n"
            "\n"
            f"decomp = seasonal_decompose(work_df[target_col], model=model, period=period)\n"
            f"trend_filled = decomp.trend.bfill().ffill()\n"
            f"resid_filled = decomp.resid.fillna(0)\n"
            "\n"
            f"result_df = pd.DataFrame({{\n"
            f"    time_col: work_df[time_col],\n"
            f"    'observed': work_df[target_col].values,\n"
            f"    'trend': np.round(trend_filled.values, 4),\n"
            f"    'seasonal': np.round(decomp.seasonal.values, 4),\n"
            f"    'residual': np.round(resid_filled.values, 4)\n"
            f"}})\n"
            "print(result_df.head())\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": decomp_df.to_dict(orient="records"), "columns": list(decomp_df.columns), "row_count": len(decomp_df)},
            dataframe=decomp_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=finding,
            reproducible_code=code
        )
