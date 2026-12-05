"""
DataPilot OS — Deterministic Typed Operators: Time-series forecasting operator.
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

class TimeSeriesForecastOperator(BaseTypedOperator):
    """Explicit-method time-series forecasting without invented uncertainty bounds."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        tc = intent.time_context
        time_col = tc.time_column if tc else None
        horizon = tc.horizon if tc else intent.horizon
        tool_args = intent.arguments or {}
        method = tool_args.get("method")
        frequency = tool_args.get("frequency")
        chart_type = tool_args.get("chart_type")

        if not time_col or time_col not in df.columns:
            return OperatorOutput(
                status="FAILED",
                error_code="NO_TEMPORAL_COLUMN",
                error_message="Time-series forecasting requires an explicit datetime/temporal column.",
                manifest=ExecutionManifest(
                    operator="time_series_forecast",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        if horizon is None or horizon <= 0:
            return OperatorOutput(
                status="FAILED",
                error_code="HORIZON_REQUIRED",
                error_message="Time-series forecasting requires an explicit forecast horizon.",
                manifest=ExecutionManifest(
                    operator="time_series_forecast",
                    columns_used=[time_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        if method not in {"naive_last_value", "holt_linear"}:
            return OperatorOutput(
                status="FAILED",
                error_code="FORECAST_METHOD_REQUIRED",
                error_message="Forecasting requires an explicit method: naive_last_value or holt_linear.",
                manifest=ExecutionManifest(operator="time_series_forecast", columns_used=[time_col], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        if not isinstance(frequency, str) or not frequency.strip():
            return OperatorOutput(
                status="FAILED",
                error_code="FREQUENCY_REQUIRED",
                error_message="Forecasting requires an explicit calendar frequency such as D, W, MS, or h.",
                manifest=ExecutionManifest(operator="time_series_forecast", columns_used=[time_col], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        try:
            frequency = canonicalize_pandas_frequency(frequency)
            offset = pd.tseries.frequencies.to_offset(frequency)
        except (TypeError, ValueError) as exc:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_FREQUENCY",
                error_message=f"Forecast frequency '{frequency}' is not a supported pandas interval: {exc}",
                manifest=ExecutionManifest(operator="time_series_forecast", columns_used=[time_col], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        if chart_type not in {"line", "none"}:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_CHART_TYPE",
                error_message="Forecast chart_type must be line or none.",
                manifest=ExecutionManifest(operator="time_series_forecast", columns_used=[time_col], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )

        # The compiler stores forecast value_column as ``target_column``.  Read
        # that canonical field first; falling back to subjects is retained only
        # for an already-persisted valid V2 intent, never for column guessing.
        target_col = intent.target_column if intent.target_column in df.columns else None
        if target_col is None and intent.subjects and intent.subjects[0] in df.columns:
            target_col = intent.subjects[0]

        if not target_col:
            return OperatorOutput(
                status="FAILED",
                error_code="TARGET_COLUMN_REQUIRED",
                error_message="Time-series forecasting requires an explicit numerical target column.",
                manifest=ExecutionManifest(
                    operator="time_series_forecast",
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
                error_code="TARGET_COLUMN_NOT_NUMERIC",
                error_message=f"Forecast target column '{target_col}' must be numeric.",
                manifest=ExecutionManifest(
                    operator="time_series_forecast",
                    columns_used=[time_col, target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                ),
            )

        explicit_fmt = (intent.arguments or {}).get("datetime_format")
        ts_df = df[[time_col, target_col]].dropna().copy()
        if explicit_fmt:
            try:
                from backend.ds_engine.datetime_parser import normalize_datetime_format, parse_datetime_column
                norm_fmt = normalize_datetime_format(explicit_fmt)
                parse_res = parse_datetime_column(ts_df[time_col], norm_fmt)
                if parse_res.unparseable_count > 0:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="DATETIME_PARSE_FAILED",
                        error_message=f"Datetime parsing failed for {parse_res.unparseable_count:,} non-null value(s) in '{time_col}' with declared format '{explicit_fmt}'.",
                        manifest=ExecutionManifest(operator="time_series_forecast", columns_used=[time_col, target_col], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                    )
                ts_df[time_col] = parse_res.series
            except ValueError as val_err:
                return OperatorOutput(
                    status="FAILED",
                    error_code="INVALID_DATETIME_FORMAT",
                    error_message=f"Invalid datetime format '{explicit_fmt}' for column '{time_col}': {val_err}",
                    manifest=ExecutionManifest(operator="time_series_forecast", columns_used=[time_col, target_col], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
        else:
            ts_df[time_col] = pd.to_datetime(ts_df[time_col], errors="coerce")
        ts_df = ts_df.dropna().sort_values(by=time_col)

        if ts_df[time_col].duplicated().any():
            return OperatorOutput(
                status="FAILED",
                error_code="DUPLICATE_TIME_INDEX",
                error_message="Forecasting requires one observation per timestamp; aggregate duplicate timestamps before forecasting.",
                manifest=ExecutionManifest(operator="time_series_forecast", columns_used=[time_col, target_col], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        minimum_observations = 4 if method == "holt_linear" else 1
        if len(ts_df) < minimum_observations:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_TEMPORAL_OBSERVATIONS",
                error_message=f"{method} forecasting requires at least {minimum_observations} complete, parseable temporal observations.",
                manifest=ExecutionManifest(
                    operator="time_series_forecast",
                    columns_used=[time_col, target_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                ),
            )

        observed_times = pd.DatetimeIndex(ts_df[time_col])
        expected_times = pd.date_range(start=observed_times[0], periods=len(observed_times), freq=offset)
        if not observed_times.equals(expected_times):
            return OperatorOutput(
                status="FAILED",
                error_code="IRREGULAR_TIME_GRID",
                error_message=(
                    f"Observed timestamps do not form the declared regular '{frequency}' grid. "
                    "Resample or aggregate the data explicitly before forecasting."
                ),
                manifest=ExecutionManifest(operator="time_series_forecast", columns_used=[time_col, target_col], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0, sorted_by=time_col),
            )

        future_dates = pd.date_range(start=observed_times[-1] + offset, periods=horizon, freq=offset)
        observed_values = pd.to_numeric(ts_df[target_col], errors="coerce").to_numpy(dtype=float)
        if method == "naive_last_value":
            forecast_values = np.repeat(observed_values[-1], horizon)
            method_label = "Naive last-value baseline"
        else:
            try:
                from statsmodels.tsa.holtwinters import Holt
                fitted = Holt(observed_values, damped_trend=True, initialization_method="estimated").fit(optimized=True)
                forecast_values = np.asarray(fitted.forecast(horizon), dtype=float)
            except Exception as exc:
                return OperatorOutput(
                    status="FAILED",
                    error_code="FORECAST_FIT_FAILED",
                    error_message=f"holt_linear forecast could not be fitted: {exc}",
                    manifest=ExecutionManifest(operator="time_series_forecast", columns_used=[time_col, target_col], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0, sorted_by=time_col),
                )
            method_label = "Holt damped linear trend"

        # ISO-8601 retains sub-day temporal resolution. Formatting every
        # forecast as a calendar date silently collapsed hourly/minutely
        # horizons into indistinguishable rows.
        fc_df = pd.DataFrame({
            "ds": [timestamp.isoformat() for timestamp in future_dates],
            "yhat": [round(float(value), 6) for value in forecast_values],
        })

        # ``chart_type`` is part of the public ToolSpec contract.  A table-only
        # request must not silently create a chart artifact just because this
        # operator knows how to draw one.
        img_b64 = None
        plotly_spec = None
        if chart_type == "line":
            plt.figure(figsize=(9, 4.5))
            plt.plot(ts_df[time_col].tail(50), ts_df[target_col].tail(50), label="Historical Data", color="#3b82f6", linewidth=2)
            plt.plot(future_dates, forecast_values, label=f"Forecast ({method_label})", color="#ef4444", linewidth=2, linestyle="--")
            plt.title(f"Time-Series Forecast: {target_col} (Next {horizon} periods)")
            plt.xlabel(time_col)
            plt.ylabel(target_col)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            plt.close()
            buf.seek(0)
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

            plotly_spec = {
                "data": [
                    {"type": "scatter", "mode": "lines", "name": "Historical", "x": [timestamp.isoformat() for timestamp in ts_df[time_col].tail(50)], "y": ts_df[target_col].tail(50).tolist()},
                    {"type": "scatter", "mode": "lines", "name": f"Forecast ({method_label})", "x": fc_df["ds"].tolist(), "y": fc_df["yhat"].tolist(), "line": {"dash": "dot"}}
                ],
                "layout": {"title": f"Forecast for {target_col} ({horizon} periods)"}
            }

        finding = f"Generated a **{horizon}-period forecast** for `{target_col}` using the explicitly selected {method_label} on a regular `{frequency}` grid. No calibrated prediction interval is claimed."

        c_type = chart_type
        manifest = ExecutionManifest(
            operator="time_series_forecast",
            columns_used=[time_col, target_col],
            statistics_computed=[method],
            chart_type=c_type,
            row_count_in=len(df),
            row_count_out=len(fc_df),
            sorted_by=time_col,
            assumptions=[f"Declared frequency={frequency}", f"Declared method={method}", "No calibrated prediction interval was computed."],
        )

        code = (
            "# DataPilot DS Engine: explicit-method time-series forecast\n"
            "import numpy as np\nimport pandas as pd\n"
            f"time_col = {time_col!r}\ntarget_col = {target_col!r}\nhorizon = {horizon!r}\nfrequency = {frequency!r}\nmethod = {method!r}\n"
            "series = df[[time_col, target_col]].dropna().copy()\n"
            "series[time_col] = pd.to_datetime(series[time_col], errors='raise')\n"
            "series = series.sort_values(time_col)\n"
            "future_index = pd.date_range(series[time_col].iloc[-1] + pd.tseries.frequencies.to_offset(frequency), periods=horizon, freq=frequency)\n"
            "if method == 'naive_last_value':\n"
            "    forecasts = np.repeat(series[target_col].iloc[-1], horizon)\n"
            "else:\n"
            "    from statsmodels.tsa.holtwinters import Holt\n"
            "    forecasts = Holt(series[target_col].to_numpy(dtype=float), damped_trend=True, initialization_method='estimated').fit(optimized=True).forecast(horizon)\n"
            "result_df = pd.DataFrame({'ds': future_index, 'yhat': forecasts})\nprint(result_df)\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": fc_df.to_dict(orient="records"), "columns": list(fc_df.columns), "row_count": len(fc_df)},
            dataframe=fc_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=finding,
            reproducible_code=code
        )
