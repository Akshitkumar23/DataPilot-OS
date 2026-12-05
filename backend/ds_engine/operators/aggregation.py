"""
DataPilot OS — Deterministic Typed Operators: Group aggregation and correlation operators.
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

class GroupAggregationOperator(BaseTypedOperator):
    """Vectorized Group Aggregation across multiple dimensions and metrics."""

    @staticmethod
    def _conditional_rate_mask(df: pd.DataFrame, condition: FilterSpec) -> pd.Series:
        """Evaluate a validated predicate as a vectorized boolean numerator mask.

        This mirrors the typed filter semantics without using ``DataFrame.query``
        or treating the numerator as a prerequisite filter.  The latter is
        essential: filtering first would collapse a conditional rate to 100%.
        """
        series = df[condition.column]
        operator = condition.operator
        value = condition.value

        if pd.api.types.is_numeric_dtype(series) and isinstance(value, str):
            value_clean = value.strip().lower()
            if value_clean in ("true", "yes", "failure", "failed", "positive", "1"):
                value = 1
            elif value_clean in ("false", "no", "normal", "negative", "0"):
                value = 0
            else:
                numeric_value = pd.to_numeric(value, errors="coerce")
                if pd.notna(numeric_value):
                    value = numeric_value

        if operator == FilterOperator.EQ:
            return series.eq(value).fillna(False)
        if operator == FilterOperator.NEQ:
            return series.ne(value).fillna(False)
        if operator == FilterOperator.GT:
            return series.gt(value).fillna(False)
        if operator == FilterOperator.GTE:
            return series.ge(value).fillna(False)
        if operator == FilterOperator.LT:
            return series.lt(value).fillna(False)
        if operator == FilterOperator.LTE:
            return series.le(value).fillna(False)
        if operator == FilterOperator.IN:
            if not isinstance(value, list):
                raise ValueError("The 'in' numerator condition requires a list value.")
            return series.isin(value).fillna(False)
        if operator == FilterOperator.NOT_IN:
            if not isinstance(value, list):
                raise ValueError("The 'not_in' numerator condition requires a list value.")
            return (~series.isin(value)).fillna(False)
        if operator == FilterOperator.CONTAINS:
            if value is None:
                raise ValueError("The 'contains' numerator condition requires a value.")
            return series.astype(str).str.contains(str(value), case=False, na=False, regex=False)
        if operator in (FilterOperator.IS_NULL, FilterOperator.MISSING):
            return series.isna()
        if operator == FilterOperator.IS_NOT_NULL:
            return series.notna()
        raise ValueError(f"Unsupported conditional-rate operator '{operator}'.")

    def _execute_conditional_rate(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        raw_condition: Any,
    ) -> OperatorOutput:
        """Compute a generic condition/total cohort rate with auditable evidence."""
        requested_dims = list(dict.fromkeys(intent.grouping or []))
        if not requested_dims:
            return OperatorOutput(
                status="FAILED",
                error_code="GROUP_BY_REQUIRED",
                error_message="Conditional-rate analysis requires explicit grouping dimensions.",
                manifest=ExecutionManifest(
                    operator="conditional_rate", columns_used=[], statistics_computed=[],
                    chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        missing_dims = [column for column in requested_dims if column not in df.columns]
        if missing_dims:
            return OperatorOutput(
                status="FAILED",
                error_code="COLUMN_NOT_FOUND",
                error_message=f"Requested grouping column(s) {missing_dims} not found in dataset.",
                manifest=ExecutionManifest(
                    operator="conditional_rate", columns_used=requested_dims,
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        try:
            condition = FilterSpec.model_validate(raw_condition)
        except Exception as exc:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_FILTER_SPEC",
                error_message=f"Conditional-rate numerator condition is invalid: {exc}",
                manifest=ExecutionManifest(
                    operator="conditional_rate", columns_used=requested_dims,
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        if condition.column not in df.columns:
            return OperatorOutput(
                status="FAILED",
                error_code="COLUMN_NOT_FOUND",
                error_message=f"Requested numerator condition column '{condition.column}' not found in dataset.",
                manifest=ExecutionManifest(
                    operator="conditional_rate", columns_used=requested_dims + [condition.column],
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        value_required = {
            FilterOperator.EQ, FilterOperator.NEQ, FilterOperator.GT,
            FilterOperator.GTE, FilterOperator.LT, FilterOperator.LTE,
            FilterOperator.IN, FilterOperator.NOT_IN, FilterOperator.CONTAINS,
        }
        if condition.operator in value_required and condition.value is None:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_FILTER_SPEC",
                error_message=f"Numerator operator '{condition.operator.value}' requires an explicit value.",
                manifest=ExecutionManifest(
                    operator="conditional_rate", columns_used=requested_dims + [condition.column],
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        try:
            numerator_mask = self._conditional_rate_mask(df, condition)
        except (TypeError, ValueError) as exc:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_FILTER_SPEC",
                error_message=f"Unable to apply conditional-rate numerator predicate: {exc}",
                manifest=ExecutionManifest(
                    operator="conditional_rate", columns_used=requested_dims + [condition.column],
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        total_count = df.groupby(requested_dims, dropna=False).size().rename("total_count")
        matching_count = (
            df.loc[numerator_mask]
            .groupby(requested_dims, dropna=False)
            .size()
            .rename("matching_count")
        )
        res_df = total_count.to_frame().join(matching_count, how="left")
        res_df["matching_count"] = res_df["matching_count"].fillna(0).astype("int64")
        res_df["total_count"] = res_df["total_count"].astype("int64")
        res_df["rate"] = res_df["matching_count"] / res_df["total_count"]
        res_df["rate_percent"] = res_df["rate"] * 100.0
        res_df = res_df.reset_index()

        tool_args = intent.arguments or {}
        min_group_size = tool_args.get("min_group_size")
        if min_group_size is not None:
            if isinstance(min_group_size, bool) or not isinstance(min_group_size, int) or min_group_size < 1:
                return OperatorOutput(
                    status="FAILED",
                    error_code="INVALID_MIN_GROUP_SIZE",
                    error_message="min_group_size must be a positive integer.",
                    manifest=ExecutionManifest(
                        operator="conditional_rate", columns_used=requested_dims + [condition.column],
                        statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                    ),
                )
            res_df = res_df.loc[res_df["total_count"] >= min_group_size].copy()

        sort_by = tool_args.get("sort_by")
        direction = tool_args.get("direction")
        if sort_by is not None:
            if sort_by not in {"rate_percent", "matching_count", "total_count"}:
                return OperatorOutput(
                    status="FAILED",
                    error_code="INVALID_SORT_SPEC",
                    error_message="Conditional-rate sort_by must be rate_percent, matching_count, or total_count.",
                    manifest=ExecutionManifest(
                        operator="conditional_rate", columns_used=requested_dims + [condition.column],
                        statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                    ),
                )
            if direction not in {"asc", "desc"}:
                return OperatorOutput(
                    status="FAILED",
                    error_code="INVALID_SORT_SPEC",
                    error_message="Conditional-rate ranking requires direction 'asc' or 'desc'.",
                    manifest=ExecutionManifest(
                        operator="conditional_rate", columns_used=requested_dims + [condition.column],
                        statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                    ),
                )
            res_df = res_df.sort_values(sort_by, ascending=(direction == "asc"), kind="mergesort")
        elif direction is not None:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_SORT_SPEC",
                error_message="Conditional-rate direction requires an explicit sort_by metric.",
                manifest=ExecutionManifest(
                    operator="conditional_rate", columns_used=requested_dims + [condition.column],
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        requested_limit = tool_args.get("limit")
        if requested_limit is not None:
            if isinstance(requested_limit, bool) or not isinstance(requested_limit, int) or requested_limit < 1:
                return OperatorOutput(
                    status="FAILED",
                    error_code="INVALID_LIMIT",
                    error_message="Conditional-rate limit must be a positive integer.",
                    manifest=ExecutionManifest(
                        operator="conditional_rate", columns_used=requested_dims + [condition.column],
                        statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                    ),
                )
            res_df = res_df.head(requested_limit).copy()

        if res_df.empty:
            threshold_text = f" with min_group_size={min_group_size}" if min_group_size is not None else ""
            return OperatorOutput(
                status="FAILED",
                error_code="NO_ELIGIBLE_SEGMENTS",
                error_message=f"No segment has eligible denominator records{threshold_text}.",
                manifest=ExecutionManifest(
                    operator="conditional_rate", columns_used=requested_dims + [condition.column],
                    statistics_computed=["matching_count", "total_count", "rate", "rate_percent"],
                    chart_type="none", row_count_in=len(df), row_count_out=0,
                    filters_applied=[{"column": condition.column, "operator": condition.operator.value, "value": condition.value}],
                ),
            )

        chart_type = tool_args.get("chart_type")
        if chart_type not in {"bar", "none"}:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_CHART_TYPE",
                error_message="Conditional-rate chart_type must be 'bar' or 'none'.",
                manifest=ExecutionManifest(
                    operator="conditional_rate", columns_used=requested_dims + [condition.column],
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        labels = res_df[requested_dims].astype(str).agg(" | ".join, axis=1)
        img_b64: Optional[str] = None
        plotly_spec: Optional[Dict[str, Any]] = None
        if chart_type == "bar":
            plt.figure(figsize=(max(9, min(16, len(res_df) * 0.55)), 4.8))
            plt.bar(labels, res_df["rate_percent"], color="#6366f1", edgecolor="black", alpha=0.85)
            plt.title(f"Conditional Rate by {' / '.join(requested_dims)}")
            plt.xlabel(" / ".join(requested_dims))
            plt.ylabel("Rate (%)")
            plt.xticks(rotation=45, ha="right")
            plt.ylim(bottom=0)
            plt.grid(True, axis="y", alpha=0.3)
            plt.tight_layout()
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            plt.close()
            buf.seek(0)
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            plotly_spec = {
                "data": [{
                    "type": "bar", "x": labels.tolist(), "y": res_df["rate_percent"].round(6).tolist(),
                    "customdata": res_df[["matching_count", "total_count"]].to_numpy().tolist(),
                    "hovertemplate": "%{x}<br>Rate: %{y:.2f}%<br>Matches: %{customdata[0]}<br>Total: %{customdata[1]}<extra></extra>",
                }],
                "layout": {
                    "title": f"Conditional Rate by {' / '.join(requested_dims)}",
                    "xaxis": {"title": " / ".join(requested_dims)},
                    "yaxis": {"title": "Rate (%)", "rangemode": "tozero"},
                },
            }

        predicate_text = f"{condition.column} {condition.operator.value} {condition.value!r}"
        threshold_text = f"; retained cohorts with at least {min_group_size:,} records" if min_group_size is not None else ""
        finding = (
            f"Computed the conditional rate for `{predicate_text}` across {len(res_df):,} "
            f"segment(s) defined by `{', '.join(requested_dims)}`{threshold_text}. "
            "Each rate is matching_count / total_count; the table exposes both counts."
        )
        manifest = ExecutionManifest(
            operator="conditional_rate",
            columns_used=requested_dims + [condition.column],
            filters_applied=[{"column": condition.column, "operator": condition.operator.value, "value": condition.value}],
            statistics_computed=["matching_count", "total_count", "rate", "rate_percent"],
            chart_type=chart_type,
            row_count_in=len(df),
            row_count_out=len(res_df),
        )
        condition_dict = condition.model_dump(mode="json")
        code = (
            "# DataPilot DS Engine: Conditional Rate by Segment\n"
            f"group_by = {requested_dims!r}\n"
            f"condition = {condition_dict!r}\n"
            "series = df[condition['column']]\n"
            "if condition['operator'] == 'eq':\n"
            "    numerator_mask = series.eq(condition['value'])\n"
            "elif condition['operator'] == 'neq':\n"
            "    numerator_mask = series.ne(condition['value'])\n"
            "elif condition['operator'] == 'in':\n"
            "    numerator_mask = series.isin(condition['value'])\n"
            "elif condition['operator'] == 'not_in':\n"
            "    numerator_mask = ~series.isin(condition['value'])\n"
            "elif condition['operator'] == 'contains':\n"
            "    numerator_mask = series.astype(str).str.contains(str(condition['value']), case=False, na=False, regex=False)\n"
            "elif condition['operator'] == 'gt':\n"
            "    numerator_mask = series.gt(condition['value'])\n"
            "elif condition['operator'] == 'gte':\n"
            "    numerator_mask = series.ge(condition['value'])\n"
            "elif condition['operator'] == 'lt':\n"
            "    numerator_mask = series.lt(condition['value'])\n"
            "elif condition['operator'] == 'lte':\n"
            "    numerator_mask = series.le(condition['value'])\n"
            "elif condition['operator'] in ('is_null', 'missing'):\n"
            "    numerator_mask = series.isna()\n"
            "elif condition['operator'] == 'is_not_null':\n"
            "    numerator_mask = series.notna()\n"
            "else:\n"
            "    raise ValueError('Unsupported typed numerator operator')\n"
            "total_count = df.groupby(group_by, dropna=False).size().rename('total_count')\n"
            "matching_count = df.loc[numerator_mask].groupby(group_by, dropna=False).size().rename('matching_count')\n"
            "result_df = total_count.to_frame().join(matching_count, how='left').fillna({'matching_count': 0}).reset_index()\n"
            "result_df['rate'] = result_df['matching_count'] / result_df['total_count']\n"
            "result_df['rate_percent'] = result_df['rate'] * 100\n"
            "print(result_df)\n"
        )
        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": res_df.head(50).to_dict(orient="records"), "columns": list(res_df.columns), "row_count": len(res_df)},
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=finding,
            reproducible_code=code,
        )

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        rate_condition = (intent.arguments or {}).get("numerator_condition")
        if rate_condition is not None:
            return self._execute_conditional_rate(df, intent, rate_condition)

        # Explicit parsing is applied to an execution copy only. It is never
        # guessed from a name, locale, or sample value; parse failures remain
        # visible rather than being silently coerced to another convention.
        work_df = df.copy()
        parsed_datetime_columns: List[str] = []
        parse_assumptions: List[str] = []
        raw_datetime_parses = (intent.arguments or {}).get("datetime_parses", [])
        if not isinstance(raw_datetime_parses, list):
            return OperatorOutput(
                status="FAILED", error_code="INVALID_DATETIME_PARSE_SPEC",
                error_message="datetime_parses must be a list of {column, format} specifications.",
                manifest=ExecutionManifest(operator="group_aggregation", columns_used=[], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        for parse_spec in raw_datetime_parses:
            if not isinstance(parse_spec, dict):
                return OperatorOutput(
                    status="FAILED", error_code="INVALID_DATETIME_PARSE_SPEC",
                    error_message="Each datetime parse specification must contain an exact column and format.",
                    manifest=ExecutionManifest(operator="group_aggregation", columns_used=[], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            parse_column = parse_spec.get("column")
            parse_format = parse_spec.get("format")
            if not isinstance(parse_column, str) or parse_column not in work_df.columns or not isinstance(parse_format, str) or not parse_format:
                return OperatorOutput(
                    status="FAILED", error_code="INVALID_DATETIME_PARSE_SPEC",
                    error_message="Each datetime parse needs an existing exact column name and a non-empty strptime format.",
                    manifest=ExecutionManifest(operator="group_aggregation", columns_used=[], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            try:
                from backend.ds_engine.datetime_parser import normalize_datetime_format, parse_datetime_column
                normalized_format = normalize_datetime_format(parse_format)
            except ValueError as norm_err:
                return OperatorOutput(
                    status="FAILED", error_code="INVALID_DATETIME_FORMAT",
                    error_message=f"Invalid datetime format '{parse_format}' for column '{parse_column}': {norm_err}",
                    manifest=ExecutionManifest(operator="group_aggregation", columns_used=[parse_column], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            parse_res = parse_datetime_column(work_df[parse_column], normalized_format)
            if parse_res.unparseable_count > 0:
                return OperatorOutput(
                    status="FAILED", error_code="DATETIME_PARSE_FAILED",
                    error_message=f"Datetime parsing failed for {parse_res.unparseable_count:,} non-null value(s) in '{parse_column}' with declared format '{parse_format}'.",
                    manifest=ExecutionManifest(operator="group_aggregation", columns_used=[parse_column], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            work_df[parse_column] = parse_res.series
            parsed_datetime_columns.append(parse_column)
            parse_assumptions.append(f"Parsed {parse_column} using declared format={normalized_format}")

        dims = [c for c in intent.grouping if c in df.columns]
        if not dims and intent.requires_grouping:
            return OperatorOutput(
                status="FAILED",
                error_code="GROUP_BY_REQUIRED",
                error_message="Group aggregation requires explicit grouping dimensions.",
                manifest=ExecutionManifest(
                    operator="group_aggregation",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        if not intent.subjects and intent.requires_grouping:
            return OperatorOutput(
                status="FAILED",
                error_code="SUBJECT_COLUMNS_REQUIRED",
                error_message="Group aggregation requires explicit metric subject columns.",
                manifest=ExecutionManifest(
                    operator="group_aggregation",
                    columns_used=dims,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        missing = [c for c in intent.subjects if c not in df.columns]
        if missing:
            return OperatorOutput(
                status="FAILED",
                error_code="COLUMN_NOT_FOUND",
                error_message=f"Requested metric column(s) {missing} not found in dataset.",
                manifest=ExecutionManifest(
                    operator="group_aggregation",
                    columns_used=dims + [c for c in intent.subjects if c in df.columns],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        mets = [c for c in intent.subjects if c in df.columns and c not in dims]

        declared_aggregations = [
            str(req.value if hasattr(req, "value") else req).lower()
            for req in intent.statistical_requirements
        ]
        if not declared_aggregations and (intent.arguments or {}).get("aggregation"):
            arg_agg = str(intent.arguments.get("aggregation")).strip().lower()
            if arg_agg in ("avg", "average"):
                arg_agg = "mean"
            declared_aggregations = [arg_agg]
        allowed_aggregations = {"sum", "mean", "count", "min", "max", "median"}
        agg_name = next((name for name in declared_aggregations if name in allowed_aggregations), None)
        if mets and agg_name is None:
            return OperatorOutput(
                status="FAILED",
                error_code="AGGREGATION_REQUIRED",
                error_message="Grouped metric analysis requires an explicit aggregation: sum, mean, count, min, max, or median.",
                manifest=ExecutionManifest(operator="group_aggregation", columns_used=dims + mets, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        if not mets:
            agg_name = "count"
        elif agg_name != "count":
            non_numeric = [column for column in mets if not pd.api.types.is_numeric_dtype(work_df[column])]
            if non_numeric:
                return OperatorOutput(
                    status="FAILED",
                    error_code="METRIC_COLUMN_NOT_NUMERIC",
                    error_message=f"Aggregation '{agg_name}' requires numeric metric column(s); found non-numeric: {non_numeric}.",
                    manifest=ExecutionManifest(operator="group_aggregation", columns_used=dims + mets, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )

        if dims and mets:
            if agg_name == "count":
                res_df = work_df.groupby(dims, dropna=False)[mets].count().reset_index()
            else:
                res_df = work_df.groupby(dims, dropna=False).agg({metric: agg_name for metric in mets}).reset_index()
            y_col = mets[0]
        elif dims:
            res_df = work_df.groupby(dims, dropna=False).size().reset_index(name="count")
            y_col = "count"
        elif mets:
            # Overall aggregate: a single result row, with no invented
            # grouping category.  For count, pandas count() correctly reports
            # non-null observations of the explicitly named metric.
            result_values = {
                metric: (work_df[metric].count() if agg_name == "count" else work_df[metric].agg(agg_name))
                for metric in mets
            }
            res_df = pd.DataFrame([result_values])
            y_col = mets[0]
        else:
            # Overall record count has no metric subject by design.
            res_df = pd.DataFrame({"count": [len(work_df)]})
            y_col = "count"

        chart_kind = str(
            (intent.visualization.type if intent.visualization else None)
            or (intent.arguments or {}).get("chart_type")
            or "none"
        ).lower()
        if chart_kind not in {"bar", "line", "none"}:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_CHART_TYPE",
                error_message="Group aggregation chart_type must be bar, line, or none.",
                manifest=ExecutionManifest(operator="group_aggregation", columns_used=dims + mets, statistics_computed=[agg_name], chart_type="none", row_count_in=len(df), row_count_out=0),
            )

        dim_col = dims[0] if dims else None
        res_df_preview = res_df.head(100)
        img_b64 = None
        plotly_spec = None
        if chart_kind != "none" and dims:
            plt.figure(figsize=(9, 4.5))
            traces = []
            if chart_kind == "line":
                series_dims = dims[1:]
                grouped = [(None, res_df_preview)] if not series_dims else res_df_preview.groupby(series_dims, dropna=False, sort=False)
                for key, frame in grouped:
                    key_values = key if isinstance(key, tuple) else (key,)
                    label = "Aggregate" if not series_dims else ", ".join(
                        f"{column}={value}" for column, value in zip(series_dims, key_values)
                    )
                    frame = frame.sort_values(dim_col)
                    x_values = frame[dim_col].tolist()
                    y_values = frame[y_col].tolist()
                    plt.plot(x_values, y_values, marker="o", linewidth=2, label=label)
                    traces.append({"type": "scatter", "mode": "lines+markers", "name": label, "x": x_values, "y": y_values})
                if series_dims:
                    plt.legend(title=", ".join(series_dims))
            else:
                labels = (
                    res_df_preview[dim_col].astype(str)
                    if len(dims) == 1
                    else res_df_preview[dims].astype(str).agg(" | ".join, axis=1)
                )
                values = res_df_preview[y_col].tolist()
                plt.bar(labels, values, color="#6366f1", edgecolor="black", alpha=0.85)
                traces.append({"type": "bar", "x": labels.tolist(), "y": values})
            plt.title(f"{agg_name.title()} {y_col} by {', '.join(dims)}")
            plt.xlabel(dim_col if chart_kind == "line" else " | ".join(dims))
            plt.ylabel(f"{agg_name.title()} {y_col}")
            plt.xticks(rotation=45, ha="right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            plt.close()
            buf.seek(0)
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            plotly_spec = {
                "data": traces,
                "layout": {"title": f"{agg_name.title()} {y_col} by {', '.join(dims)}", "xaxis": {"title": dim_col}, "yaxis": {"title": f"{agg_name.title()} {y_col}"}},
            }

        finding = (
            f"Computed overall {agg_name} of `{y_col}` from {len(df):,} rows."
            if not dims else
            f"Computed {agg_name} of `{y_col}` across {len(res_df):,} group(s) defined by {', '.join(f'`{d}`' for d in dims)} from {len(df):,} rows."
        )
        manifest = ExecutionManifest(
            operator="group_aggregation",
            columns_used=list(dict.fromkeys(dims + mets + parsed_datetime_columns)),
            statistics_computed=[agg_name],
            chart_type=chart_kind,
            row_count_in=len(df),
            row_count_out=len(res_df),
            assumptions=parse_assumptions,
        )
        from backend.ds_engine.datetime_parser import normalize_datetime_format
        parse_code = "".join(
            f"df[{column!r}] = pd.to_datetime(df[{column!r}], format={normalize_datetime_format(format_string)!r}, errors='raise')\n"
            for column, format_string in (
                (parse_spec["column"], parse_spec["format"])
                for parse_spec in raw_datetime_parses
            )
        )
        code = (
            "# DataPilot DS Engine: typed group aggregation\n"
            "df = df.copy()\n"
            + parse_code
            + f"group_by = {dims!r}\nmetric_columns = {mets!r}\naggregation = {agg_name!r}\n"
            + "result_df = (df.groupby(group_by, dropna=False)[metric_columns].count().reset_index() "
            + "if aggregation == 'count' else df.groupby(group_by, dropna=False).agg({column: aggregation for column in metric_columns}).reset_index())\n"
            + "print(result_df)\n"
        ) if dims and mets else (
            "# DataPilot DS Engine: typed grouped record count\n"
            "df = df.copy()\n"
            + parse_code
            + f"result_df = df.groupby({dims!r}, dropna=False).size().reset_index(name='count')\nprint(result_df)\n"
        ) if dims else (
            "# DataPilot DS Engine: typed overall aggregation\n"
            "df = df.copy()\n"
            + parse_code
            + f"metric_columns = {mets!r}\naggregation = {agg_name!r}\n"
            + "result_df = (pd.DataFrame([{column: df[column].count() for column in metric_columns}]) "
            + "if metric_columns and aggregation == 'count' else (pd.DataFrame([{column: df[column].agg(aggregation) for column in metric_columns}]) if metric_columns else pd.DataFrame({'count': [len(df)]})))\n"
            + "print(result_df)\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": res_df.head(50).to_dict(orient="records"), "columns": list(res_df.columns), "row_count": len(res_df)},
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=finding,
            reproducible_code=code
        )


class CorrelationOperator(BaseTypedOperator):
    """Executes only the explicit, typed correlation contract supplied by the planner."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        def fail(code: str, message: str, columns: Optional[List[str]] = None) -> OperatorOutput:
            return OperatorOutput(
                status="FAILED",
                error_code=code,
                error_message=message,
                manifest=ExecutionManifest(
                    operator="correlation_analysis",
                    columns_used=columns or [],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                ),
            )

        if intent.correlation_spec is None:
            return fail(
                "CORRELATION_SPEC_REQUIRED",
                "Correlation execution requires an explicit typed analysis mode, relationship form, methods, chart type, smoother, and expected direction.",
                intent.subjects,
            )
        spec: CorrelationSpec = intent.correlation_spec

        if not intent.subjects:
            return fail("SUBJECT_COLUMNS_REQUIRED", "Correlation analysis requires explicit numerical subject columns.")

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        subjects = [c for c in intent.subjects if c in df.columns and c in num_cols]

        if len(subjects) < 2:
            return fail("INSUFFICIENT_NUMERIC_COLUMNS", "Correlation analysis requires at least 2 numerical features.", subjects)

        if spec.analysis_mode == "pairwise":
            if len(subjects) != 2:
                return fail(
                    "PAIRWISE_COLUMN_COUNT_INVALID",
                    "Pairwise correlation analysis requires exactly two valid numeric subject columns.",
                    subjects,
                )
            valid_df = df[subjects].apply(pd.to_numeric, errors="coerce").dropna()
            if len(valid_df) < 3:
                return fail(
                    "INSUFFICIENT_VALID_PAIRS",
                    "Pairwise correlation analysis requires at least three complete numeric pairs.",
                    subjects,
                )

            try:
                from scipy import stats
                from statsmodels.nonparametric.smoothers_lowess import lowess
            except ImportError as exc:
                return fail(
                    "MISSING_ANALYTICAL_DEPENDENCY",
                    f"Pairwise correlation dependency is unavailable: {exc}",
                    subjects,
                )

            x_col, y_col = subjects
            x = valid_df[x_col].to_numpy()
            y = valid_df[y_col].to_numpy()
            record: Dict[str, Any] = {
                "feature_x": x_col,
                "feature_y": y_col,
                "valid_pair_count": int(len(valid_df)),
                "analysis_mode": spec.analysis_mode,
                "relationship_form": spec.relationship_form,
                "expected_direction": spec.expected_direction,
            }
            statistics_computed: List[str] = []
            coefficients: Dict[str, float] = {}
            if "pearson" in spec.correlation_methods:
                pearson = stats.pearsonr(x, y)
                coefficients["pearson"] = float(pearson.statistic)
                record["pearson_r"] = float(pearson.statistic)
                record["pearson_p_value"] = float(pearson.pvalue)
                statistics_computed.append("pearson_correlation")
            if "spearman" in spec.correlation_methods:
                spearman = stats.spearmanr(x, y, nan_policy="omit")
                coefficients["spearman"] = float(spearman.statistic)
                record["spearman_rho"] = float(spearman.statistic)
                record["spearman_p_value"] = float(spearman.pvalue)
                statistics_computed.append("spearman_rank_correlation")
            if "kendall" in spec.correlation_methods:
                kendall = stats.kendalltau(x, y, nan_policy="omit")
                coefficients["kendall"] = float(kendall.statistic)
                record["kendall_tau"] = float(kendall.statistic)
                record["kendall_p_value"] = float(kendall.pvalue)
                statistics_computed.append("kendall_rank_correlation")
            if "pearson" in coefficients and "spearman" in coefficients:
                record["abs_rank_linear_gap"] = abs(abs(coefficients["spearman"]) - abs(coefficients["pearson"]))

            direction_coefficient = coefficients.get("spearman", coefficients.get("pearson", coefficients.get("kendall", 0.0)))
            observed_direction = "positive" if direction_coefficient > 0 else "negative" if direction_coefficient < 0 else "zero"
            direction_matches = spec.expected_direction == "unspecified" or observed_direction == spec.expected_direction
            record["observed_direction"] = observed_direction
            record["direction_matches_request"] = direction_matches
            res_df = pd.DataFrame([record])

            img_b64: Optional[str] = None
            plotly_spec: Optional[Dict[str, Any]] = None
            if spec.chart_type == "scatter":
                plt.figure(figsize=(9, 6))
                plt.scatter(x, y, alpha=0.22, s=12, color="#3b82f6", edgecolors="none", label="Observed pairs")
                plot_data = [{"type": "scatter", "mode": "markers", "name": "Observed pairs", "x": x.tolist(), "y": y.tolist(), "marker": {"size": 4, "opacity": 0.25}}]
                if spec.smoother == "lowess":
                    smoothed = lowess(endog=y, exog=x, frac=0.2, it=1, return_sorted=True)
                    plt.plot(smoothed[:, 0], smoothed[:, 1], color="#ef4444", linewidth=2.2, label="LOWESS smoother")
                    plot_data.append({"type": "scatter", "mode": "lines", "name": "LOWESS smoother", "x": smoothed[:, 0].tolist(), "y": smoothed[:, 1].tolist(), "line": {"color": "#ef4444", "width": 2}})
                    statistics_computed.append("lowess_descriptive_smoother")
                stats_label = ", ".join(f"{name}={value:.3f}" for name, value in coefficients.items())
                plt.title(f"{spec.relationship_form.title()} pairwise association: {x_col} vs {y_col}\n{stats_label}")
                plt.xlabel(x_col)
                plt.ylabel(y_col)
                plt.legend()
                plt.grid(True, alpha=0.25)
                plt.tight_layout()
                buf = io.BytesIO()
                plt.savefig(buf, format="png", dpi=110)
                plt.close()
                buf.seek(0)
                img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                plotly_spec = {"data": plot_data, "layout": {"title": f"{spec.relationship_form.title()} pairwise association: {x_col} vs {y_col}", "xaxis": {"title": x_col}, "yaxis": {"title": y_col}}}

            warnings = ["LOWESS is a descriptive smoother and does not establish causation."] if spec.smoother == "lowess" else []
            if not direction_matches:
                warnings.append(f"Observed {observed_direction} association does not support the requested {spec.expected_direction} direction.")
            r_val = coefficients.get("pearson", coefficients.get("spearman", coefficients.get("kendall", 0.0)))
            finding = (
                f"Computed {', '.join(spec.correlation_methods)} correlation between '{x_col}' and '{y_col}' "
                f"(r = {r_val:.4f}) across {len(valid_df):,} complete pairs; observed direction is {observed_direction}."
            )
            if not direction_matches:
                finding += f" This does not support the requested {spec.expected_direction} direction."
            if spec.smoother == "lowess":
                finding += " The LOWESS curve visualizes the requested nonlinear form but is descriptive, not causal proof."
            manifest = ExecutionManifest(
                operator="correlation_analysis",
                columns_used=subjects,
                statistics_computed=statistics_computed,
                chart_type=spec.chart_type,
                row_count_in=len(df),
                row_count_out=len(res_df),
                assumptions=["Correlation measures association, not causation."],
                warnings=warnings,
            )
            code = (
                "# DataPilot DS Engine: Typed Pairwise Correlation Analysis\n"
                "from scipy import stats\n"
                "from statsmodels.nonparametric.smoothers_lowess import lowess\n"
                f"x_col, y_col = {x_col!r}, {y_col!r}\n"
                "pairs = df[[x_col, y_col]].apply(pd.to_numeric, errors='coerce').dropna()\n"
                f"# Requested methods: {spec.correlation_methods!r}; smoother: {spec.smoother!r}\n"
                "result_df = pairs.describe().T\n"
            )
            return OperatorOutput(
                status="SUCCEEDED",
                data={"records": res_df.to_dict(orient="records"), "columns": list(res_df.columns), "row_count": len(res_df)},
                dataframe=res_df,
                manifest=manifest,
                plot_image_base64=img_b64,
                plotly_spec=plotly_spec,
                written_finding=finding,
                reproducible_code=code,
            )

        method = spec.correlation_methods[0]
        corr_df = df[subjects].corr(method=method)
        res_df = corr_df.reset_index().rename(columns={"index": "feature"})
        img_b64 = None
        plotly_spec = None
        if spec.chart_type == "heatmap":
            plt.figure(figsize=(8, 6))
            plt.imshow(corr_df, cmap="coolwarm", vmin=-1, vmax=1)
            plt.colorbar(label=f"{method.title()} correlation")
            plt.xticks(range(len(subjects)), subjects, rotation=45, ha="right")
            plt.yticks(range(len(subjects)), subjects)
            plt.title(f"{method.title()} correlation matrix: " + ", ".join(subjects[:4]))
            plt.tight_layout()
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            plt.close()
            buf.seek(0)
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            plotly_spec = {"data": [{"type": "heatmap", "z": corr_df.values.tolist(), "x": subjects, "y": subjects, "colorscale": "RdBu", "zmin": -1, "zmax": 1}], "layout": {"title": f"{method.title()} correlation heatmap"}}
        manifest = ExecutionManifest(
            operator="correlation_analysis",
            columns_used=subjects,
            statistics_computed=[f"{method}_correlation"],
            chart_type=spec.chart_type,
            row_count_in=len(df),
            row_count_out=len(res_df),
            assumptions=["Correlation measures association, not causation."],
        )
        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": res_df.to_dict(orient="records"), "columns": list(res_df.columns), "row_count": len(res_df)},
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=f"Computed a {method.title()} correlation matrix across {len(subjects)} continuous numerical features ({', '.join(subjects)}).",
            reproducible_code=(
                "# DataPilot DS Engine: Typed Correlation Matrix\n"
                f"subjects = {subjects!r}\n"
                f"result_df = df[subjects].corr(method={method!r}).reset_index()\n"
            ),
        )
