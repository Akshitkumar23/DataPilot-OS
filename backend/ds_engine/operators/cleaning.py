"""
DataPilot OS — Deterministic Typed Operators: Data cleaning and feature transformation operators.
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

class DataCleaningOperator(BaseTypedOperator):
    """Explicit, column-scoped cleaning without a universal hidden recipe."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        initial_rows = len(df)
        args = intent.arguments or {}
        method = args.get("method")
        raw_columns = args.get("columns") or args.get("column") or []
        columns = [raw_columns] if isinstance(raw_columns, str) else list(raw_columns)
        if method not in {
            "drop_missing", "drop_nulls",
            "impute_mean", "impute_median", "impute_mode", "impute_constant",
            "remove_duplicates", "drop_duplicates",
            "clip_iqr"
        }:
            return OperatorOutput(
                status="FAILED", error_code="CLEANING_METHOD_REQUIRED",
                error_message="Cleaning requires an explicit supported method.",
                manifest=ExecutionManifest(operator="data_cleaning", columns_used=[], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        missing_columns = [column for column in columns if column not in df.columns]
        if missing_columns:
            return OperatorOutput(
                status="FAILED", error_code="COLUMN_NOT_FOUND",
                error_message=f"Cleaning column(s) {missing_columns} not found in dataset.",
                manifest=ExecutionManifest(operator="data_cleaning", columns_used=columns, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        if method not in ("remove_duplicates", "drop_duplicates", "drop_missing", "drop_nulls") and not columns:
            return OperatorOutput(
                status="FAILED", error_code="CLEANING_COLUMNS_REQUIRED",
                error_message=f"Cleaning method '{method}' requires explicit columns.",
                manifest=ExecutionManifest(operator="data_cleaning", columns_used=[], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )
        if not columns and method in {"drop_missing", "drop_nulls"}:
            cols_with_nulls = [c for c in df.columns if df[c].isnull().any()]
            columns = cols_with_nulls if cols_with_nulls else list(df.columns)
        null_counts = df[columns].isnull().sum().to_dict() if columns else {}
        clean_df = df.copy(deep=True)
        duplicates_removed = 0
        code_operation = ""
        if method in {"remove_duplicates", "drop_duplicates"}:
            subset = columns or None
            before = len(clean_df)
            clean_df = clean_df.drop_duplicates(subset=subset)
            duplicates_removed = before - len(clean_df)
            code_operation = f"clean_df = clean_df.drop_duplicates(subset={subset!r})"
        elif method in {"drop_missing", "drop_nulls"}:
            subset = columns or None
            clean_df = clean_df.dropna(subset=subset)
            code_operation = f"clean_df = clean_df.dropna(subset={subset!r})"
        elif method in {"impute_mean", "impute_median"}:
            non_numeric = [column for column in columns if not pd.api.types.is_numeric_dtype(clean_df[column])]
            if non_numeric:
                return OperatorOutput(
                    status="FAILED", error_code="NUMERIC_COLUMNS_REQUIRED",
                    error_message=f"{method} requires numeric columns; invalid: {non_numeric}.",
                    manifest=ExecutionManifest(operator="data_cleaning", columns_used=columns, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            statistic = "mean" if method == "impute_mean" else "median"
            for column in columns:
                clean_df[column] = clean_df[column].fillna(getattr(clean_df[column], statistic)())
            code_operation = f"clean_df[{columns!r}] = clean_df[{columns!r}].fillna(clean_df[{columns!r}].{statistic}())"
        elif method == "impute_constant":
            fill_value = args.get("fill_value")
            if fill_value is None:
                return OperatorOutput(
                    status="FAILED", error_code="FILL_VALUE_REQUIRED",
                    error_message="impute_constant requires an explicit fill_value.",
                    manifest=ExecutionManifest(operator="data_cleaning", columns_used=columns, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            for column in columns:
                clean_df[column] = clean_df[column].fillna(fill_value)
            code_operation = f"clean_df[{columns!r}] = clean_df[{columns!r}].fillna({fill_value!r})"
        elif method == "clip_iqr":
            non_numeric = [column for column in columns if not pd.api.types.is_numeric_dtype(clean_df[column])]
            if non_numeric:
                return OperatorOutput(
                    status="FAILED", error_code="NUMERIC_COLUMNS_REQUIRED",
                    error_message=f"clip_iqr requires numeric columns; invalid: {non_numeric}.",
                    manifest=ExecutionManifest(operator="data_cleaning", columns_used=columns, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )
            for column in columns:
                q25 = float(clean_df[column].quantile(0.25))
                q75 = float(clean_df[column].quantile(0.75))
                iqr = q75 - q25
                lower_bound = q25 - 1.5 * iqr
                upper_bound = q75 + 1.5 * iqr
                clean_df[column] = clean_df[column].clip(lower=lower_bound, upper=upper_bound)
            code_operation = f"# 1.5x IQR outlier clipping on {columns!r}\nfor col in {columns!r}:\n    q25 = clean_df[col].quantile(0.25)\n    q75 = clean_df[col].quantile(0.75)\n    iqr = q75 - q25\n    clean_df[col] = clean_df[col].clip(lower=q25 - 1.5 * iqr, upper=q75 + 1.5 * iqr)"
        else:
            for column in columns:
                modes = clean_df[column].mode(dropna=True)
                if modes.empty:
                    return OperatorOutput(
                        status="FAILED", error_code="IMPUTATION_VALUE_UNAVAILABLE",
                        error_message=f"Column '{column}' has no observed mode for imputation.",
                        manifest=ExecutionManifest(operator="data_cleaning", columns_used=columns, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                    )
                clean_df[column] = clean_df[column].fillna(modes.iloc[0])
            code_operation = "\n".join(f"clean_df[{column!r}] = clean_df[{column!r}].fillna(clean_df[{column!r}].mode(dropna=True).iloc[0])" for column in columns)

        res_records = []
        for col_name in columns or list(df.columns):
            res_records.append({
                "column": col_name,
                "initial_nulls": null_counts.get(col_name, int(df[col_name].isnull().sum())),
                "remaining_nulls": int(clean_df[col_name].isnull().sum())
            })

        res_df = pd.DataFrame(res_records)

        manifest = ExecutionManifest(
            operator="data_cleaning",
            columns_used=columns,
            statistics_computed=[method, "null_counts_before_after"],
            chart_type="none",
            row_count_in=initial_rows,
            row_count_out=len(clean_df)
        )

        finding = f"Applied declared cleaning method **{method}** to {columns or ['all columns']}. Removed **{duplicates_removed:,} duplicate row(s)** and retained {len(clean_df):,} rows."

        code = (
            "# DataPilot DS Engine: explicit column-scoped cleaning\n"
            "clean_df = df.copy(deep=True)\n"
            f"{code_operation}\n"
            "result_df = clean_df\n"
            "print(f'Cleaned shape: {clean_df.shape}')\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": res_df.to_dict(orient="records"), "columns": list(res_df.columns), "row_count": len(res_df)},
            dataframe=clean_df,
            manifest=manifest,
            written_finding=finding,
            reproducible_code=code
        )


class FeatureTransformationOperator(BaseTypedOperator):
    """Explicit, column-scoped transformation and feature engineering."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        initial_rows = len(df)
        args = intent.arguments or {}
        method = args.get("method")
        raw_columns = args.get("columns") or args.get("column") or []
        columns = [raw_columns] if isinstance(raw_columns, str) else list(raw_columns)

        valid_methods = {
            "minmax_scale", "normalize_minmax",
            "standardize", "z_score",
            "one_hot_encode",
            "yeo_johnson", "power_transform",
            "log_transform",
            "lag", "create_lag",
            "rolling", "create_rolling",
            "difference", "create_difference",
            "calendar_features", "create_calendar_features"
        }
        if method not in valid_methods:
            return OperatorOutput(
                status="FAILED", error_code="TRANSFORMATION_METHOD_REQUIRED",
                error_message=f"Transformation requires an explicit supported method. Got: '{method}'.",
                manifest=ExecutionManifest(operator="feature_transformation", columns_used=[], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )

        # ── FW-03 TEMPORAL FEATURE ENGINEERING HANDLERS ─────────────────────────
        temporal_methods = {
            "lag", "create_lag",
            "rolling", "create_rolling",
            "difference", "create_difference",
            "calendar_features", "create_calendar_features"
        }

        if method in temporal_methods:
            # 1. Resolve Time & Group Columns
            time_column = args.get("time_column") or intent.time_column
            if not time_column and intent.time_context:
                time_column = intent.time_context.time_column
            group_column = args.get("group_column")
            if not group_column and intent.time_context:
                group_column = intent.time_context.entity_id

            # Calendar features can accept time_column as column or vice-versa
            if method in ("calendar_features", "create_calendar_features") and not time_column and columns:
                time_column = columns[0]

            if not time_column:
                return OperatorOutput(
                    status="FAILED",
                    error_code="TEMPORAL_ORDER_REQUIRED",
                    error_message=f"Temporal feature engineering '{method}' requires an explicit 'time_column' to establish unambiguous chronological ordering.",
                    manifest=ExecutionManifest(
                        operator=f"feature_transformation_{method}",
                        columns_used=[c for c in columns if c in df.columns],
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=initial_rows,
                        row_count_out=0
                    )
                )

            if time_column not in df.columns:
                return OperatorOutput(
                    status="FAILED",
                    error_code="COLUMN_NOT_FOUND",
                    error_message=f"Declared time column '{time_column}' not found in dataset.",
                    manifest=ExecutionManifest(
                        operator=f"feature_transformation_{method}",
                        columns_used=[c for c in columns if c in df.columns],
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=initial_rows,
                        row_count_out=0
                    )
                )

            if group_column and group_column not in df.columns:
                return OperatorOutput(
                    status="FAILED",
                    error_code="COLUMN_NOT_FOUND",
                    error_message=f"Declared entity/group column '{group_column}' not found in dataset.",
                    manifest=ExecutionManifest(
                        operator=f"feature_transformation_{method}",
                        columns_used=[c for c in columns if c in df.columns],
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=initial_rows,
                        row_count_out=0
                    )
                )

            # Columns validation (for non-calendar features)
            if method not in ("calendar_features", "create_calendar_features"):
                if not columns:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="TRANSFORMATION_COLUMNS_REQUIRED",
                        error_message=f"Temporal transformation method '{method}' requires an explicit source column.",
                        manifest=ExecutionManifest(
                            operator=f"feature_transformation_{method}",
                            columns_used=[],
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )
                missing_columns = [col for col in columns if col not in df.columns]
                if missing_columns:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="COLUMN_NOT_FOUND",
                        error_message=f"Transformation column(s) {missing_columns} not found in dataset.",
                        manifest=ExecutionManifest(
                            operator=f"feature_transformation_{method}",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )

            transformed_df = df.copy(deep=True)
            warnings = []

            # Deterministic Stable Chronological Sort
            sort_keys = [group_column, time_column] if group_column else [time_column]
            transformed_df.sort_values(by=sort_keys, ascending=True, kind="mergesort", inplace=True)
            transformed_df.reset_index(drop=True, inplace=True)

            # Check for irregular time intervals
            try:
                if group_column:
                    sample_series = transformed_df.groupby(group_column)[time_column].apply(list).iloc[0]
                    series_slice = pd.Series(sample_series[:50])
                else:
                    series_slice = transformed_df[time_column].iloc[:50]

                if pd.api.types.is_numeric_dtype(series_slice):
                    diffs = series_slice.dropna().diff().dropna()
                    if diffs.nunique() > 1:
                        warnings.append("IRREGULAR_TIME_INTERVAL_WARNING: Timestamps are not evenly spaced. Lags represent row/event steps rather than fixed physical time durations.")
                else:
                    parsed_sample = pd.to_datetime(series_slice, errors="coerce")
                    if parsed_sample.notna().sum() >= 3:
                        diffs = parsed_sample.dropna().diff().dropna()
                        if diffs.nunique() > 1:
                            warnings.append("IRREGULAR_TIME_INTERVAL_WARNING: Timestamps are not evenly spaced. Lags represent row/event steps rather than fixed physical time durations.")
            except Exception:
                pass

            res_records = []
            code_operation = ""
            created_columns = []
            nan_count_introduced = 0
            new_name_override = args.get("new_name")

            # ── 1. CREATE_LAG ───────────────────────────────────────────
            if method in ("lag", "create_lag"):
                lag_order = args.get("lag_order")
                if lag_order is None:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="CLARIFICATION_REQUIRED",
                        error_message="create_lag requires an explicit 'lag_order' parameter (integer >= 1). No silent fallback permitted.",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_lag",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )
                try:
                    k = int(lag_order)
                except (ValueError, TypeError):
                    return OperatorOutput(
                        status="FAILED",
                        error_code="INVALID_LAG_ORDER",
                        error_message=f"Lag order must be a valid integer >= 1. Got: {lag_order}",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_lag",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )
                if k < 1:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="INVALID_LAG_ORDER",
                        error_message=f"Lag order must be >= 1 to prevent lookahead data leakage (k={k}). Zero or negative lags are strictly forbidden.",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_lag",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )

                for col in columns:
                    target_feature_name = new_name_override if (new_name_override and len(columns) == 1) else f"{col}__lag_{k}"
                    if target_feature_name in df.columns and not new_name_override:
                        return OperatorOutput(
                            status="FAILED",
                            error_code="COLUMN_COLLISION_ERROR",
                            error_message=f"Generated column '{target_feature_name}' already exists in the dataset. Provide an explicit 'new_name' to avoid collision.",
                            manifest=ExecutionManifest(
                                operator="feature_transformation_lag",
                                columns_used=columns,
                                statistics_computed=[],
                                chart_type="none",
                                row_count_in=initial_rows,
                                row_count_out=0
                            )
                        )
                    if group_column:
                        transformed_df[target_feature_name] = transformed_df.groupby(group_column)[col].shift(k)
                    else:
                        transformed_df[target_feature_name] = transformed_df[col].shift(k)
                    created_columns.append(target_feature_name)
                    n_nans = int(transformed_df[target_feature_name].isna().sum())
                    nan_count_introduced += n_nans
                    res_records.append({
                        "source_column": col,
                        "created_column": target_feature_name,
                        "lag_order": k,
                        "time_column": time_column,
                        "group_column": group_column,
                        "nan_count_introduced": n_nans,
                        "nan_handling": "retained"
                    })

                sort_str = f"['{group_column}', '{time_column}']" if group_column else f"['{time_column}']"
                shift_expr = f"transformed_df.groupby('{group_column}')[col].shift({k})" if group_column else f"transformed_df[col].shift({k})"
                code_operation = (
                    f"# Governed Lag Generation (k={k})\n"
                    f"transformed_df.sort_values(by={sort_str}, ascending=True, kind='mergesort', inplace=True)\n"
                    f"transformed_df.reset_index(drop=True, inplace=True)\n"
                    f"for col in {columns!r}:\n"
                    f"    transformed_df[f'{{col}}__lag_{k}'] = {shift_expr}\n"
                )

            # ── 2. CREATE_ROLLING ───────────────────────────────────────
            elif method in ("rolling", "create_rolling"):
                window_size = args.get("window_size")
                aggregation = args.get("aggregation")
                min_periods = args.get("min_periods")
                center = args.get("center", False)

                if center:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="CENTERED_ROLLING_PROHIBITED",
                        error_message="Centered rolling windows use future observations and cause lookahead leakage. Only trailing rolling windows (center=False) are permitted.",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_rolling",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )

                if window_size is None or aggregation is None:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="CLARIFICATION_REQUIRED",
                        error_message="create_rolling requires explicit 'window_size' (integer >= 2) and 'aggregation' ('mean'|'std'|'min'|'max'|'sum'). No silent fallback permitted.",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_rolling",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )

                try:
                    W = int(window_size)
                except (ValueError, TypeError):
                    return OperatorOutput(
                        status="FAILED",
                        error_code="INVALID_WINDOW_SIZE",
                        error_message=f"Window size must be an integer >= 2. Got: {window_size}",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_rolling",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )
                if W < 2:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="INVALID_WINDOW_SIZE",
                        error_message=f"Rolling window size must be >= 2. Got: {W}",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_rolling",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )

                agg_clean = str(aggregation).strip().lower()
                valid_aggs = {"mean", "std", "min", "max", "sum"}
                if agg_clean not in valid_aggs:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="INVALID_AGGREGATION",
                        error_message=f"Unsupported rolling aggregation '{aggregation}'. Supported: {sorted(valid_aggs)}.",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_rolling",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )

                min_p = int(min_periods) if min_periods is not None else W

                for col in columns:
                    # Target Leakage Guard: if rolling is applied to target column, shift(1) is mandatory to prevent current-step leakage
                    is_target = (col == intent.target_column) or (args.get("is_target", False))
                    target_feature_name = new_name_override if (new_name_override and len(columns) == 1) else f"{col}__roll_{agg_clean}_{W}"
                    if target_feature_name in df.columns and not new_name_override:
                        return OperatorOutput(
                            status="FAILED",
                            error_code="COLUMN_COLLISION_ERROR",
                            error_message=f"Generated column '{target_feature_name}' already exists in dataset. Provide an explicit 'new_name'.",
                            manifest=ExecutionManifest(
                                operator="feature_transformation_rolling",
                                columns_used=columns,
                                statistics_computed=[],
                                chart_type="none",
                                row_count_in=initial_rows,
                                row_count_out=0
                            )
                        )

                    # Non-numeric check
                    if not pd.api.types.is_numeric_dtype(transformed_df[col]):
                        return OperatorOutput(
                            status="FAILED",
                            error_code="NUMERIC_COLUMNS_REQUIRED",
                            error_message=f"Rolling window operations require numeric columns; '{col}' is non-numeric.",
                            manifest=ExecutionManifest(
                                operator="feature_transformation_rolling",
                                columns_used=columns,
                                statistics_computed=[],
                                chart_type="none",
                                row_count_in=initial_rows,
                                row_count_out=0
                            )
                        )

                    if group_column:
                        # Group-aware rolling
                        def _roll_group(sub_s: pd.Series) -> pd.Series:
                            s_work = sub_s.shift(1) if is_target else sub_s
                            r = s_work.rolling(window=W, min_periods=min_p, center=False)
                            return getattr(r, agg_clean)()

                        transformed_df[target_feature_name] = transformed_df.groupby(group_column)[col].transform(_roll_group)
                    else:
                        s_work = transformed_df[col].shift(1) if is_target else transformed_df[col]
                        r = s_work.rolling(window=W, min_periods=min_p, center=False)
                        transformed_df[target_feature_name] = getattr(r, agg_clean)()

                    created_columns.append(target_feature_name)
                    n_nans = int(transformed_df[target_feature_name].isna().sum())
                    nan_count_introduced += n_nans
                    res_records.append({
                        "source_column": col,
                        "created_column": target_feature_name,
                        "window_size": W,
                        "aggregation": agg_clean,
                        "min_periods": min_p,
                        "center": False,
                        "time_column": time_column,
                        "group_column": group_column,
                        "nan_count_introduced": n_nans,
                        "nan_handling": "retained"
                    })

                sort_str = f"['{group_column}', '{time_column}']" if group_column else f"['{time_column}']"
                code_operation = (
                    f"# Governed Trailing Rolling Window (W={W}, agg={agg_clean})\n"
                    f"transformed_df.sort_values(by={sort_str}, ascending=True, kind='mergesort', inplace=True)\n"
                    f"transformed_df.reset_index(drop=True, inplace=True)\n"
                    f"for col in {columns!r}:\n"
                    f"    r = transformed_df[col].rolling(window={W}, min_periods={min_p}, center=False)\n"
                    f"    transformed_df[f'{{col}}__roll_{agg_clean}_{W}'] = r.{agg_clean}()\n"
                )

            # ── 3. CREATE_DIFFERENCE ────────────────────────────────────
            elif method in ("difference", "create_difference"):
                lag_order = args.get("lag_order", 1)
                try:
                    k = int(lag_order)
                except (ValueError, TypeError):
                    return OperatorOutput(
                        status="FAILED",
                        error_code="INVALID_LAG_ORDER",
                        error_message=f"Difference order must be an integer >= 1. Got: {lag_order}",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_difference",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )
                if k < 1:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="INVALID_LAG_ORDER",
                        error_message=f"Differencing order must be >= 1 (k={k}).",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_difference",
                            columns_used=columns,
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )

                for col in columns:
                    if not pd.api.types.is_numeric_dtype(transformed_df[col]):
                        return OperatorOutput(
                            status="FAILED",
                            error_code="NUMERIC_COLUMNS_REQUIRED",
                            error_message=f"Differencing requires numeric columns; '{col}' is non-numeric.",
                            manifest=ExecutionManifest(
                                operator="feature_transformation_difference",
                                columns_used=columns,
                                statistics_computed=[],
                                chart_type="none",
                                row_count_in=initial_rows,
                                row_count_out=0
                            )
                        )
                    target_feature_name = new_name_override if (new_name_override and len(columns) == 1) else f"{col}__diff_{k}"
                    if target_feature_name in df.columns and not new_name_override:
                        return OperatorOutput(
                            status="FAILED",
                            error_code="COLUMN_COLLISION_ERROR",
                            error_message=f"Generated column '{target_feature_name}' already exists in dataset. Provide an explicit 'new_name'.",
                            manifest=ExecutionManifest(
                                operator="feature_transformation_difference",
                                columns_used=columns,
                                statistics_computed=[],
                                chart_type="none",
                                row_count_in=initial_rows,
                                row_count_out=0
                            )
                        )
                    if group_column:
                        transformed_df[target_feature_name] = transformed_df.groupby(group_column)[col].diff(k)
                    else:
                        transformed_df[target_feature_name] = transformed_df[col].diff(k)

                    created_columns.append(target_feature_name)
                    n_nans = int(transformed_df[target_feature_name].isna().sum())
                    nan_count_introduced += n_nans
                    res_records.append({
                        "source_column": col,
                        "created_column": target_feature_name,
                        "diff_order": k,
                        "time_column": time_column,
                        "group_column": group_column,
                        "nan_count_introduced": n_nans,
                        "nan_handling": "retained"
                    })

                sort_str = f"['{group_column}', '{time_column}']" if group_column else f"['{time_column}']"
                diff_expr = f"transformed_df.groupby('{group_column}')[col].diff({k})" if group_column else f"transformed_df[col].diff({k})"
                code_operation = (
                    f"# Governed Differencing (k={k})\n"
                    f"transformed_df.sort_values(by={sort_str}, ascending=True, kind='mergesort', inplace=True)\n"
                    f"transformed_df.reset_index(drop=True, inplace=True)\n"
                    f"for col in {columns!r}:\n"
                    f"    transformed_df[f'{{col}}__diff_{k}'] = {diff_expr}\n"
                )

            # ── 4. CREATE_CALENDAR_FEATURES ─────────────────────────────
            elif method in ("calendar_features", "create_calendar_features"):
                explicit_clean_fmt = (intent.arguments or {}).get("datetime_format")
                try:
                    if explicit_clean_fmt:
                        from backend.ds_engine.datetime_parser import normalize_datetime_format, parse_datetime_column
                        norm_clean_fmt = normalize_datetime_format(explicit_clean_fmt)
                        dt_parse_res = parse_datetime_column(transformed_df[time_column], norm_clean_fmt)
                        if dt_parse_res.unparseable_count > 0:
                            return OperatorOutput(
                                status="FAILED",
                                error_code="DATETIME_PARSE_FAILED",
                                error_message=f"Datetime parsing failed for {dt_parse_res.unparseable_count:,} non-null value(s) in '{time_column}' with declared format '{explicit_clean_fmt}'.",
                                manifest=ExecutionManifest(operator="feature_transformation_calendar", columns_used=[time_column], statistics_computed=[], chart_type="none", row_count_in=initial_rows, row_count_out=0)
                            )
                        dt_series = dt_parse_res.series
                    else:
                        dt_series = pd.to_datetime(transformed_df[time_column], errors="coerce")
                except ValueError as norm_err:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="INVALID_DATETIME_FORMAT",
                        error_message=f"Invalid datetime format '{explicit_clean_fmt}' for column '{time_column}': {norm_err}",
                        manifest=ExecutionManifest(operator="feature_transformation_calendar", columns_used=[time_column], statistics_computed=[], chart_type="none", row_count_in=initial_rows, row_count_out=0)
                    )
                except Exception as parse_err:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="INVALID_TIME_COLUMN",
                        error_message=f"Cannot extract calendar features: column '{time_column}' cannot be parsed as datetime ({parse_err}).",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_calendar",
                            columns_used=[time_column],
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )

                if dt_series.notna().sum() == 0:
                    return OperatorOutput(
                        status="FAILED",
                        error_code="INVALID_TIME_COLUMN",
                        error_message=f"Column '{time_column}' contains no parseable datetime values.",
                        manifest=ExecutionManifest(
                            operator="feature_transformation_calendar",
                            columns_used=[time_column],
                            statistics_computed=[],
                            chart_type="none",
                            row_count_in=initial_rows,
                            row_count_out=0
                        )
                    )

                # Check cardinality before adding components to avoid zero-variance/constant features
                extracted = {}
                if dt_series.dt.year.nunique() > 1:
                    extracted["year"] = dt_series.dt.year
                if dt_series.dt.month.nunique() > 1:
                    extracted["month"] = dt_series.dt.month
                if dt_series.dt.day.nunique() > 1:
                    extracted["day"] = dt_series.dt.day
                if dt_series.dt.dayofweek.nunique() > 1:
                    extracted["dayofweek"] = dt_series.dt.dayofweek
                    extracted["is_weekend"] = dt_series.dt.dayofweek.isin([5, 6]).astype(int)
                if dt_series.dt.quarter.nunique() > 1:
                    extracted["quarter"] = dt_series.dt.quarter
                if dt_series.dt.hour.nunique() > 1:
                    extracted["hour"] = dt_series.dt.hour

                # Fallback to standard set if low variance
                if not extracted:
                    extracted["year"] = dt_series.dt.year
                    extracted["month"] = dt_series.dt.month
                    extracted["day"] = dt_series.dt.day
                    extracted["dayofweek"] = dt_series.dt.dayofweek

                for comp, series_val in extracted.items():
                    comp_col_name = f"{time_column}__{comp}"
                    transformed_df[comp_col_name] = series_val
                    created_columns.append(comp_col_name)
                    res_records.append({
                        "source_column": time_column,
                        "created_column": comp_col_name,
                        "component": comp,
                        "nan_count_introduced": int(series_val.isna().sum()),
                        "nan_handling": "retained"
                    })

                code_operation = (
                    f"# Governed Calendar Feature Extraction\n"
                    f"dt_s = pd.to_datetime(transformed_df['{time_column}'], errors='coerce')\n"
                    + "\n".join([f"transformed_df['{time_column}__{k}'] = dt_s.dt.{k}" for k in extracted.keys() if k != "is_weekend"])
                    + (f"\ntransformed_df['{time_column}__is_weekend'] = dt_s.dt.dayofweek.isin([5, 6]).astype(int)" if "is_weekend" in extracted else "")
                    + "\n"
                )

            res_df = pd.DataFrame(res_records)
            entities_count = int(transformed_df[group_column].nunique()) if group_column else 1

            manifest = ExecutionManifest(
                operator=f"feature_transformation_{method}",
                columns_used=list(dict.fromkeys(columns + [time_column] + ([group_column] if group_column else []))),
                statistics_computed=[method] + created_columns,
                chart_type="none",
                row_count_in=initial_rows,
                row_count_out=len(transformed_df),
                warnings=warnings,
                sorted_by=time_column,
                partitioned_by=group_column
            )

            finding = (
                f"Generated {len(created_columns)} temporal feature(s) ({', '.join(created_columns)}) using "
                f"method **{method}** sorted by `{time_column}`"
                + (f" across {entities_count} entity groups in `{group_column}`." if group_column else ".")
                + f" Introduced {nan_count_introduced} initial NaN boundary value(s) (retained)."
            )

            code = (
                "# DataPilot DS Engine: Leakage-Safe Governed Temporal Feature Engineering\n"
                "transformed_df = df.copy(deep=True)\n"
                f"{code_operation}\n"
                "result_df = transformed_df\n"
                f"print(f'Engineered shape: {{transformed_df.shape}}')\n"
            )

            return OperatorOutput(
                status="SUCCEEDED",
                data={
                    "records": res_df.to_dict(orient="records"),
                    "columns": list(res_df.columns),
                    "row_count": len(res_df),
                    "created_columns": created_columns,
                    "nan_count_introduced": nan_count_introduced,
                    "affected_entities": entities_count
                },
                dataframe=transformed_df,
                manifest=manifest,
                written_finding=finding,
                reproducible_code=code
            )

        # ── CLASSICAL FEATURE TRANSFORMATIONS (MinMax, Standardize, One-Hot, etc.) ──
        if not columns:
            return OperatorOutput(
                status="FAILED", error_code="TRANSFORMATION_COLUMNS_REQUIRED",
                error_message=f"Transformation method '{method}' requires explicit columns.",
                manifest=ExecutionManifest(operator="feature_transformation", columns_used=[], statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )

        missing_columns = [col for col in columns if col not in df.columns]
        if missing_columns:
            return OperatorOutput(
                status="FAILED", error_code="COLUMN_NOT_FOUND",
                error_message=f"Transformation column(s) {missing_columns} not found in dataset.",
                manifest=ExecutionManifest(operator="feature_transformation", columns_used=columns, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
            )

        # Non-numeric validation for numeric transforms
        numeric_methods = {
            "minmax_scale", "normalize_minmax",
            "standardize", "z_score",
            "yeo_johnson", "power_transform",
            "log_transform"
        }
        if method in numeric_methods:
            non_numeric = [col for col in columns if not pd.api.types.is_numeric_dtype(df[col])]
            if non_numeric:
                return OperatorOutput(
                    status="FAILED", error_code="NUMERIC_COLUMNS_REQUIRED",
                    error_message=f"{method} requires numeric columns; invalid non-numeric column(s): {non_numeric}.",
                    manifest=ExecutionManifest(operator="feature_transformation", columns_used=columns, statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0),
                )

        transformed_df = df.copy(deep=True)
        code_operation = ""

        if method in {"minmax_scale", "normalize_minmax"}:
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            transformed_df[columns] = scaler.fit_transform(transformed_df[columns])
            code_operation = f"from sklearn.preprocessing import MinMaxScaler\nscaler = MinMaxScaler()\ntransformed_df[{columns!r}] = scaler.fit_transform(transformed_df[{columns!r}])"

        elif method in {"standardize", "z_score"}:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            transformed_df[columns] = scaler.fit_transform(transformed_df[columns])
            code_operation = f"from sklearn.preprocessing import StandardScaler\nscaler = StandardScaler()\ntransformed_df[{columns!r}] = scaler.fit_transform(transformed_df[{columns!r}])"

        elif method == "one_hot_encode":
            transformed_df = pd.get_dummies(transformed_df, columns=columns, dtype=int)
            code_operation = f"transformed_df = pd.get_dummies(transformed_df, columns={columns!r}, dtype=int)"

        elif method in {"yeo_johnson", "power_transform"}:
            from sklearn.preprocessing import PowerTransformer
            pt = PowerTransformer(method="yeo-johnson", standardize=False)
            transformed_df[columns] = pt.fit_transform(transformed_df[columns])
            code_operation = f"from sklearn.preprocessing import PowerTransformer\npt = PowerTransformer(method='yeo-johnson', standardize=False)\ntransformed_df[{columns!r}] = pt.fit_transform(transformed_df[{columns!r}])"

        elif method == "log_transform":
            for col in columns:
                min_val = float(transformed_df[col].min())
                if min_val < 0:
                    shift = abs(min_val) + 1.0
                    transformed_df[col] = np.log(transformed_df[col] + shift)
                else:
                    transformed_df[col] = np.log1p(transformed_df[col])
            code_operation = f"# Log transform on {columns!r}\nfor col in {columns!r}:\n    min_val = float(transformed_df[col].min())\n    if min_val < 0:\n        transformed_df[col] = np.log(transformed_df[col] + abs(min_val) + 1.0)\n    else:\n        transformed_df[col] = np.log1p(transformed_df[col])"

        res_records = []
        for col_name in columns:
            res_records.append({
                "column": col_name,
                "method": method,
                "status": "transformed"
            })
        res_df = pd.DataFrame(res_records)

        manifest = ExecutionManifest(
            operator="feature_transformation",
            columns_used=columns,
            statistics_computed=[method],
            chart_type="none",
            row_count_in=initial_rows,
            row_count_out=len(transformed_df)
        )

        finding = f"Applied declared transformation method **{method}** to {columns}. Resulting dataset shape: {transformed_df.shape[0]:,} rows, {transformed_df.shape[1]} columns."

        code = (
            "# DataPilot DS Engine: explicit column-scoped feature transformation\n"
            "transformed_df = df.copy(deep=True)\n"
            f"{code_operation}\n"
            "result_df = transformed_df\n"
            f"print(f'Transformed shape: {{transformed_df.shape}}')\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": res_df.to_dict(orient="records"), "columns": list(res_df.columns), "row_count": len(res_df)},
            dataframe=transformed_df,
            manifest=manifest,
            written_finding=finding,
            reproducible_code=code
        )
