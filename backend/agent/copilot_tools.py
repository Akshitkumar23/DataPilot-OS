"""
DataPilot OS — Unified Copilot Tool Catalog & Executor.
Wraps DataPilot's discovery, SQL, EDA/statistics/causal/survival/ML/forecast/visualization,
governance/PII/reconciliation/reporting/receipts, and authorized workspace tools with flat
Qwen/Ollama-compatible OpenAI schemas, strict Pydantic validation, PII redaction, and Plan/Act gating.
"""
from __future__ import annotations

import ast
import base64
import concurrent.futures
import contextlib
import difflib
import hashlib
import inspect
import io
import json
import logging
import os
import platform
import re
import secrets
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Type, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.core.execution_trace import (
    format_target,
    resolve_origin,
    sanitize_for_trace,
    trace_event,
)

logger = logging.getLogger(__name__)

MAX_OBSERVATION_CHARS = 4500
MAX_SAMPLE_ROWS = 15

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|COPY|ATTACH|DETACH|INSTALL|LOAD|PRAGMA|CALL|EXPORT|IMPORT)\b",
    re.IGNORECASE,
)


class _CopilotArgModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Tool Argument Schemas (Flattened cleanly for Qwen/Ollama via flatten_schema_for_ollama)
# ---------------------------------------------------------------------------

class ListDatasetsArgs(_CopilotArgModel):
    include_profiles: bool = Field(default=False, description="Include column summary metadata for each dataset.")


class SwitchDatasetArgs(_CopilotArgModel):
    dataset_id: str = Field(description="Target dataset_id from list_datasets to make active.")


class ConnectDatasetArgs(_CopilotArgModel):
    file_path: str = Field(description="Local file path (.csv, .xlsx, .parquet, .json, .sqlite) or dataset folder path.")
    sheet_name: Optional[str] = Field(default=None, description="Optional Excel sheet name.")
    table_name: Optional[str] = Field(default=None, description="Optional SQLite table name.")


class ProfileDatasetArgs(_CopilotArgModel):
    dataset_id: Optional[str] = Field(default=None, description="Dataset ID to profile; defaults to active dataset.")


class QuerySQLArgs(_CopilotArgModel):
    query: str = Field(description="Read-only DuckDB SELECT/WITH SQL query against table 'active_dataset'.")


class AggregateOrGroupArgs(_CopilotArgModel):
    group_by: List[str] = Field(min_length=1, description="Categorical or temporal columns to group by.")
    metric: Optional[str] = Field(default=None, description="Numeric column to aggregate (omit for record count).")
    aggregation: Literal["sum", "mean", "count", "min", "max", "median"] = Field(default="count", description="Aggregation function.")
    order: Literal["asc", "desc"] = Field(default="desc", description="Sort direction for aggregated results.")
    limit: Optional[int] = Field(default=20, ge=1, le=500, description="Maximum rows to return.")
    chart_type: Optional[Literal["bar", "line", "none"]] = Field(
        default=None,
        description="Chart type: set 'line' if user requests a line chart or trend, 'bar' for bar chart, else 'none'.",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            copied = dict(data)
            agg = str(copied.get("aggregation") or "").strip().lower()
            if agg in ("avg", "average"):
                copied["aggregation"] = "mean"
            ct = str(copied.get("chart_type") or "").strip().lower()
            if ct == "pie":
                copied["chart_type"] = "bar"
            elif ct == "" and "chart_type" in copied:
                copied["chart_type"] = None
            elif ct in ("bar", "line", "none"):
                copied["chart_type"] = ct
            return copied
        return data


_COPILOT_FILTER_OP_ALIASES: Dict[str, str] = {
    "=": "==",
    "eq": "==",
    "equal": "==",
    "equals": "==",
    "<>": "!=",
    "neq": "!=",
    "ne": "!=",
    "not_equal": "!=",
    "not equal": "!=",
    "gt": ">",
    "greater": ">",
    "greater_than": ">",
    "gte": ">=",
    "greater_or_equal": ">=",
    "greater_than_or_equal": ">=",
    "lt": "<",
    "less": "<",
    "less_than": "<",
    "lte": "<=",
    "less_or_equal": "<=",
    "less_than_or_equal": "<=",
    "isin": "in",
    "not in": "not_in",
    "notin": "not_in",
    "like": "contains",
    "includes": "contains",
    "isnull": "is_null",
    "is null": "is_null",
    "isna": "is_null",
    "notnull": "is_not_null",
    "is not null": "is_not_null",
    "notna": "is_not_null",
    "not_null": "is_not_null",
}


def _normalize_filter_operator(raw_op: Any) -> Any:
    if not isinstance(raw_op, str):
        return raw_op
    key = raw_op.strip().lower()
    return _COPILOT_FILTER_OP_ALIASES.get(key, raw_op.strip())


class FilterConditionArgs(_CopilotArgModel):
    column: str = Field(description="Exact column name to filter on.")
    operator: Literal["==", "!=", ">", ">=", "<", "<=", "in", "not_in", "contains", "is_null", "is_not_null"] = Field(description="Comparison operator.")
    value: Optional[Any] = Field(default=None, description="Threshold or target value (omit for is_null/is_not_null).")

    @model_validator(mode="before")
    @classmethod
    def _normalize_operator(cls, data: Any) -> Any:
        if isinstance(data, dict) and "operator" in data and data["operator"] is not None:
            copied = dict(data)
            copied["operator"] = _normalize_filter_operator(copied["operator"])
            return copied
        return data


class FilterAndSortArgs(_CopilotArgModel):
    filters: Optional[List[FilterConditionArgs]] = Field(default=None, description="Structured filter predicates.")
    column: Optional[str] = Field(default=None, description="Single filter column shorthand.")
    operator: Optional[Literal["==", "!=", ">", ">=", "<", "<=", "in", "not_in", "contains", "is_null", "is_not_null"]] = Field(default=None, description="Single filter operator shorthand.")
    value: Optional[Any] = Field(default=None, description="Single filter value shorthand.")
    sort_by: Optional[str] = Field(default=None, description="Optional column to sort filtered rows by.")
    order: Literal["asc", "desc"] = Field(default="desc", description="Sort order when sort_by is given.")
    limit: Optional[int] = Field(default=50, ge=1, le=1000, description="Maximum rows to return.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_operator(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("operator") is not None:
            copied = dict(data)
            copied["operator"] = _normalize_filter_operator(copied["operator"])
            return copied
        return data


class CleanNullsArgs(_CopilotArgModel):
    method: Literal[
        "drop_missing", "drop_duplicates", "impute_mean", "impute_median",
        "impute_mode", "impute_constant", "clip_iqr",
    ] = Field(description="Explicit data cleaning strategy.")
    columns: Optional[List[str]] = Field(default=None, description="Target columns; omit to apply across applicable columns.")
    fill_value: Optional[Any] = Field(default=None, description="Constant fill value when method='impute_constant'.")


_TRANSFORM_METHOD_ALIASES: Dict[str, str] = {
    "minmax_scale": "normalize_minmax",
    "z_score": "standardize",
    "power_transform": "yeo_johnson",
    "lag": "create_lag",
    "rolling": "create_rolling",
    "difference": "create_difference",
    "calendar_features": "create_calendar_features",
}


class TransformFeaturesArgs(_CopilotArgModel):
    method: Literal[
        "standardize", "normalize_minmax", "one_hot_encode", "log_transform",
        "yeo_johnson", "create_lag", "create_rolling", "create_difference", "create_calendar_features",
    ] = Field(description="Feature engineering transformation method.")
    columns: List[str] = Field(min_length=1, description="Exact column names to transform.")
    window: Optional[int] = Field(default=None, ge=1, description="Window size for rolling/lag/difference transforms.")
    lag_order: Optional[int] = Field(default=None, ge=1, description="Lag or differencing step order (integer >= 1).")
    window_size: Optional[int] = Field(default=None, ge=2, description="Rolling window size (integer >= 2).")
    aggregation: Optional[Literal["mean", "std", "min", "max", "sum"]] = Field(
        default=None,
        description="Rolling aggregation ('mean', 'std', 'min', 'max', 'sum').",
    )
    time_column: Optional[str] = Field(default=None, description="Optional temporal ordering column for time transforms.")
    group_column: Optional[str] = Field(default=None, description="Optional entity/partition column for grouped time transforms.")
    datetime_format: Optional[str] = Field(default=None, description="Optional explicit strptime format for calendar features.")
    new_name: Optional[str] = Field(default=None, description="Optional explicit output column name override.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("method") is not None:
            copied = dict(data)
            m = str(copied["method"]).strip().lower()
            copied["method"] = _TRANSFORM_METHOD_ALIASES.get(m, m)
            return copied
        return data


class DiagnoseMissingnessArgs(_CopilotArgModel):
    columns: Optional[List[str]] = Field(default=None, description="Target columns with missingness; omit to inspect all.")
    covariate_cols: Optional[List[str]] = Field(default=None, description="Covariate columns to test MCAR/MAR dependence.")
    action: Literal["diagnose", "impute", "diagnose_and_impute"] = Field(default="diagnose", description="Diagnose only or diagnose and impute.")
    impute: bool = Field(default=False, description="Set true to apply group-stratified imputation.")
    impute_method: Optional[Literal["mean", "median", "mode", "zero", "group_median", "group_mean", "group_mode"]] = Field(default=None, description="Imputation strategy.")
    group_by_col: Optional[str] = Field(default=None, description="Grouping column for stratified imputation.")
    preserve_indicators: bool = Field(default=True, description="Keep '<col>_is_missing' binary flag columns.")
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5, description="FDR significance level.")
    chart_type: Optional[Literal["heatmap", "none"]] = Field(default="heatmap", description="Chart output type.")


class RunStatisticalAnalysisArgs(_CopilotArgModel):
    analysis_type: Literal[
        "eda_data", "correlate_data", "statistical_test", "detect_anomalies",
        "cluster_data", "pca_analysis", "survival_analysis", "ab_experiment",
        "simpson_paradox_check", "sessionize_events",
    ] = Field(default="eda_data", description="Analytical operator to run.")
    columns: Optional[List[str]] = Field(default=None, description="Target numeric or categorical columns.")
    target_column: Optional[str] = Field(default=None, description="Target/outcome/metric column.")
    group_column: Optional[str] = Field(default=None, description="Grouping/variant/cohort column.")
    time_column: Optional[str] = Field(default=None, description="Timestamp/duration column.")
    event_column: Optional[str] = Field(default=None, description="Event status/action column.")
    entity_column: Optional[str] = Field(default=None, description="Entity/user ID column for sessionization or clustering.")
    confounder_cols: Optional[List[str]] = Field(default=None, description="Confounder strata columns for simpson_paradox_check.")
    method: Optional[str] = Field(default=None, description="Method variant (e.g. pearson, spearman, iqr, zscore, isolation_forest, ttest, mannwhitney, anova, chi2).")
    n_clusters: Optional[int] = Field(default=None, ge=2, le=30, description="Cluster count k for cluster_data or n_components for pca_analysis.")
    sensitivity: Optional[float] = Field(default=None, gt=0.0, description="Threshold/contamination for anomaly detection.")
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5, description="Statistical significance level.")
    extra_params: Optional[Dict[str, Any]] = Field(default=None, description="Additional operator-specific parameters.")
    chart_type: Optional[str] = Field(default=None, description="Requested chart type when applicable.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            work = dict(data)
            if "operator" in work and "analysis_type" not in work:
                work["analysis_type"] = work.pop("operator")
            if "arguments" in work and "extra_params" not in work:
                work["extra_params"] = work.pop("arguments")
            return work
        return data


class ForecastTimeseriesArgs(_CopilotArgModel):
    time_column: str = Field(description="Datetime/date column.")
    target_column: str = Field(description="Numeric metric column to forecast.")
    model_type: Literal["naive", "autoreg", "arima", "sarimax"] = Field(default="arima", description="Forecasting algorithm.")
    horizon: int = Field(default=7, ge=1, le=365, description="Number of future periods to forecast.")
    datetime_format: Optional[str] = Field(default=None, description="Optional explicit strptime format string.")


class TrainAutoMLArgs(_CopilotArgModel):
    target_column: str = Field(description="Exact target column name to predict.")
    feature_columns: Optional[List[str]] = Field(default=None, description="Predictor columns; omit to use validated non-target columns.")
    task: Literal["auto", "classification", "regression"] = Field(default="auto", description="Supervised task type.")
    algorithm: Literal["auto", "random_forest", "decision_tree", "gradient_boosting", "logistic_regression", "ridge", "linear_regression", "automl"] = Field(default="auto", description="Algorithm or AutoML tournament.")
    validation_strategy: Literal["split", "cross_validation", "time_series_split"] = Field(default="split", description="Validation split strategy.")
    test_size: float = Field(default=0.2, gt=0.05, lt=0.5, description="Holdout test fraction.")
    cv_folds: int = Field(default=5, ge=2, le=20, description="Cross-validation folds when using cross_validation.")
    time_column: Optional[str] = Field(default=None, description="Temporal column required for time_series_split.")
    allow_leakage_features: bool = Field(default=False, description="Only set true after user confirms retrospective feature use despite high target predictability.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_task_type(cls, data: Any) -> Any:
        if isinstance(data, dict):
            work = dict(data)
            if "task_type" in work and "task" not in work:
                work["task"] = work.pop("task_type")
            if str(work.get("validation_strategy") or "").strip().lower() == "cv":
                work["validation_strategy"] = "cross_validation"
            return work
        return data


class PredictWithModelArgs(_CopilotArgModel):
    model_id: Optional[str] = Field(default=None, description="Trained model_id; omit to use the latest model for the active dataset (or overall).")
    rows: Optional[List[Dict[str, Any]]] = Field(default=None, description="Optional explicit list of feature row dicts to score; omit to score the active dataset.")
    output_column: str = Field(default="prediction", min_length=1, description="Column name for predicted outputs.")
    save_to_active_dataset: bool = Field(default=False, description="Set true to append prediction column onto the active dataset in memory.")
    max_preview_rows: int = Field(default=25, ge=1, le=100, description="Maximum scored preview rows returned in observation.")


class PivotTableArgs(_CopilotArgModel):
    index: Union[str, List[str]] = Field(description="Row index column or list of columns.")
    columns: Optional[Union[str, List[str]]] = Field(default=None, description="Optional column pivot dimension(s).")
    values: Optional[str] = Field(default=None, description="Numeric value column to aggregate (omit for record-count cross-tab).")
    aggfunc: Literal["sum", "mean", "count", "min", "max", "median"] = Field(default="sum", description="Aggregation function.")
    include_totals: bool = Field(default=True, description="Include row/column Total margins.")
    fill_value: Optional[float] = Field(default=0.0, description="Fill value for empty pivot cells.")
    max_rows: int = Field(default=50, ge=1, le=200, description="Maximum rows returned in pivot table.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_pivot_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            work = dict(data)
            agg = str(work.get("aggfunc") or "").strip().lower()
            if agg in ("avg", "average"):
                work["aggfunc"] = "mean"
            elif agg:
                work["aggfunc"] = agg
            for k in ("columns", "values"):
                if isinstance(work.get(k), str) and not work[k].strip():
                    work[k] = None
            return work
        return data


class JoinDatasetsArgs(_CopilotArgModel):
    left_dataset_id: Optional[str] = Field(default=None, description="Left dataset_id; defaults to active dataset if omitted.")
    right_dataset_id: str = Field(min_length=1, description="Right dataset_id from list_datasets to join with.")
    on: Optional[Union[str, List[str]]] = Field(default=None, description="Shared join key column(s) present in both datasets.")
    left_on: Optional[Union[str, List[str]]] = Field(default=None, description="Left dataset join key column(s) when names differ.")
    right_on: Optional[Union[str, List[str]]] = Field(default=None, description="Right dataset join key column(s) when names differ.")
    how: Literal["inner", "left", "right", "outer"] = Field(default="inner", description="Join type.")
    suffix_left: str = Field(default="_left", description="Suffix for overlapping non-key columns from left dataset.")
    suffix_right: str = Field(default="_right", description="Suffix for overlapping non-key columns from right dataset.")
    output_name: Optional[str] = Field(default=None, description="Optional friendly name for the merged dataset.")
    set_active: bool = Field(default=True, description="Set merged dataset as active dataset.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_join_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            work = dict(data)
            how = str(work.get("how") or "").strip().lower()
            if how in ("full", "full_outer"):
                work["how"] = "outer"
            elif how:
                work["how"] = how
            for k in ("left_dataset_id", "output_name"):
                if isinstance(work.get(k), str) and not work[k].strip():
                    work[k] = None
            return work
        return data


class ExportDatasetArgs(_CopilotArgModel):
    output_path: str = Field(min_length=1, description="Output file path inside the authorized workspace.")
    format: Literal["auto", "csv", "xlsx", "parquet", "json"] = Field(default="auto", description="Export format ('auto' infers from file extension).")
    overwrite: bool = Field(default=False, description="Allow overwriting an existing file.")


class GenerateChartArgs(_CopilotArgModel):
    query: str = Field(default="Plot chart", description="Natural language chart instruction describing what to visualize.")
    chart_type: Optional[Literal["bar", "line", "scatter", "histogram", "box", "heatmap", "pie"]] = Field(default=None, description="Chart type.")
    x_field: Optional[str] = Field(default=None, description="X-axis / category / distribution column name.")
    y_field: Optional[str] = Field(default=None, description="Y-axis numeric column name.")
    aggregation: Optional[Literal["sum", "mean", "count", "min", "max", "raw"]] = Field(default=None, description="Aggregation on y_field.")
    title: Optional[str] = Field(default=None, description="Chart title.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict) and "chart_type" in data:
            work = dict(data)
            ct = str(work.get("chart_type") or "").strip().lower()
            alias_map = {
                "": None,
                "hist": "histogram",
                "boxplot": "box",
                "box_plot": "box",
                "donut": "pie",
                "corr_heatmap": "heatmap",
                "correlation_heatmap": "heatmap",
            }
            work["chart_type"] = alias_map.get(ct, ct)
            return work
        return data


class AuditPIIArgs(_CopilotArgModel):
    action: Literal["scan", "tokenize", "audit_log"] = Field(default="scan", description="Scan for PII, tokenize columns in-memory, or inspect audit ledger.")
    columns: Optional[List[str]] = Field(default=None, description="Optional target columns for tokenization.")


class ReconcileFolderArgs(_CopilotArgModel):
    folder_path: str = Field(description="Local directory path containing multi-file customer exports to reconcile.")


class GenerateReportArgs(_CopilotArgModel):
    title: Optional[str] = Field(default=None, description="Optional custom title for the governed analytical report.")


class ExportReceiptArgs(_CopilotArgModel):
    receipt_id: Optional[str] = Field(default=None, description="Receipt ID to inspect/export; defaults to latest receipt.")
    format: Literal["json", "html"] = Field(default="json", description="Export artifact format.")


# Workspace Tool Schemas
class WsListDirectoryArgs(_CopilotArgModel):
    path: Optional[str] = Field(default=None, description="Directory or drive path (e.g. D:\\projects, C:\\Users\\..., Desktop, or relative path); defaults to active workspace.")
    recursive: bool = Field(default=False, description="Recursively list subdirectories.")
    max_depth: int = Field(default=2, ge=1, le=5, description="Maximum directory traversal depth.")


class WsReadFileArgs(_CopilotArgModel):
    path: str = Field(description="Relative or absolute file path within authorized workspace.")
    line_start: Optional[int] = Field(default=None, ge=1, description="Starting 1-based line number.")
    line_end: Optional[int] = Field(default=None, ge=1, description="Ending 1-based line number.")
    cursor: Optional[int] = Field(default=None, ge=0, description="Byte cursor returned by a previous truncated read.")
    max_bytes: int = Field(default=262144, ge=1, le=262144, description="Bounded bytes to read (maximum 256 KiB).")

    @model_validator(mode="before")
    @classmethod
    def _normalize_lines(cls, data: Any) -> Any:
        if isinstance(data, dict):
            work = dict(data)
            if "start_line" in work and "line_start" not in work:
                work["line_start"] = work.pop("start_line")
            if "end_line" in work and "line_end" not in work:
                work["line_end"] = work.pop("end_line")
            return work
        return data


class WsSearchFilesArgs(_CopilotArgModel):
    pattern: str = Field(default="*", description="Filename glob pattern or substring (e.g. '*resume*', '*.csv').")
    path: Optional[str] = Field(default=None, description="Optional directory path (e.g. Downloads, Desktop, D:\\projects, or active workspace) to search inside.")


class WsSearchContentsArgs(_CopilotArgModel):
    query: str = Field(min_length=1, description="Text or pattern to search inside workspace files.")


class WsGetFileMetadataArgs(_CopilotArgModel):
    path: str = Field(min_length=1, description="Relative or absolute file path within authorized scope.")


class WsInspectProjectArgs(_CopilotArgModel):
    path: Optional[str] = Field(default=None, description="Optional workspace subfolder path.")


class WsTraceCodeArgs(_CopilotArgModel):
    target_symbol: str = Field(min_length=1, description="Function, class, or symbol name to trace.")
    target_file: Optional[str] = Field(default=None, description="Optional file hint.")


class WsGetDiffArgs(_CopilotArgModel):
    path: str = Field(description="Target workspace file path.")
    new_content: str = Field(description="Proposed full file content to diff against existing file.")


class WsCreateFileArgs(_CopilotArgModel):
    path: str = Field(description="Relative file path within authorized workspace.")
    content: str = Field(description="Full text contents for the new file.")
    overwrite: bool = Field(default=False, description="Overwrite if the file already exists.")


class WsApplyPatchArgs(_CopilotArgModel):
    path: str = Field(description="Existing relative file path within authorized workspace.")
    new_content: str = Field(description="Updated complete file content.")
    expected_hash: Optional[str] = Field(default=None, description="Optional expected SHA-256 hex digest.")


class WsEditFileArgs(_CopilotArgModel):
    path: str = Field(description="Existing relative or workspace file path within authorized workspace.")
    target: str = Field(min_length=1, description="Exact existing text block to replace (must match uniquely once).")
    replacement: str = Field(description="Exact replacement text block.")


class WsExecuteCommandArgs(_CopilotArgModel):
    command: str = Field(min_length=1, description="Command or binary + args string to run inside workspace.")
    cwd: Optional[str] = Field(default=None, description="Optional working directory inside workspace.")
    allow_reduced_isolation: bool = Field(
        default=False,
        description=(
            "Explicitly approve running with normal Windows-user filesystem/network permissions "
            "when AppContainer isolation is unavailable."
        ),
    )


class WsDeleteFileArgs(_CopilotArgModel):
    path: str = Field(min_length=1, description="Relative or absolute file/directory path to permanently delete.")


class WsMoveFileArgs(_CopilotArgModel):
    source_path: str = Field(min_length=1, description="Existing source file/directory path to move or rename.")
    target_path: str = Field(min_length=1, description="Destination file/directory path.")
    overwrite: bool = Field(default=False, description="Replace the destination if it already exists.")


class WsCreateDirectoryArgs(_CopilotArgModel):
    path: str = Field(min_length=1, description="Relative or absolute directory path to create.")


class ReadDocumentArgs(_CopilotArgModel):
    path: str = Field(min_length=1, description="Path to a .pdf, .xlsx, .xls, .parquet, or text document inside authorized scope.")
    sheet_name: Optional[str] = Field(default=None, description="Optional Excel sheet name when reading .xlsx/.xls.")
    max_pages: int = Field(default=8, ge=1, le=50, description="Maximum PDF pages to extract.")
    max_rows: int = Field(default=25, ge=1, le=100, description="Maximum preview rows for spreadsheet/Parquet files.")


class RunPythonArgs(_CopilotArgModel):
    code: str = Field(min_length=1, description="Pure Python calculation, math, finance, date, string, or read-only pandas/numpy/scipy script. Active dataset (if loaded) is available as 'df'.")
    description: str = Field(default="", description="Brief label of what is being calculated.")
    timeout_seconds: int = Field(default=15, ge=1, le=30, description="Execution timeout in seconds (1-30).")

    @model_validator(mode="before")
    @classmethod
    def _normalize_python_args(cls, data: Any) -> Any:
        if isinstance(data, dict):
            work = dict(data)
            for alias in ("script", "python", "expression", "command"):
                if alias in work and "code" not in work:
                    work["code"] = work.pop(alias)
            return work
        return data


class GetSystemInfoArgs(_CopilotArgModel):
    include_folders: bool = Field(default=True, description="Include Desktop, Documents, Downloads, and Home folder paths and item counts.")


class RestartBackendArgs(_CopilotArgModel):
    reason: str = Field(default="", description="Why the backend restart is required (logged in the tool result).")


class StepItemArgs(_CopilotArgModel):
    title: str = Field(min_length=1, description="Concise step/stage title.")
    status: Literal["pending", "in_progress", "done", "skipped", "failed"] = Field(
        default="pending",
        description="Current step execution status.",
    )

    @field_validator("title", mode="before")
    @classmethod
    def _strip_title(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Step title must be a non-empty string.")
        return value.strip()


class ManageStepsArgs(_CopilotArgModel):
    steps: List[StepItemArgs] = Field(
        min_length=1,
        description="Ordered list of 1..N dynamic workflow stages/steps with title and status.",
    )


class DiscoverToolsArgs(_CopilotArgModel):
    capability_query: str = Field(
        min_length=1,
        description="Natural-language capability or keyword query to search available catalog and MCP tools.",
    )

    @field_validator("capability_query", mode="before")
    @classmethod
    def _strip_query(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("capability_query must be a non-empty string.")
        return value.strip()


class AskUserClarificationArgs(_CopilotArgModel):
    question: str = Field(min_length=1, description="Focused clarification question for the user.")
    options: Optional[List[str]] = Field(
        default=None,
        description="Optional candidate options or column names for the user to choose from.",
    )
    slot_name: Optional[str] = Field(
        default=None,
        description="Optional parameter or slot identifier being clarified.",
    )

    @field_validator("question", mode="before")
    @classmethod
    def _strip_question(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("question must be a non-empty string.")
        return value.strip()


class ListSkillsArgs(_CopilotArgModel):
    pass


class LoadSkillArgs(_CopilotArgModel):
    name: str = Field(min_length=1, description="Exact skill name to load instructions for.")

    @field_validator("name", mode="before")
    @classmethod
    def _strip_name(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Skill name must be a non-empty string.")
        return value.strip()


class SubagentTaskInputArgs(_CopilotArgModel):
    worker_id: Optional[str] = Field(default=None, description="Optional unique worker identifier.")
    role: str = Field(default="analyst", min_length=1, description="Worker role (e.g., sql_analyst, code_reviewer).")
    objective: str = Field(min_length=1, description="Focused task objective for this isolated worker.")
    allow_mutations: bool = Field(default=False, description="Allow this worker to perform mutations if parent is in ACT mode.")
    workspace_path: Optional[str] = Field(default=None, description="Optional scoped workspace directory.")
    scoped_paths: Optional[List[str]] = Field(default=None, description="Optional non-overlapping target file/folder paths.")
    dataset_id: Optional[str] = Field(default=None, description="Optional target dataset_id.")
    task_scope: Optional[str] = Field(default=None, description="Optional distinct logical scope tag for parallel mutations.")
    max_turns: Optional[int] = Field(default=None, ge=1, le=32, description="Optional per-worker turn limit.")


class InvokeSubagentArgs(_CopilotArgModel):
    tasks: Optional[List[SubagentTaskInputArgs]] = Field(
        default=None,
        description="List of 1..4 isolated parallel subagent tasks.",
    )
    role: Optional[str] = Field(default=None, description="Single-worker shorthand role when 'tasks' is omitted.")
    objective: Optional[str] = Field(default=None, description="Single-worker shorthand objective when 'tasks' is omitted.")
    allow_mutations: bool = Field(
        default=False,
        description="Allow mutations in single-worker shorthand or subagent batch.",
    )


class ManageSubagentsArgs(_CopilotArgModel):
    action: Literal["list", "status", "cancel", "send_message"] = Field(
        description="Subagent registry operation: list active/recent runs, inspect status, cancel a running batch, or send a message to a run.",
    )
    run_id: Optional[str] = Field(
        default=None,
        description="Subagent run ID (required for action='status', action='cancel', or action='send_message').",
    )
    message: Optional[str] = Field(
        default=None,
        description="Message text to deliver to a subagent run when action='send_message'.",
    )
    include_completed: bool = Field(
        default=True,
        description="Include completed/cancelled runs when action='list'.",
    )


class ManageBackgroundTaskArgs(_CopilotArgModel):
    action: Literal["start", "status", "send_input", "stop", "list"] = Field(
        description="Background task action: start, status, send_input, stop, or list.",
    )
    command: Optional[str] = Field(default=None, description="Command string to launch when action='start'.")
    label: Optional[str] = Field(default=None, description="Optional descriptive label when action='start'.")
    task_id: Optional[str] = Field(default=None, description="Background task ID for status, send_input, or stop.")
    data: Optional[str] = Field(default=None, description="Text to write to stdin when action='send_input'.")
    tail_lines: int = Field(default=40, ge=0, le=400, description="Number of output tail lines for action='status'.")


class McpToolArgs(_CopilotArgModel):
    action: Literal["list_servers", "list_tools", "call_tool", "list_resources", "read_resource"] = Field(
        description="MCP bridge operation: list_servers, list_tools, call_tool, list_resources, or read_resource.",
    )
    server_name: Optional[str] = Field(default=None, description="Configured MCP server name.")
    tool_name: Optional[str] = Field(default=None, description="MCP tool name for action='call_tool'.")
    arguments: Optional[Dict[str, Any]] = Field(default=None, description="JSON arguments object for action='call_tool'.")
    uri: Optional[str] = Field(default=None, description="Resource URI for action='read_resource'.")
    timeout: float = Field(default=30.0, gt=0.0, le=120.0, description="Timeout in seconds for MCP RPC calls.")


class WebSearchArgs(_CopilotArgModel):
    query: str = Field(min_length=1, description="Web search query (PII and secrets are redacted before sending).")
    max_results: int = Field(default=5, ge=1, le=10, description="Maximum number of search results to return (1..10).")

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("query must be a non-empty string.")
        return value.strip()


class FetchWebPageArgs(_CopilotArgModel):
    url: str = Field(min_length=1, description="Public HTTPS URL of the web page to fetch.")
    max_chars: int = Field(default=4000, ge=200, le=12000, description="Maximum characters of extracted plain text to return.")

    @field_validator("url", mode="before")
    @classmethod
    def _strip_url(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("url must be a non-empty string.")
        return value.strip()


class ListDesktopWindowsArgs(_CopilotArgModel):
    pass


class InspectDesktopWindowArgs(_CopilotArgModel):
    target: Dict[str, Any] = Field(description="Exact DesktopWindowRef returned by list_desktop_windows.")


class CaptureDesktopWindowArgs(_CopilotArgModel):
    observation: Dict[str, Any] = Field(description="Exact observation returned by inspect_desktop_window.")


class InteractDesktopElementArgs(_CopilotArgModel):
    action: Dict[str, Any] = Field(description="Target-bound DesktopAction with selector, effect class, and postcondition.")


class InteractDesktopPointerArgs(_CopilotArgModel):
    action: Dict[str, Any] = Field(description="Target-bound pointer DesktopAction using physical target-relative pixels.")


class WaitForDesktopStateArgs(_CopilotArgModel):
    target: Dict[str, Any]
    tree_hash: Optional[str] = None
    timeout_seconds: float = Field(default=1.0, ge=0.05, le=10.0)


@dataclass
class CopilotToolContext:
    mode: str = "act"  # "plan" or "act"
    dataset_id: Optional[str] = None
    df: Optional[pd.DataFrame] = None
    dataset_name: Optional[str] = None
    workspace_root: Optional[str] = None
    source_authorization: Optional[str] = None
    session_id: Optional[str] = None
    task_id: Optional[str] = None
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    mutated_dataset_id: Optional[str] = None
    context_references: List[Dict[str, Any]] = field(default_factory=list)
    screen_capture_path: Optional[str] = None
    dataset_storage_mode: Optional[str] = None


@dataclass
class CopilotToolSpec:
    name: str
    description: str
    args_model: Type[BaseModel]
    side_effect_level: Literal["read_only", "mutating"]
    category: str
    handler: Callable[[Dict[str, Any], Dict[str, Any]], Tuple[Dict[str, Any], Dict[str, Any]]]
    requires_dataset: bool = False
    requires_workspace: bool = False
    is_core: bool = False
    is_destructive: bool = False


# ---------------------------------------------------------------------------
# Helpers: PII Redaction & Compact LLM Observation Formatting
# ---------------------------------------------------------------------------

def _redact_text(text: str) -> str:
    if not text:
        return ""
    try:
        from backend.governance.pii_sanitizer import pii_vault
        sanitized, _ = pii_vault.tokenize_text(text, field="copilot_observation")
        return sanitized
    except Exception:
        return text


def _redact_value(val: Any) -> Any:
    if isinstance(val, str):
        return _redact_text(val)
    if isinstance(val, list):
        return [_redact_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _redact_value(v) for k, v in val.items()}
    if not isinstance(val, (list, dict)) and pd.isna(val):
        return None
    if hasattr(val, "item"):
        try:
            return val.item()
        except Exception:
            return str(val)
    return val


def _df_to_table_artifact(df: Optional[pd.DataFrame], max_ui_rows: int = 200) -> Optional[Dict[str, Any]]:
    if df is None or not isinstance(df, pd.DataFrame):
        return None
    slice_df = df.head(max_ui_rows).copy()
    records = json.loads(slice_df.to_json(orient="records", date_format="iso", default_handler=str))
    return {
        "columns": [str(c) for c in df.columns],
        "rows": records,
        "row_count": int(len(df)),
        "truncated": bool(len(df) > max_ui_rows),
    }


def _compact_records_for_llm(df: Optional[pd.DataFrame], max_rows: int = MAX_SAMPLE_ROWS) -> List[Dict[str, Any]]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    head_df = df.head(max_rows)
    raw = json.loads(head_df.to_json(orient="records", date_format="iso", default_handler=str))
    return [_redact_value(row) for row in raw]


def compact_observation_json(obs: Dict[str, Any], limit: int = MAX_OBSERVATION_CHARS) -> str:
    """Serialize observation dict with PII redaction and strict character budget."""
    redacted = _redact_value(obs)
    encoded = json.dumps(redacted, ensure_ascii=False, default=str)
    if len(encoded) <= limit:
        return encoded
    trimmed = dict(redacted)
    # Directory entries contain repeated absolute paths and mtimes.  Keep the
    # facts the model needs (all visible names/types/sizes) instead of dropping
    # the entire output when the full observation exceeds the context budget.
    if trimmed.get("tool") == "list_directory" and isinstance(trimmed.get("output"), list):
        entries = []
        for item in trimmed["output"]:
            if isinstance(item, dict):
                entries.append({
                    key: item.get(key)
                    for key in ("name", "is_dir", "size", "depth")
                    if item.get(key) is not None
                })
        trimmed["output"] = entries
        trimmed["output_compacted_for_context"] = True
        encoded = json.dumps(trimmed, ensure_ascii=False, default=str)
        if len(encoded) <= limit:
            return encoded
        # Second-stage compaction: preserve compact entry names (e.g. `folder/`, `file.pdf`)
        # instead of dropping the entire directory listing to summary_only.
        compact_names = [
            f"{item['name']}/" if item.get("is_dir") else str(item["name"])
            for item in entries
            if item.get("name")
        ]
        trimmed["output"] = compact_names
        trimmed.pop("metadata", None)
        encoded = json.dumps(trimmed, ensure_ascii=False, default=str)
        if len(encoded) <= limit:
            return encoded
        kept = list(compact_names)
        while kept and len(json.dumps({**trimmed, "output": kept, "output_truncated_for_context": True}, ensure_ascii=False, default=str)) > limit:
            kept = kept[: max(1, len(kept) // 2)] if len(kept) > 1 else []
        trimmed["output"] = kept
        trimmed["output_truncated_for_context"] = True
        encoded = json.dumps(trimmed, ensure_ascii=False, default=str)
        if len(encoded) <= limit:
            return encoded
    if isinstance(trimmed.get("sample_rows"), list):
        rows = list(trimmed["sample_rows"])
        while rows and len(json.dumps({**trimmed, "sample_rows": rows}, ensure_ascii=False, default=str)) > limit:
            rows = rows[: max(1, len(rows) // 2)] if len(rows) > 1 else []
        trimmed["sample_rows"] = rows
        trimmed["rows_truncated_for_context"] = True
    encoded = json.dumps(trimmed, ensure_ascii=False, default=str)
    if len(encoded) <= limit:
        return encoded
    summary_only = {
        "ok": trimmed.get("ok"),
        "tool": trimmed.get("tool"),
        "path": trimmed.get("path"),
        "error_code": trimmed.get("error_code"),
        "error": trimmed.get("error"),
        "summary": str(trimmed.get("summary", ""))[: max(200, limit - 400)] if trimmed.get("summary") is not None else None,
        "line_start": trimmed.get("line_start"),
        "line_end": trimmed.get("line_end"),
        "total_lines": trimmed.get("total_lines"),
        "total_count": trimmed.get("total_count"),
        "dir_count": trimmed.get("dir_count"),
        "file_count": trimmed.get("file_count"),
        "authorized_roots": trimmed.get("authorized_roots"),
        "suggested_paths": trimmed.get("suggested_paths"),
        "available_columns": (
            trimmed["available_columns"][:40]
            if isinstance(trimmed.get("available_columns"), list)
            else trimmed.get("available_columns")
        ),
        "similar_columns": trimmed.get("similar_columns"),
        "hint": trimmed.get("hint"),
        "columns": trimmed.get("columns"),
        "row_count": trimmed.get("row_count"),
        "metrics": trimmed.get("metrics"),
        "truncated": True,
    }
    text_budget = max(200, limit - 450)
    if isinstance(trimmed.get("content"), str):
        summary_only["content"] = trimmed["content"][:text_budget]
    if isinstance(trimmed.get("diff"), str):
        summary_only["diff"] = trimmed["diff"][:text_budget]
    res = json.dumps({k: v for k, v in summary_only.items() if v is not None}, ensure_ascii=False, default=str)
    return res[:limit]


def _get_active_context_df(context: Dict[str, Any], dataset_id: Optional[str] = None) -> Tuple[Optional[str], Optional[pd.DataFrame], str]:
    from backend.core.dataset_registry import dataset_registry
    df = context.get("df")
    ds_id = dataset_id or context.get("dataset_id")
    ds_name = context.get("dataset_name") or "active_dataset"

    if dataset_id and dataset_id != context.get("dataset_id"):
        entry = dataset_registry.get(dataset_id)
        if entry and dataset_registry.get_handle(dataset_id) is not None:
            return entry.dataset_id, None, entry.name
        loaded_df = dataset_registry.get_dataframe(dataset_id)
        if entry and loaded_df is not None:
            return entry.dataset_id, loaded_df, entry.name
        return dataset_id, None, dataset_id

    if isinstance(df, pd.DataFrame):
        if ds_id:
            entry = dataset_registry.get(ds_id)
            if entry:
                ds_name = entry.name
        return ds_id, df, ds_name

    if ds_id:
        entry = dataset_registry.get(ds_id)
        if entry and dataset_registry.get_handle(ds_id) is not None:
            return entry.dataset_id, None, entry.name
        loaded_df = dataset_registry.get_dataframe(ds_id)
        if entry and loaded_df is not None:
            return entry.dataset_id, loaded_df, entry.name

    active = dataset_registry.get_active()
    if active:
        if dataset_registry.get_handle(active.dataset_id) is not None:
            return active.dataset_id, None, active.name
        loaded_df = dataset_registry.get_dataframe(active.dataset_id)
        if loaded_df is not None:
            return active.dataset_id, loaded_df, active.name

    return None, None, ds_name


def _canon_col_key(name: str) -> str:
    return re.sub(r"[\W_]+", "", str(name).lower())


def _resolve_column_name(df: pd.DataFrame, raw_col: Optional[str]) -> Optional[str]:
    """
    Resolve a caller-supplied column name against df.columns:
    1) Exact match in df.columns -> return exact column string.
    2) Case-insensitive unique match -> return canonical column string.
    3) Canonical key (_canon_col_key) unique match -> return canonical column string.
    4) Otherwise (0 matches or >1 ambiguous matches) -> return None.
    """
    if raw_col is None or df is None:
        return None
    col_str = str(raw_col)
    if not col_str.strip():
        return None

    cols = [str(c) for c in df.columns]
    if raw_col in df.columns:
        return str(raw_col)
    if col_str in cols:
        return col_str

    stripped = col_str.strip()
    if stripped in cols:
        return stripped

    # Step 2: Case-insensitive unique match
    lowered = stripped.lower()
    case_matches = [c for c in cols if c.lower() == lowered or c.strip().lower() == lowered]
    if len(case_matches) == 1:
        return case_matches[0]
    if len(case_matches) > 1:
        return None

    # Step 3: Canonical key unique match
    ckey = _canon_col_key(stripped)
    if ckey:
        canon_matches = [c for c in cols if _canon_col_key(c) == ckey]
        if len(canon_matches) == 1:
            return canon_matches[0]

    return None


def _resolve_columns_exist(df: pd.DataFrame, cols: List[Optional[str]]) -> Tuple[Dict[str, str], Optional[str]]:
    """
    Resolve a list of optional/required column references against df.columns.
    Returns (resolved_map, error_message_or_none).
    Fails closed when any non-None reference has 0 matches or >1 ambiguous matches.
    """
    resolved_map: Dict[str, str] = {}
    unresolved: List[str] = []
    for raw_col in cols:
        if raw_col is None:
            continue
        resolved = _resolve_column_name(df, raw_col)
        if resolved is None:
            unresolved.append(str(raw_col))
        else:
            resolved_map[str(raw_col)] = resolved
    if unresolved:
        return {}, (
            f"Column(s) not found or ambiguous in active dataset: {unresolved}. "
            f"Available columns: {list(df.columns)}"
        )
    return resolved_map, None


def _validate_columns_exist(df: pd.DataFrame, cols: List[Optional[str]]) -> Optional[str]:
    _, err = _resolve_columns_exist(df, cols)
    return err


def _infer_unambiguous_datetime_format(series: pd.Series) -> Optional[str]:
    """
    Deterministically detect an unambiguous strptime format (e.g. %d/%m/%Y when day > 12)
    without guessing on ambiguous dates.
    """
    if series is None or pd.api.types.is_datetime64_any_dtype(series):
        return None
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    sample = [str(v).strip() for v in series.dropna().head(200) if str(v).strip()]
    if not sample:
        return None

    def _split_date_time(vals: List[str]) -> Optional[Tuple[List[str], str]]:
        dates: List[str] = []
        time_fmt = ""
        for val in vals:
            if " " in val:
                d_part, t_part = val.split(" ", 1)
                if re.fullmatch(r"\d{2}:\d{2}:\d{2}", t_part):
                    cur_tfmt = " %H:%M:%S"
                elif re.fullmatch(r"\d{2}:\d{2}", t_part):
                    cur_tfmt = " %H:%M"
                else:
                    return None
                if time_fmt and time_fmt != cur_tfmt:
                    return None
                time_fmt = cur_tfmt
                dates.append(d_part)
            else:
                if time_fmt:
                    return None
                dates.append(val)
        return dates, time_fmt

    split_res = _split_date_time(sample)
    if split_res is None:
        return None
    date_parts, time_fmt = split_res

    for sep in ("/", "-"):
        pat = re.compile(rf"^(\d{{1,2}}){re.escape(sep)}(\d{{1,2}}){re.escape(sep)}(\d{{4}})$")
        parsed = [pat.match(d) for d in date_parts]
        if all(m is not None for m in parsed):
            firsts = [int(m.group(1)) for m in parsed if m is not None]
            seconds = [int(m.group(2)) for m in parsed if m is not None]
            has_first_gt12 = any(x > 12 for x in firsts)
            has_second_gt12 = any(x > 12 for x in seconds)
            if has_first_gt12 and not has_second_gt12 and all(1 <= x <= 31 for x in firsts) and all(1 <= x <= 12 for x in seconds):
                return f"%d{sep}%m{sep}%Y{time_fmt}"
            if has_second_gt12 and not has_first_gt12 and all(1 <= x <= 12 for x in firsts) and all(1 <= x <= 31 for x in seconds):
                return f"%m{sep}%d{sep}%Y{time_fmt}"
            return None

    for sep in ("-", "/"):
        pat_iso = re.compile(rf"^(\d{{4}}){re.escape(sep)}(\d{{1,2}}){re.escape(sep)}(\d{{1,2}})$")
        if all(pat_iso.match(d) for d in date_parts):
            return f"%Y{sep}%m{sep}%d{time_fmt}"

    return None


def _record_mutation_provenance(
    *,
    dataset_id: str,
    dataset_name: str,
    operation: str,
    capability: str,
    columns: List[str],
    parameters: Dict[str, Any],
    df_before: Optional[pd.DataFrame],
    df_after: Optional[pd.DataFrame],
    finding: str = "",
    code: str = "",
) -> Optional[str]:
    try:
        from backend.persistence.provenance_store import provenance_store
        provenance_store.record_event(
            dataset_id=dataset_id or "active_dataset",
            dataset_name=dataset_name or "active_dataset",
            operation=operation,
            capability=capability,
            affected_columns=columns,
            parameters=parameters,
            df_before=df_before,
            df_after=df_after,
            status="SUCCESS",
            source={"type": "COPILOT_AGENT"},
            finding=finding,
            code=code,
        )
    except Exception as exc:
        logger.warning("Failed recording provenance event for %s: %s", operation, exc)

    try:
        from backend.ds_engine.execution_receipt import emit_studio_receipt
        receipt = emit_studio_receipt(
            task_name=operation.upper(),
            capability=capability.upper(),
            dataset_id=dataset_id or "active_dataset",
            dataset_name=dataset_name or "active_dataset",
            df_before=df_before,
            df_after=df_after,
            code=code,
            parameters=parameters,
            status="SUCCESS",
        )
        return receipt.receipt_id
    except Exception as exc:
        logger.warning("Failed emitting receipt for %s: %s", operation, exc)
        return None


# ---------------------------------------------------------------------------
# Tool Handlers
# ---------------------------------------------------------------------------

def _handle_list_datasets(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.core.dataset_registry import dataset_registry
    active = dataset_registry.get_active()
    active_id = context.get("dataset_id") or (active.dataset_id if active else None)
    entries = dataset_registry.list_all()
    items = []
    for entry in entries:
        item = {
            "dataset_id": entry.dataset_id,
            "name": entry.name,
            "format": entry.format,
            "row_count": entry.row_count,
            "column_count": entry.column_count,
            "is_active": entry.dataset_id == active_id,
            "safe_display_path": entry.get_safe_path(),
        }
        if args.get("include_profiles") and isinstance(entry.knowledge_model, dict):
            cols = entry.knowledge_model.get("columns")
            if isinstance(cols, dict):
                item["columns"] = list(cols.keys())[:40]
            elif isinstance(cols, list):
                item["columns"] = [str(c.get("name", c) if isinstance(c, dict) else c) for c in cols[:40]]
        items.append(item)
    return {
        "ok": True,
        "active_dataset_id": active_id,
        "count": len(items),
        "datasets": items,
    }, {"datasets": items}


def _handle_switch_dataset(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.core.dataset_registry import dataset_registry
    target_id = args["dataset_id"]
    if not dataset_registry.set_active(target_id):
        avail = [d.dataset_id for d in dataset_registry.list_all()]
        return {
            "ok": False,
            "error_code": "DATASET_NOT_FOUND",
            "error": f"Dataset '{target_id}' is not connected. Available datasets: {avail}",
        }, {}
    entry = dataset_registry.get(target_id)
    new_df = dataset_registry.get_dataframe(target_id)
    context["dataset_id"] = target_id
    if entry:
        context["dataset_name"] = entry.name
    if new_df is not None:
        context["df"] = new_df
    return {
        "ok": True,
        "dataset_id": target_id,
        "dataset_name": entry.name if entry else target_id,
        "row_count": int(len(new_df)) if new_df is not None else 0,
        "columns": list(new_df.columns) if new_df is not None else [],
    }, {
        "dataset_updated": True,
        "dataset_id": target_id,
        "dataset_name": entry.name if entry else target_id,
        "updated_df": new_df,
    }


_SENSITIVE_RAW_PATH_FRAGMENTS = (
    "etc/passwd", "etc/shadow", "system32", "sysnative", "drivers/etc",
    "windows/win.ini", "windows/system.ini", ".ssh", ".aws",
)
_DATA_FILE_EXTS = {
    ".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".pq",
    ".json", ".sqlite", ".db", ".feather", ".arrow",
}
_SQL_EXPR_FROM_FUNCS = frozenset({"EXTRACT", "SUBSTRING", "TRIM", "OVERLAY", "POSITION", "DATE_PART"})
_SQL_FROM_TERMINATORS = frozenset({
    "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "OFFSET",
    "UNION", "INTERSECT", "EXCEPT", "QUALIFY", "WINDOW",
    "ON", "USING", "SET", "VALUES", "INTO", "FOR", "FETCH",
})
_SQL_KEYWORDS = frozenset({
    "SELECT", "DISTINCT", "ALL", "FROM", "WHERE", "GROUP", "BY", "HAVING", "ORDER",
    "ASC", "DESC", "NULLS", "FIRST", "LAST", "LIMIT", "OFFSET", "FETCH", "NEXT",
    "ONLY", "WITH", "RECURSIVE", "MATERIALIZED", "AS", "JOIN", "INNER", "LEFT",
    "RIGHT", "FULL", "OUTER", "CROSS", "NATURAL", "SEMI", "ANTI", "POSITIONAL",
    "ON", "USING", "UNION", "INTERSECT", "EXCEPT", "QUALIFY", "WINDOW", "OVER",
    "PARTITION", "ROWS", "RANGE", "GROUPS", "UNBOUNDED", "PRECEDING", "FOLLOWING",
    "CURRENT", "ROW", "EXCLUDE", "TIES", "NO", "OTHERS", "FILTER", "WITHIN",
    "AND", "OR", "NOT", "IN", "IS", "NULL", "TRUE", "FALSE", "UNKNOWN",
    "CASE", "WHEN", "THEN", "ELSE", "END", "BETWEEN", "LIKE", "ILIKE", "SIMILAR",
    "TO", "ESCAPE", "GLOB", "REGEXP", "RLIKE", "EXISTS", "ANY", "SOME",
    "CAST", "TRY_CAST", "INTERVAL", "VALUES", "INTO", "SET", "FOR", "TOP",
    "SAMPLE", "TABLESAMPLE", "PIVOT", "UNPIVOT", "LATERAL", "ORDINALITY",
    "AT", "TIME", "ZONE", "COLLATE", "DEFAULT", "RETURNING",
    "DATE", "DATETIME", "TIMESTAMP", "TIMESTAMPTZ", "TIMETZ", "YEAR", "MONTH",
    "DAY", "HOUR", "MINUTE", "SECOND", "MILLISECOND", "MICROSECOND", "QUARTER",
    "WEEK", "EPOCH", "DOW", "DOY", "ISODOW", "ISOYEAR", "DECADE", "CENTURY",
    "MILLENNIUM", "INT", "INTEGER", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT",
    "UBIGINT", "UINTEGER", "USMALLINT", "UTINYINT", "FLOAT", "DOUBLE", "REAL",
    "DECIMAL", "NUMERIC", "BOOLEAN", "BOOL", "VARCHAR", "TEXT", "CHAR", "STRING",
    "BLOB", "BYTEA", "JSON", "UUID", "STRUCT", "LIST", "MAP", "ARRAY", "BIT",
    "CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP", "LOCALTIME",
    "LOCALTIMESTAMP", "CURRENT_USER", "SESSION_USER", "USER", "CURRENT_SCHEMA",
    "CURRENT_CATALOG", "ROWID",
})
_DATE_FORMAT_TOKEN_MAP = {
    "YYYY": "%Y",
    "YY": "%y",
    "MM": "%m",
    "DD": "%d",
    "HH24": "%H",
    "HH": "%H",
    "MI": "%M",
    "SS": "%S",
}
_DATE_FORMAT_TOKEN_RE = re.compile(r"YYYY|YY|MM|DD|HH24|HH|MI|SS", re.IGNORECASE)
_SQL_TOKEN_RE = re.compile(
    r"""
      --[^\n]*
    | /\*[\s\S]*?\*/
    | '(?:[^']|'')*'
    | "(?:[^"]|"")*"
    | `[^`]*`
    | [A-Za-z_][A-Za-z0-9_$]*
    | [0-9]+[A-Za-z_][A-Za-z0-9_$]*
    | [0-9]+(?:\.[0-9]+)?
    | \s+
    | .
    """,
    re.VERBOSE,
)


def _is_unsafe_raw_path(raw_path: str) -> bool:
    if "\x00" in raw_path:
        return True
    norm_lower = raw_path.strip().strip('"\'').lower().replace("\\", "/")
    if "%" in norm_lower:
        import urllib.parse
        unquoted = urllib.parse.unquote(norm_lower)
        if "\x00" in unquoted:
            return True
        norm_lower = unquoted
    return any(frag in norm_lower for frag in _SENSITIVE_RAW_PATH_FRAGMENTS)


def _find_loaded_dataset(raw_path: str) -> Tuple[Optional[Any], Optional[pd.DataFrame]]:
    from backend.core.dataset_registry import dataset_registry

    cleaned = str(raw_path or "").strip().strip('"\'').strip()
    if not cleaned or _is_unsafe_raw_path(cleaned):
        return None, None

    if "%" in cleaned:
        import urllib.parse
        cleaned = urllib.parse.unquote(cleaned)
    if cleaned.startswith("file:///"):
        cleaned = cleaned[8:]
    elif cleaned.startswith("file://"):
        cleaned = cleaned[7:]
    cleaned = cleaned.strip().strip('"\'').strip()
    if not cleaned or _is_unsafe_raw_path(cleaned):
        return None, None

    entries = dataset_registry.list_all()
    if not entries:
        return None, None

    norm_raw = cleaned.replace("\\", "/")
    raw_lower = cleaned.lower()
    raw_norm_lower = norm_raw.lower()
    raw_base = os.path.basename(norm_raw)
    raw_base_lower = raw_base.lower()
    raw_stem, raw_ext = os.path.splitext(raw_base)
    raw_stem_lower = raw_stem.lower()
    raw_ext_lower = raw_ext.lower()

    active = dataset_registry.get_active()
    active_id = active.dataset_id if active else None

    def _score_entry(entry: Any) -> int:
        eid = (getattr(entry, "dataset_id", "") or "").strip().lower()
        ename = (getattr(entry, "name", "") or "").strip()
        ename_norm = ename.replace("\\", "/")
        ename_lower = ename.lower()
        ename_base = os.path.basename(ename_norm)
        ename_base_lower = ename_base.lower()
        ename_stem, ename_ext = os.path.splitext(ename_base)
        ename_stem_lower = ename_stem.lower()
        ename_ext_lower = ename_ext.lower()

        efp = (getattr(entry, "file_path", "") or "").strip()
        efp_norm_lower = efp.replace("\\", "/").lower()
        efp_base = os.path.basename(efp.replace("\\", "/"))
        efp_base_lower = efp_base.lower()
        efp_stem, efp_ext = os.path.splitext(efp_base)
        efp_stem_lower = efp_stem.lower()
        efp_ext_lower = efp_ext.lower()

        if eid and raw_lower == eid:
            return 100
        if efp_norm_lower and raw_norm_lower == efp_norm_lower:
            return 95
        if ename_lower and (raw_lower == ename_lower or raw_base_lower == ename_base_lower):
            return 90
        if efp_base_lower and raw_base_lower == efp_base_lower:
            return 85
        if ename_stem_lower and raw_base_lower == ename_stem_lower:
            return 80
        if efp_stem_lower and raw_base_lower == efp_stem_lower:
            return 75
        if raw_stem_lower:
            if ename_lower and raw_stem_lower == ename_lower:
                return 70
            if ename_stem_lower and raw_stem_lower == ename_stem_lower:
                if not raw_ext_lower or not ename_ext_lower or raw_ext_lower == ename_ext_lower or raw_ext_lower not in _DATA_FILE_EXTS:
                    return 65
            if efp_stem_lower and raw_stem_lower == efp_stem_lower:
                if not raw_ext_lower or not efp_ext_lower or raw_ext_lower == efp_ext_lower or raw_ext_lower not in _DATA_FILE_EXTS:
                    return 60
        return 0

    best_match: Optional[Tuple[Any, pd.DataFrame]] = None
    best_score = -1
    for entry in entries:
        score = _score_entry(entry)
        if score <= 0:
            continue
        eff_score = score * 2 + (1 if entry.dataset_id == active_id else 0)
        if eff_score > best_score:
            df = dataset_registry.get_dataframe(entry.dataset_id)
            if isinstance(df, pd.DataFrame):
                best_score = eff_score
                best_match = (entry, df)

    return best_match if best_match is not None else (None, None)


def _handle_connect_dataset(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    raw_path = args["file_path"]
    matched_entry, matched_df = _find_loaded_dataset(raw_path)
    if matched_entry is not None and matched_df is not None:
        from backend.core.dataset_registry import dataset_registry
        if hasattr(dataset_registry, "set_active"):
            dataset_registry.set_active(matched_entry.dataset_id)
        context["dataset_id"] = matched_entry.dataset_id
        context["dataset_name"] = matched_entry.name
        context["df"] = matched_df
        return {
            "ok": True,
            "already_loaded": True,
            "dataset_id": matched_entry.dataset_id,
            "dataset_name": matched_entry.name,
            "row_count": int(len(matched_df)),
            "column_count": int(len(matched_df.columns)),
            "columns": list(matched_df.columns),
        }, {
            "dataset_updated": True,
            "dataset_id": matched_entry.dataset_id,
            "dataset_name": matched_entry.name,
            "updated_df": matched_df,
        }

    from fastapi import HTTPException
    from backend.api.datasets import (
        sanitize_dataset_path,
        issue_source_authorization,
        connect_local_dataset,
    )
    try:
        clean_path = sanitize_dataset_path(raw_path)
        auth = issue_source_authorization(clean_path)
        entry, df, payload = connect_local_dataset(
            auth["resolved_file_path"],
            sheet_name=args.get("sheet_name"),
            table_name=args.get("table_name"),
            source_authorization=auth["source_authorization"],
            require_authorization=True,
        )
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        err_msg = str(detail.get("message", str(exc.detail)))
        obs: Dict[str, Any] = {
            "ok": False,
            "error_code": detail.get("error_code", "CONNECT_DATASET_FAILED"),
            "error": err_msg,
        }
        if "UNSUPPORTED_FORMAT" in err_msg:
            if raw_path.lower().endswith(".pdf"):
                obs["next_step_hint"] = f"Call read_document(path='{raw_path}') to extract text from this PDF file."
            else:
                obs["next_step_hint"] = (
                    f"'{raw_path}' is not a standard tabular extension. "
                    f"Call read_file(path='{raw_path}') or read_document(path='{raw_path}') to inspect its contents."
                )
        return obs, {}
    except Exception as exc:
        return {"ok": False, "error_code": "CONNECT_DATASET_FAILED", "error": str(exc)}, {}

    context["dataset_id"] = entry.dataset_id
    context["dataset_name"] = entry.name
    context["df"] = df
    receipt_id = _record_mutation_provenance(
        dataset_id=entry.dataset_id,
        dataset_name=entry.name,
        operation="CONNECT_DATASET",
        capability="DATASET_CONNECTION",
        columns=list(df.columns),
        parameters={"safe_display_path": entry.get_safe_path(), "sheet_name": args.get("sheet_name")},
        df_before=None,
        df_after=df,
        finding=f"Connected local dataset '{entry.name}' ({len(df)} rows, {len(df.columns)} columns).",
    )
    return {
        "ok": True,
        "dataset_id": entry.dataset_id,
        "dataset_name": entry.name,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "sample_rows": _compact_records_for_llm(df, 5),
        "receipt_id": receipt_id,
    }, {
        "dataset_updated": True,
        "dataset_id": entry.dataset_id,
        "dataset_name": entry.name,
        "updated_df": df,
        "table": _df_to_table_artifact(df, 50),
        "receipt_id": receipt_id,
        "profile_summary": payload.get("profile_summary") if isinstance(payload, dict) else None,
    }


def _handle_profile_dataset(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context, args.get("dataset_id"))
    from backend.core.dataset_registry import dataset_registry
    source_handle = dataset_registry.get_handle(ds_id) if ds_id else None
    if source_handle is not None:
        from backend.ds_engine.streaming_engine import StreamingAggregator, StreamingEngine

        engine = StreamingEngine()
        try:
            streamed = StreamingAggregator(engine).compute_column_summary(source_handle.source_path)
            preview = engine.stream_projection(
                source_handle.source_path,
                columns=[name for name, _ in source_handle.schema],
                limit=5,
            )
            resource_telemetry = engine.resource_telemetry()
        except Exception as exc:
            return {
                "ok": False,
                "error_code": "SOURCE_NATIVE_PROFILE_FAILED",
                "error": str(exc),
            }, {}
        finally:
            engine.close()

        column_rows = [item.model_dump() for item in streamed.columns_summary]
        profile_table = pd.DataFrame(column_rows)
        return {
            "ok": True,
            "dataset_id": ds_id,
            "dataset_name": ds_name,
            "storage_mode": "source_backed",
            "row_count": streamed.row_count,
            "column_count": streamed.column_count,
            "total_missing": sum(item.null_count for item in streamed.columns_summary),
            "column_profiles": column_rows[:30],
            "sample_rows": _compact_records_for_llm(preview, 5),
        }, {
            "table": _df_to_table_artifact(profile_table, 200),
            "resource_telemetry": resource_telemetry,
        }
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    from backend.ds_engine.dataset_profiler import DatasetProfiler
    from backend.dataset_engine.eda_engine import EDAEngine

    profile = DatasetProfiler.profile(df, dataset_name=ds_name)
    miss = EDAEngine.compute_missingness(df)
    col_rows = []
    for col in df.columns:
        cp = profile.columns.get(str(col))
        s = df[col]
        row: Dict[str, Any] = {
            "column": str(col),
            "dtype": str(s.dtype),
            "semantic_type": cp.semantic_role if cp else str(s.dtype),
            "null_count": int(s.isna().sum()),
            "null_pct": round(float(s.isna().mean() * 100.0), 2) if len(df) else 0.0,
            "unique_count": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            valid = s.dropna()
            if not valid.empty:
                row["min"] = round(float(valid.min()), 4)
                row["max"] = round(float(valid.max()), 4)
                row["mean"] = round(float(valid.mean()), 4)
        else:
            top_vals = s.dropna().astype(str).value_counts().head(3)
            row["top_values"] = {k: int(v) for k, v in top_vals.items()}
        col_rows.append(row)

    prof_df = pd.DataFrame(col_rows)
    return {
        "ok": True,
        "dataset_id": ds_id,
        "dataset_name": ds_name,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "total_missing": miss.get("total_missing", int(df.isna().sum().sum())),
        "column_profiles": col_rows[:30],
        "sample_rows": _compact_records_for_llm(df, 5),
    }, {
        "table": _df_to_table_artifact(prof_df, 200),
        "summary": profile.to_compact_prompt_context() if hasattr(profile, "to_compact_prompt_context") else None,
    }


def _tokenize_sql(sql: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    for m in _SQL_TOKEN_RE.finditer(sql):
        tok = m.group(0)
        if tok.startswith("--") or tok.startswith("/*"):
            kind = "COMMENT"
        elif tok.startswith("'"):
            kind = "STR"
        elif tok.startswith('"'):
            kind = "DQUOTE"
        elif tok.startswith("`"):
            kind = "BQUOTE"
        elif tok.isspace():
            kind = "WS"
        elif tok[0].isalpha() or tok[0] == "_":
            kind = "WORD"
        elif tok[0].isdigit():
            kind = "WORD" if any(c.isalpha() or c == "_" for c in tok) else "NUM"
        else:
            kind = "PUNCT"
        tokens.append((kind, tok))
    return tokens


def _next_sig_token(tokens: List[Tuple[str, str]], idx: int) -> Optional[int]:
    n = len(tokens)
    while idx < n:
        if tokens[idx][0] not in ("WS", "COMMENT"):
            return idx
        idx += 1
    return None


def _unquote_sql_ident(kind: str, tok: str) -> str:
    if kind == "DQUOTE":
        return tok[1:-1].replace('""', '"')
    if kind == "BQUOTE":
        return tok[1:-1]
    return tok


def _extract_cte_names(tokens: List[Tuple[str, str]]) -> set[str]:
    ctes: set[str] = set()
    n = len(tokens)
    i = 0
    while i < n:
        kind, tok = tokens[i]
        if kind == "WORD" and tok.upper() == "WITH":
            j = _next_sig_token(tokens, i + 1)
            if j is not None and tokens[j][0] == "WORD" and tokens[j][1].upper() == "RECURSIVE":
                j = _next_sig_token(tokens, j + 1)
            while j is not None:
                if tokens[j][0] not in ("WORD", "DQUOTE", "BQUOTE"):
                    break
                cte_name = _unquote_sql_ident(tokens[j][0], tokens[j][1]).strip().lower()
                if cte_name:
                    ctes.add(cte_name)
                k = _next_sig_token(tokens, j + 1)
                while k is not None:
                    if tokens[k][0] == "WORD" and tokens[k][1].upper() == "AS":
                        break
                    if tokens[k] == ("PUNCT", "("):
                        depth = 1
                        k += 1
                        while k < n and depth > 0:
                            if tokens[k] == ("PUNCT", "("):
                                depth += 1
                            elif tokens[k] == ("PUNCT", ")"):
                                depth -= 1
                            k += 1
                        k = _next_sig_token(tokens, k)
                        continue
                    if tokens[k] == ("PUNCT", ";") or (tokens[k][0] == "WORD" and tokens[k][1].upper() == "SELECT"):
                        k = None
                        break
                    k = _next_sig_token(tokens, k + 1)
                if k is None:
                    break
                p = _next_sig_token(tokens, k + 1)
                while p is not None and tokens[p][0] == "WORD" and tokens[p][1].upper() in ("NOT", "MATERIALIZED"):
                    p = _next_sig_token(tokens, p + 1)
                if p is not None and tokens[p] == ("PUNCT", "("):
                    depth = 1
                    p += 1
                    while p < n and depth > 0:
                        if tokens[p] == ("PUNCT", "("):
                            depth += 1
                        elif tokens[p] == ("PUNCT", ")"):
                            depth -= 1
                        p += 1
                    nxt = _next_sig_token(tokens, p)
                    if nxt is not None and tokens[nxt] == ("PUNCT", ","):
                        j = _next_sig_token(tokens, nxt + 1)
                        continue
                break
        i += 1
    return ctes


def _active_dataset_sql_candidates(ds_id: Optional[str], ds_name: Optional[str]) -> set[str]:
    from backend.core.dataset_registry import dataset_registry
    from backend.sql_engine.relation_catalog import relation_catalog

    candidates: set[str] = set()

    def _add_name_variants(raw: Optional[str]) -> None:
        val = str(raw or "").strip()
        if not val:
            return
        norm_slash = val.replace("\\", "/")
        base = os.path.basename(norm_slash).strip()
        for item in (val, base):
            low = item.lower()
            if low:
                candidates.add(low)
        stem, _ = os.path.splitext(base)
        if stem.strip():
            candidates.add(stem.strip().lower())
            canon_stem = re.sub(r"[^a-zA-Z0-9_]", "_", stem.strip()).strip("_").lower()
            canon_stem = re.sub(r"_+", "_", canon_stem)
            if canon_stem:
                candidates.add(canon_stem)
        canon_full = re.sub(r"[^a-zA-Z0-9_]", "_", base).strip("_").lower()
        canon_full = re.sub(r"_+", "_", canon_full)
        if canon_full:
            candidates.add(canon_full)

    _add_name_variants(ds_name)
    if ds_id:
        candidates.add(str(ds_id).strip().lower())
        entry = dataset_registry.get(ds_id)
        if entry is not None:
            _add_name_variants(getattr(entry, "name", None))
            _add_name_variants(getattr(entry, "file_path", None))

    try:
        other_tables = {
            rel.table_name.lower()
            for rel in relation_catalog.list_relations()
            if rel.dataset_id != ds_id
        }
        candidates -= other_tables
    except Exception:
        pass

    candidates -= {"", "active_dataset", "dataset", "df"}
    return candidates


def _normalize_table_refs_tokens(
    tokens: List[Tuple[str, str]],
    candidates: set[str],
    cte_names: set[str],
) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    paren_stack: List[str] = []
    in_from_at_depth: Dict[int, bool] = {}
    expect_table = False
    last_sig_tok: Optional[Tuple[str, str]] = None

    i = 0
    n = len(tokens)
    while i < n:
        kind, tok = tokens[i]
        depth = len(paren_stack)

        if kind in ("WS", "COMMENT"):
            out.append((kind, tok))
            i += 1
            continue

        if expect_table:
            expect_table = False
            if kind in ("DQUOTE", "BQUOTE"):
                unquoted = _unquote_sql_ident(kind, tok).strip().lower()
                nxt = _next_sig_token(tokens, i + 1)
                if nxt is not None and tokens[nxt] == ("PUNCT", ".") and unquoted in ("main", "memory", "temp"):
                    nxt2 = _next_sig_token(tokens, nxt + 1)
                    if nxt2 is not None and tokens[nxt2][0] in ("WORD", "DQUOTE", "BQUOTE"):
                        t2 = _unquote_sql_ident(tokens[nxt2][0], tokens[nxt2][1]).strip().lower()
                        if t2 in candidates and t2 not in cte_names:
                            out.append(("WORD", "active_dataset"))
                            last_sig_tok = ("WORD", "active_dataset")
                            i = nxt2 + 1
                            continue
                elif (nxt is None or tokens[nxt] != ("PUNCT", ".")) and unquoted in candidates and unquoted not in cte_names:
                    out.append(("WORD", "active_dataset"))
                    last_sig_tok = ("WORD", "active_dataset")
                    i += 1
                    continue
            elif kind == "WORD":
                nxt = _next_sig_token(tokens, i + 1)
                if nxt is None or tokens[nxt] != ("PUNCT", "("):
                    joined = tok
                    k = i + 1
                    best_end: Optional[int] = None
                    if tok.lower() in candidates and tok.lower() not in cte_names:
                        if k >= n or tokens[k] != ("PUNCT", "."):
                            best_end = i
                    while k < n:
                        tk_kind, tk_val = tokens[k]
                        if tk_kind == "PUNCT" and tk_val in (".", "-"):
                            joined += tk_val
                            k += 1
                            continue
                        if tk_kind in ("WORD", "NUM") and tokens[k - 1][1] in (".", "-"):
                            joined += tk_val
                            j_low = joined.lower()
                            after = _next_sig_token(tokens, k + 1)
                            if after is None or tokens[after] != ("PUNCT", "("):
                                if j_low in candidates and j_low not in cte_names:
                                    best_end = k
                                elif "." in joined:
                                    parts = joined.split(".", 1)
                                    if (
                                        parts[0].lower() in ("main", "memory", "temp")
                                        and parts[1].lower() in candidates
                                        and parts[1].lower() not in cte_names
                                    ):
                                        best_end = k
                            k += 1
                            continue
                        break
                    if best_end is not None:
                        out.append(("WORD", "active_dataset"))
                        last_sig_tok = ("WORD", "active_dataset")
                        i = best_end + 1
                        continue

        if kind == "PUNCT":
            if tok == "(":
                prev_word = last_sig_tok[1].upper() if last_sig_tok and last_sig_tok[0] == "WORD" else ""
                paren_stack.append("EXPR_FROM_FUNC" if prev_word in _SQL_EXPR_FROM_FUNCS else "PARENS")
            elif tok == ")":
                in_from_at_depth.pop(depth, None)
                if paren_stack:
                    paren_stack.pop()
            elif tok == ";":
                in_from_at_depth.clear()
                expect_table = False
            elif tok == ",":
                if in_from_at_depth.get(depth, False):
                    expect_table = True
        elif kind == "WORD":
            up = tok.upper()
            if up == "FROM":
                if not paren_stack or paren_stack[-1] != "EXPR_FROM_FUNC":
                    in_from_at_depth[depth] = True
                    expect_table = True
            elif up == "JOIN":
                expect_table = True
            elif up in _SQL_FROM_TERMINATORS:
                in_from_at_depth[depth] = False
                expect_table = False

        out.append((kind, tok))
        last_sig_tok = (kind, tok)
        i += 1

    return out


def _strip_edge_ws_tokens(tokens: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    start = 0
    end = len(tokens)
    while start < end and tokens[start][0] in ("WS", "COMMENT"):
        start += 1
    while end > start and tokens[end - 1][0] in ("WS", "COMMENT"):
        end -= 1
    return tokens[start:end]


def _convert_date_format_literal(fmt_literal: str) -> str:
    inner = fmt_literal[1:-1]
    if "%" in inner:
        return fmt_literal
    converted = _DATE_FORMAT_TOKEN_RE.sub(
        lambda m: _DATE_FORMAT_TOKEN_MAP[m.group(0).upper()],
        inner,
    )
    return f"'{converted}'"


_SQL_BUILTIN_FUNCS = frozenset({
    "COUNT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "MODE", "STDDEV", "VAR",
    "COALESCE", "IFNULL", "NVL", "NULLIF", "STRFTIME", "STRPTIME", "TRY_STRPTIME",
    "DATE_FORMAT", "DATE_TRUNC", "DATE_PART", "EXTRACT", "SUBSTRING", "TRIM",
    "LOWER", "UPPER", "LENGTH", "ROUND", "ABS", "FLOOR", "CEIL", "CAST", "TRY_CAST",
    "ROW_NUMBER", "RANK", "DENSE_RANK", "NTILE", "LAG", "LEAD", "FIRST_VALUE", "LAST_VALUE",
})
_TIMESTAMP_SQL_FUNCS = frozenset({
    "STRPTIME", "TRY_STRPTIME", "DATE_TRUNC", "MAKE_TIMESTAMP", "MAKE_TIMESTAMPTZ",
    "MAKE_DATE", "TO_TIMESTAMP", "EPOCH_MS", "NOW", "TODAY",
})
_TIMESTAMP_SQL_TYPES = frozenset({"TIMESTAMP", "TIMESTAMPTZ", "DATETIME", "DATE"})


def _extract_func_args(
    tokens: List[Tuple[str, str]],
    open_paren_idx: int,
) -> Tuple[Optional[int], List[List[Tuple[str, str]]]]:
    depth = 1
    j = open_paren_idx + 1
    n = len(tokens)
    arg_groups: List[List[Tuple[str, str]]] = [[]]
    while j < n:
        tk_kind, tk_val = tokens[j]
        if tk_kind == "PUNCT":
            if tk_val == "(":
                depth += 1
            elif tk_val == ")":
                depth -= 1
                if depth == 0:
                    return j, arg_groups
            elif tk_val == "," and depth == 1:
                arg_groups.append([])
                j += 1
                continue
        arg_groups[-1].append((tk_kind, tk_val))
        j += 1
    return None, []


def _is_percent_format_literal(arg_tokens: List[Tuple[str, str]]) -> bool:
    sig = [t for t in arg_tokens if t[0] not in ("WS", "COMMENT")]
    if len(sig) != 1 or sig[0][0] != "STR":
        return False
    inner = sig[0][1][1:-1]
    return bool(re.search(r"%[A-Za-z%]", inner))


def _is_timestamp_expr_tokens(tokens: List[Tuple[str, str]]) -> bool:
    sig = [t for t in tokens if t[0] not in ("WS", "COMMENT")]
    while len(sig) >= 2 and sig[0] == ("PUNCT", "(") and sig[-1] == ("PUNCT", ")"):
        close_idx, _ = _extract_func_args(sig, 0)
        if close_idx == len(sig) - 1:
            sig = sig[1:-1]
        else:
            break
    if not sig:
        return False
    if len(sig) == 1 and sig[0][0] == "WORD":
        return sig[0][1].upper() in ("CURRENT_TIMESTAMP", "CURRENT_DATE", "LOCALTIMESTAMP")
    if len(sig) >= 2 and sig[0][0] == "WORD" and sig[1][0] == "STR":
        if sig[0][1].upper() in ("TIMESTAMP", "TIMESTAMPTZ", "DATE", "INTERVAL"):
            return True
    if len(sig) >= 4 and sig[-3] == ("PUNCT", ":") and sig[-2] == ("PUNCT", ":") and sig[-1][0] == "WORD":
        if sig[-1][1].upper() in _TIMESTAMP_SQL_TYPES:
            return True
    if len(sig) >= 3 and sig[0][0] == "WORD" and sig[1] == ("PUNCT", "("):
        close_idx, fn_args = _extract_func_args(sig, 1)
        if close_idx == len(sig) - 1:
            fn = sig[0][1].upper()
            if fn in _TIMESTAMP_SQL_FUNCS:
                return True
            if fn in ("CAST", "TRY_CAST") and fn_args:
                arg0 = fn_args[0]
                as_idx: Optional[int] = None
                depth = 0
                for idx, (tk_kind, tk_val) in enumerate(arg0):
                    if tk_kind == "PUNCT":
                        if tk_val == "(":
                            depth += 1
                        elif tk_val == ")":
                            depth -= 1
                    elif depth == 0 and tk_kind == "WORD" and tk_val.upper() == "AS":
                        as_idx = idx
                if as_idx is not None:
                    type_toks = [t for t in arg0[as_idx + 1:] if t[0] == "WORD"]
                    if type_toks and type_toks[0][1].upper() in _TIMESTAMP_SQL_TYPES:
                        return True
            if fn == "COALESCE" and fn_args:
                return any(_is_timestamp_expr_tokens(arg) for arg in fn_args)
    return False


def _wrap_timestamp_coercion_tokens(
    expr_tokens: List[Tuple[str, str]],
    fmt_tokens: Optional[List[Tuple[str, str]]] = None,
) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = [
        ("WORD", "COALESCE"), ("PUNCT", "("),
        ("WORD", "TRY_CAST"), ("PUNCT", "("),
    ]
    out.extend(expr_tokens)
    out.extend([
        ("WS", " "), ("WORD", "AS"), ("WS", " "), ("WORD", "TIMESTAMP"), ("PUNCT", ")"),
    ])

    def _append_try_strptime(fmt_toks: List[Tuple[str, str]]) -> None:
        out.extend([
            ("PUNCT", ","), ("WS", " "),
            ("WORD", "TRY_STRPTIME"), ("PUNCT", "("),
            ("WORD", "CAST"), ("PUNCT", "("),
        ])
        out.extend(expr_tokens)
        out.extend([
            ("WS", " "), ("WORD", "AS"), ("WS", " "), ("WORD", "VARCHAR"), ("PUNCT", ")"),
            ("PUNCT", ","), ("WS", " "),
        ])
        out.extend(fmt_toks)
        out.append(("PUNCT", ")"))

    if fmt_tokens is not None:
        _append_try_strptime(fmt_tokens)
        sig_fmt = [t for t in fmt_tokens if t[0] not in ("WS", "COMMENT")]
        if not (len(sig_fmt) == 1 and sig_fmt[0] == ("STR", "'%d/%m/%Y'")):
            _append_try_strptime([("STR", "'%d/%m/%Y'")])
    else:
        _append_try_strptime([("STR", "'%d/%m/%Y'")])
        _append_try_strptime([("STR", "'%Y-%m-%d'")])
    out.append(("PUNCT", ")"))
    return out


def _normalize_sql_dialect_tokens(tokens: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    last_sig_tok: Optional[Tuple[str, str]] = None
    i = 0
    n = len(tokens)

    while i < n:
        kind, tok = tokens[i]
        if kind in ("WS", "COMMENT"):
            out.append((kind, tok))
            i += 1
            continue

        if kind == "BQUOTE":
            ident = _unquote_sql_ident(kind, tok)
            dquoted = '"' + ident.replace('"', '""') + '"'
            out.append(("DQUOTE", dquoted))
            last_sig_tok = ("DQUOTE", dquoted)
            i += 1
            continue

        if kind == "WORD" and last_sig_tok != ("PUNCT", "."):
            up = tok.upper()
            nxt = _next_sig_token(tokens, i + 1)
            if nxt is not None and tokens[nxt] == ("PUNCT", "("):
                if up in ("IFNULL", "NVL"):
                    out.append(("WORD", "COALESCE"))
                    last_sig_tok = ("WORD", "COALESCE")
                    i += 1
                    continue

                if up in ("DATE_FORMAT", "STRFTIME", "STRPTIME", "TRY_STRPTIME", "DATE_TRUNC"):
                    close_idx, arg_groups = _extract_func_args(tokens, nxt)
                    if close_idx is not None and len(arg_groups) == 2:
                        arg0 = _strip_edge_ws_tokens(arg_groups[0])
                        arg1 = _strip_edge_ws_tokens(arg_groups[1])
                        if arg0 and arg1:
                            if up == "DATE_FORMAT":
                                norm_expr = _normalize_sql_dialect_tokens(arg0)
                                sig_fmt = [t for t in arg1 if t[0] not in ("WS", "COMMENT")]
                                if len(sig_fmt) == 1 and sig_fmt[0][0] == "STR":
                                    norm_fmt = [("STR", _convert_date_format_literal(sig_fmt[0][1]))]
                                else:
                                    norm_fmt = _normalize_sql_dialect_tokens(arg1)
                                coerced_expr = (
                                    norm_expr
                                    if _is_timestamp_expr_tokens(norm_expr)
                                    else _wrap_timestamp_coercion_tokens(norm_expr)
                                )
                                out.extend([("WORD", "STRFTIME"), ("PUNCT", "(")])
                                out.extend(coerced_expr)
                                out.extend([("PUNCT", ","), ("WS", " ")])
                                out.extend(norm_fmt)
                                out.append(("PUNCT", ")"))
                                last_sig_tok = ("PUNCT", ")")
                                i = close_idx + 1
                                continue

                            if up == "STRFTIME":
                                if _is_percent_format_literal(arg0) and not _is_percent_format_literal(arg1):
                                    expr_toks, fmt_toks = arg1, arg0
                                else:
                                    expr_toks, fmt_toks = arg0, arg1
                                norm_expr = _normalize_sql_dialect_tokens(expr_toks)
                                norm_fmt = _normalize_sql_dialect_tokens(fmt_toks)
                                coerced_expr = (
                                    norm_expr
                                    if _is_timestamp_expr_tokens(norm_expr)
                                    else _wrap_timestamp_coercion_tokens(norm_expr)
                                )
                                out.extend([("WORD", "STRFTIME"), ("PUNCT", "(")])
                                out.extend(coerced_expr)
                                out.extend([("PUNCT", ","), ("WS", " ")])
                                out.extend(norm_fmt)
                                out.append(("PUNCT", ")"))
                                last_sig_tok = ("PUNCT", ")")
                                i = close_idx + 1
                                continue

                            if up in ("STRPTIME", "TRY_STRPTIME"):
                                if _is_percent_format_literal(arg0) and not _is_percent_format_literal(arg1):
                                    expr_toks, fmt_toks = arg1, arg0
                                else:
                                    expr_toks, fmt_toks = arg0, arg1
                                norm_expr = _normalize_sql_dialect_tokens(expr_toks)
                                norm_fmt = _normalize_sql_dialect_tokens(fmt_toks)
                                out.extend([("WORD", up), ("PUNCT", "(")])
                                out.extend(norm_expr)
                                out.extend([("PUNCT", ","), ("WS", " ")])
                                out.extend(norm_fmt)
                                out.append(("PUNCT", ")"))
                                last_sig_tok = ("PUNCT", ")")
                                i = close_idx + 1
                                continue

                            if up == "DATE_TRUNC":
                                norm_unit = _normalize_sql_dialect_tokens(arg0)
                                sig_pos = [idx for idx, t in enumerate(arg1) if t[0] not in ("WS", "COMMENT")]
                                unwrapped_expr: Optional[List[Tuple[str, str]]] = None
                                if (
                                    len(sig_pos) >= 4
                                    and arg1[sig_pos[0]][0] == "WORD"
                                    and arg1[sig_pos[1]] == ("PUNCT", "(")
                                ):
                                    inner_fn = arg1[sig_pos[0]][1].upper()
                                    if inner_fn in ("STRFTIME", "DATE_FORMAT"):
                                        inner_close, inner_args = _extract_func_args(arg1, sig_pos[1])
                                        if inner_close == sig_pos[-1] and len(inner_args) == 2:
                                            ia = _strip_edge_ws_tokens(inner_args[0])
                                            ib = _strip_edge_ws_tokens(inner_args[1])
                                            if ia and ib:
                                                if inner_fn == "STRFTIME":
                                                    if _is_percent_format_literal(ia) and not _is_percent_format_literal(ib):
                                                        raw_in_expr, raw_in_fmt = ib, ia
                                                    else:
                                                        raw_in_expr, raw_in_fmt = ia, ib
                                                    norm_in_fmt = _normalize_sql_dialect_tokens(raw_in_fmt)
                                                else:
                                                    raw_in_expr = ia
                                                    sig_ib = [t for t in ib if t[0] not in ("WS", "COMMENT")]
                                                    if len(sig_ib) == 1 and sig_ib[0][0] == "STR":
                                                        norm_in_fmt = [("STR", _convert_date_format_literal(sig_ib[0][1]))]
                                                    else:
                                                        norm_in_fmt = _normalize_sql_dialect_tokens(ib)
                                                norm_in_expr = _normalize_sql_dialect_tokens(raw_in_expr)
                                                unwrapped_expr = _wrap_timestamp_coercion_tokens(norm_in_expr, fmt_tokens=norm_in_fmt)

                                if unwrapped_expr is None:
                                    norm_arg1 = _normalize_sql_dialect_tokens(arg1)
                                    unwrapped_expr = (
                                        norm_arg1
                                        if _is_timestamp_expr_tokens(norm_arg1)
                                        else _wrap_timestamp_coercion_tokens(norm_arg1)
                                    )

                                out.extend([("WORD", "DATE_TRUNC"), ("PUNCT", "(")])
                                out.extend(norm_unit)
                                out.extend([("PUNCT", ","), ("WS", " ")])
                                out.extend(unwrapped_expr)
                                out.append(("PUNCT", ")"))
                                last_sig_tok = ("PUNCT", ")")
                                i = close_idx + 1
                                continue

        out.append((kind, tok))
        last_sig_tok = (kind, tok)
        i += 1

    return out


def _collapse_col_tokens(tokens: List[Tuple[str, str]]) -> str:
    parts: List[str] = []
    for tk_kind, tk_val in tokens:
        if tk_kind == "WS":
            if parts and parts[-1] != " ":
                parts.append(" ")
        else:
            parts.append(tk_val)
    return "".join(parts).strip()


def _normalize_column_identifiers_tokens(
    tokens: List[Tuple[str, str]],
    df: pd.DataFrame,
    ds_id: Optional[str],
    cte_names: set[str],
) -> List[Tuple[str, str]]:
    if len(df.columns) == 0:
        return tokens

    direct_cols_lower = {str(col).lower() for col in df.columns}
    canon_matches: Dict[str, List[str]] = {}
    multi_exact_map: Dict[str, str] = {}
    multi_lower_matches: Dict[str, List[str]] = {}
    for col in df.columns:
        col_str = str(col)
        ckey = _canon_col_key(col_str)
        if ckey:
            canon_matches.setdefault(ckey, []).append(col_str)
        col_toks = _tokenize_sql(col_str)
        if len(col_toks) > 1:
            collapsed = _collapse_col_tokens(col_toks)
            if collapsed:
                multi_exact_map[collapsed] = col_str
                multi_lower_matches.setdefault(collapsed.lower(), []).append(col_str)

    unique_canon_map = {ckey: cols[0] for ckey, cols in canon_matches.items() if len(cols) == 1}
    multi_lower_unique = {k: v[0] for k, v in multi_lower_matches.items() if len(v) == 1}
    max_multi_len = max((len(k) for k in multi_lower_matches), default=0)

    if not unique_canon_map and not multi_lower_matches:
        return tokens

    other_tables: set[str] = set()
    try:
        from backend.sql_engine.relation_catalog import relation_catalog
        other_tables = {
            rel.table_name.lower()
            for rel in relation_catalog.list_relations()
            if rel.dataset_id != ds_id
        }
    except Exception:
        pass

    out: List[Tuple[str, str]] = []
    paren_stack: List[str] = []
    in_from_at_depth: Dict[int, bool] = {}
    expect_table = False
    last_sig_tok: Optional[Tuple[str, str]] = None
    prev_sig_tok: Optional[Tuple[str, str]] = None

    i = 0
    n = len(tokens)
    while i < n:
        kind, tok = tokens[i]
        depth = len(paren_stack)
        if kind in ("WS", "COMMENT"):
            out.append((kind, tok))
            i += 1
            continue

        is_table_pos = expect_table or in_from_at_depth.get(depth, False)
        if expect_table:
            expect_table = False

        if kind == "PUNCT":
            if tok == "(":
                prev_word = last_sig_tok[1].upper() if last_sig_tok and last_sig_tok[0] == "WORD" else ""
                paren_stack.append("EXPR_FROM_FUNC" if prev_word in _SQL_EXPR_FROM_FUNCS else "PARENS")
            elif tok == ")":
                in_from_at_depth.pop(depth, None)
                if paren_stack:
                    paren_stack.pop()
            elif tok == ";":
                in_from_at_depth.clear()
                expect_table = False
            elif tok == ",":
                if in_from_at_depth.get(depth, False):
                    expect_table = True
            out.append((kind, tok))
            prev_sig_tok = last_sig_tok
            last_sig_tok = (kind, tok)
            i += 1
            continue

        if kind == "WORD":
            up = tok.upper()
            if up == "FROM":
                if not paren_stack or paren_stack[-1] != "EXPR_FROM_FUNC":
                    in_from_at_depth[depth] = True
                    expect_table = True
                out.append((kind, tok))
                prev_sig_tok = last_sig_tok
                last_sig_tok = (kind, tok)
                i += 1
                continue
            if up == "JOIN":
                in_from_at_depth[depth] = True
                expect_table = True
                out.append((kind, tok))
                prev_sig_tok = last_sig_tok
                last_sig_tok = (kind, tok)
                i += 1
                continue
            if up in _SQL_FROM_TERMINATORS:
                in_from_at_depth[depth] = False
                expect_table = False
                out.append((kind, tok))
                prev_sig_tok = last_sig_tok
                last_sig_tok = (kind, tok)
                i += 1
                continue

        emitted: Tuple[str, str] = (kind, tok)
        if kind in ("WORD", "NUM"):
            up = tok.upper() if kind == "WORD" else ""
            is_as_alias = (
                last_sig_tok is not None
                and last_sig_tok[0] == "WORD"
                and last_sig_tok[1].upper() == "AS"
            )
            is_implicit_alias = (
                last_sig_tok is not None
                and (
                    last_sig_tok[0] in ("DQUOTE", "BQUOTE", "STR", "NUM")
                    or (last_sig_tok[0] == "WORD" and last_sig_tok[1].upper() not in _SQL_KEYWORDS)
                )
            )
            is_other_table_col = (
                last_sig_tok == ("PUNCT", ".")
                and prev_sig_tok is not None
                and _unquote_sql_ident(prev_sig_tok[0], prev_sig_tok[1]).strip().lower() in other_tables
            )
            nxt = _next_sig_token(tokens, i + 1)
            is_func_call = nxt is not None and tokens[nxt] == ("PUNCT", "(")
            is_qualifier = nxt is not None and tokens[nxt] == ("PUNCT", ".")

            if (
                multi_lower_matches
                and not is_table_pos
                and not is_as_alias
                and not is_implicit_alias
                and not is_other_table_col
                and not is_qualifier
                and not (kind == "WORD" and up in _SQL_KEYWORDS)
                and not (kind == "WORD" and tok.lower() in cte_names)
                and not (is_func_call and kind == "WORD" and up in _SQL_BUILTIN_FUNCS)
            ):
                parts: List[str] = []
                cur_len = 0
                paren_bal = 0
                matched_multi: Optional[Tuple[int, str]] = None
                for k in range(i, n):
                    tk_kind, tk_val = tokens[k]
                    if tk_kind in ("COMMENT", "STR", "DQUOTE", "BQUOTE"):
                        break
                    if tk_kind == "PUNCT" and tk_val == ";":
                        break
                    if tk_kind == "WS":
                        if parts and parts[-1] != " ":
                            parts.append(" ")
                            cur_len += 1
                        if cur_len > max_multi_len:
                            break
                        continue
                    if tk_kind == "PUNCT":
                        if tk_val == "(":
                            paren_bal += 1
                        elif tk_val == ")":
                            if paren_bal == 0:
                                break
                            paren_bal -= 1
                    parts.append(tk_val)
                    cur_len += len(tk_val)
                    if cur_len > max_multi_len:
                        break
                    if k > i and paren_bal == 0:
                        candidate = "".join(parts).strip()
                        exact_hit = multi_exact_map.get(candidate) or multi_lower_unique.get(candidate.lower())
                        if exact_hit is not None:
                            after_k = _next_sig_token(tokens, k + 1)
                            if after_k is None or tokens[after_k] != ("PUNCT", "("):
                                matched_multi = (k, exact_hit)

                if matched_multi is not None:
                    end_idx, exact_col = matched_multi
                    quoted_col = '"' + exact_col.replace('"', '""') + '"'
                    emitted = ("DQUOTE", quoted_col)
                    out.append(emitted)
                    prev_sig_tok = last_sig_tok
                    last_sig_tok = emitted
                    i = end_idx + 1
                    continue

            if (
                kind == "WORD"
                and not is_table_pos
                and not is_as_alias
                and not is_implicit_alias
                and up not in _SQL_KEYWORDS
                and tok.lower() not in cte_names
                and not is_func_call
                and not is_qualifier
                and not is_other_table_col
                and tok.lower() not in direct_cols_lower
            ):
                matched_col = unique_canon_map.get(_canon_col_key(tok))
                if matched_col is not None:
                    quoted_col = '"' + matched_col.replace('"', '""') + '"'
                    emitted = ("DQUOTE", quoted_col)

        out.append(emitted)
        prev_sig_tok = last_sig_tok
        last_sig_tok = emitted
        i += 1

    return out


def _normalize_active_dataset_sql(
    sql_query: str,
    ds_id: Optional[str] = None,
    ds_name: Optional[str] = None,
    df: Optional[pd.DataFrame] = None,
) -> str:
    if not sql_query:
        return sql_query

    tokens = _tokenize_sql(sql_query)
    cte_names = _extract_cte_names(tokens)
    candidates = _active_dataset_sql_candidates(ds_id, ds_name)
    if candidates:
        tokens = _normalize_table_refs_tokens(tokens, candidates, cte_names)
    tokens = _normalize_sql_dialect_tokens(tokens)
    if isinstance(df, pd.DataFrame) and len(df.columns) > 0:
        tokens = _normalize_column_identifiers_tokens(tokens, df, ds_id=ds_id, cte_names=cte_names)
    return "".join(t[1] for t in tokens)


_SQL_RESERVED_IDENTIFIERS = frozenset({
    "select", "from", "where", "group", "by", "order", "asc", "desc", "limit",
    "offset", "having", "join", "left", "right", "inner", "outer", "full",
    "cross", "on", "as", "and", "or", "not", "in", "is", "null", "true",
    "false", "case", "when", "then", "else", "end", "distinct", "count",
    "sum", "avg", "min", "max", "median", "stddev", "variance", "cast",
    "coalesce", "nullif", "strftime", "strptime", "date_trunc", "try_cast",
    "try_strptime", "extract", "like", "ilike", "between", "with", "union",
    "all", "over", "partition", "row_number", "rank", "dense_rank", "round",
    "abs", "floor", "ceil", "lower", "upper", "trim", "length", "substr",
    "active_dataset", "dataset", "df", "varchar", "integer", "bigint", "double",
    "timestamp", "date", "boolean",
})


def _extract_column_suggestions(
    df: pd.DataFrame,
    *,
    sql_query: str = "",
    err_msg: str = "",
    raw_tokens: Optional[List[str]] = None,
) -> List[str]:
    col_names = [str(c) for c in df.columns]
    if not col_names:
        return []
    col_exact = set(col_names)
    col_lower_map: Dict[str, str] = {}
    for col in col_names:
        col_lower_map.setdefault(col.lower(), col)

    candidates: List[str] = []
    seen_candidates: set[str] = set()

    def _push_candidate(raw: str) -> None:
        tok = str(raw or "").strip().strip('"').strip("'").strip("`")
        if not tok or tok in col_exact or tok.lower() in _SQL_RESERVED_IDENTIFIERS:
            return
        key = tok.lower()
        if key not in seen_candidates:
            seen_candidates.add(key)
            candidates.append(tok)

    err_prefix = str(err_msg or "").split("Available columns:", 1)[0]
    for pat in (
        r"Column\s+'([^']+)'\s+does not exist",
        r"Referenced column\s+[\"']([^\"']+)[\"']\s+not found",
        r"Column with name\s+([^\s\"']+)\s+does not exist",
        r"not found or ambiguous[^:]*:\s*\[([^\]]+)\]",
    ):
        for match in re.finditer(pat, err_prefix, re.IGNORECASE):
            for part in match.group(1).split(","):
                _push_candidate(part)

    for tok in raw_tokens or []:
        _push_candidate(tok)

    if sql_query:
        for qm in re.finditer(r'"([^"]+)"', sql_query):
            _push_candidate(qm.group(1))
        for wm in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", sql_query):
            _push_candidate(wm.group(1))

    similar_cols: List[str] = []
    seen_similar: set[str] = set()
    for tok in candidates:
        matches = difflib.get_close_matches(tok, col_names, n=4, cutoff=0.45)
        if not matches:
            lower_matches = difflib.get_close_matches(tok.lower(), list(col_lower_map.keys()), n=4, cutoff=0.45)
            matches = [col_lower_map[m] for m in lower_matches]
        for col in matches:
            if col not in seen_similar:
                seen_similar.add(col)
                similar_cols.append(col)
                if len(similar_cols) >= 6:
                    return similar_cols
    return similar_cols


def _handle_query_sql(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded for SQL querying."}, {}

    sql_query = str(args.get("query", "")).strip().rstrip(";")
    if not sql_query:
        return {"ok": False, "error_code": "SQL_EMPTY", "error": "SQL query string cannot be empty."}, {}

    if _FORBIDDEN_SQL_RE.search(sql_query) or not re.match(r"^(SELECT|WITH)\b", sql_query, re.IGNORECASE):
        logger.warning("[query_sql] failed: SQL_READ_ONLY_VIOLATION query=%r", sanitize_for_trace(sql_query, max_len=160))
        return {
            "ok": False,
            "error_code": "SQL_READ_ONLY_VIOLATION",
            "error": "Only read-only SELECT or WITH DuckDB SQL queries are permitted.",
        }, {}

    sql_query = _normalize_active_dataset_sql(sql_query, ds_id, ds_name, df=df)
    logger.info("[query_sql] executing: %s", sanitize_for_trace(sql_query, max_len=300))

    from backend.ds_engine.intent_schema import AnalysisIntentV2, TaskFamily, VisualizationSpec
    from backend.ds_engine.typed_operators import GovernedSQLOperator

    intent = AnalysisIntentV2(
        task_family=TaskFamily.SQL_QUERY,
        operations=["query_sql"],
        arguments={"query": sql_query, "dataset_id": ds_id or "active_dataset"},
        raw_query=sql_query,
    )
    trace_event("tool.delegate", tool="query_sql", backend=format_target(GovernedSQLOperator))
    out = GovernedSQLOperator().execute(df, intent)
    if out.status != "SUCCEEDED":
        err_code = out.error_code or "SQL_FAILED"
        err_msg = out.error_message or "SQL query validation or execution failed."
        logger.warning("[query_sql] failed: [%s] %s", err_code, sanitize_for_trace(err_msg, max_len=240))
        similar_cols = _extract_column_suggestions(df, sql_query=sql_query, err_msg=err_msg)
        err_obs: Dict[str, Any] = {
            "ok": False,
            "error_code": err_code,
            "error": err_msg,
            "available_columns": list(df.columns),
        }
        if similar_cols:
            err_obs["similar_columns"] = similar_cols
            err_obs["hint"] = (
                f"Verify column names against available_columns (closest matches: {similar_cols}). "
                "Use double quotes for columns with spaces."
            )
        return err_obs, {}

    res_df = out.dataframe if isinstance(out.dataframe, pd.DataFrame) else pd.DataFrame(out.data.get("records") or [])
    receipt_id = _record_mutation_provenance(
        dataset_id=ds_id or "active_dataset",
        dataset_name=ds_name,
        operation="SQL_QUERY",
        capability="SQL_QUERY",
        columns=out.manifest.columns_used if out.manifest else [],
        parameters={"query": sql_query},
        df_before=df,
        df_after=res_df,
        finding=out.written_finding,
        code=out.reproducible_code or sql_query,
    )
    return {
        "ok": True,
        "summary": out.written_finding,
        "columns": list(res_df.columns),
        "row_count": int(len(res_df)),
        "sample_rows": _compact_records_for_llm(res_df),
        "receipt_id": receipt_id,
    }, {
        "type": "sql_result",
        "tool": "query_sql",
        "sql": sql_query,
        "table": _df_to_table_artifact(res_df),
        "code": out.reproducible_code or sql_query,
        "receipt_id": receipt_id,
    }


def _handle_aggregate_or_group(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    from backend.core.dataset_registry import dataset_registry
    source_handle = dataset_registry.get_handle(ds_id) if ds_id else None
    if source_handle is not None:
        from backend.ds_engine.streaming_engine import StreamingAggregator, StreamingEngine

        group_by = list(args.get("group_by") or [])
        metric = args.get("metric") or None
        aggregation = str(args.get("aggregation") or "count").strip().lower()
        if aggregation in ("avg", "average"):
            aggregation = "mean"
        schema_columns = [name for name, _ in source_handle.schema]
        target = str(metric) if metric else (schema_columns[0] if schema_columns else "")
        if not target:
            return {"ok": False, "error_code": "EMPTY_SCHEMA", "error": "Dataset has no columns to aggregate."}, {}
        engine = StreamingEngine()
        try:
            records = StreamingAggregator(engine).compute_group_aggregations(
                source_handle.source_path,
                group_by=group_by,
                aggregations={target: [aggregation]},
            )
        except Exception as exc:
            return {"ok": False, "error_code": "SOURCE_NATIVE_AGGREGATE_FAILED", "error": str(exc)}, {}
        finally:
            engine.close()
        if args.get("limit") is not None:
            records = records[: int(args["limit"])]
        result_df = pd.DataFrame(records)
        return {
            "ok": True,
            "summary": f"Computed {aggregation} from the source-backed dataset without full materialization.",
            "storage_mode": "source_backed",
            "columns": list(result_df.columns),
            "row_count": len(result_df),
            "sample_rows": records[:20],
        }, {"table": _df_to_table_artifact(result_df)}
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    group_by = list(args.get("group_by") or [])
    raw_metric = args.get("metric")
    metric = raw_metric if raw_metric not in (None, "") else None
    col_map, col_err = _resolve_columns_exist(df, group_by + ([metric] if metric else []))
    if col_err:
        return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}

    resolved_group_by = [col_map[str(c)] for c in group_by]
    resolved_metric = col_map[str(metric)] if metric is not None else None

    from backend.ds_engine.intent_schema import AnalysisIntentV2, TaskFamily, VisualizationSpec
    from backend.ds_engine.typed_operators import TypedOperatorRegistry

    agg = str(args.get("aggregation") or "count").strip().lower()
    if agg in ("avg", "average"):
        agg = "mean"
    agg_args: Dict[str, Any] = {
        "aggregation": agg,
        "order": args.get("order", "desc"),
    }
    if args.get("limit") is not None:
        agg_args["limit"] = args.get("limit")

    resolved_chart = args.get("chart_type")
    if isinstance(resolved_chart, str):
        resolved_chart = resolved_chart.strip().lower() or None
        if resolved_chart == "pie":
            resolved_chart = "bar"

    intent = AnalysisIntentV2(
        task_family=TaskFamily.GROUP_AGGREGATION,
        operations=["group_data"],
        grouping=resolved_group_by,
        subjects=[resolved_metric] if resolved_metric else [],
        target_column=resolved_metric,
        statistical_requirements=[agg],
        visualization=VisualizationSpec(type=resolved_chart or "none"),
        arguments=agg_args,
    )
    out = TypedOperatorRegistry.execute_intent(df, intent)
    if out.status != "SUCCEEDED":
        return {"ok": False, "error_code": out.error_code or "AGGREGATE_FAILED", "error": out.error_message}, {}

    res_df = out.dataframe if isinstance(out.dataframe, pd.DataFrame) else pd.DataFrame(out.data.get("records") or [])
    if not res_df.empty and len(res_df) > 1 and resolved_chart != "line":
        sort_col = (
            resolved_metric
            if (resolved_metric and resolved_metric in res_df.columns and resolved_metric not in resolved_group_by)
            else ("count" if "count" in res_df.columns else None)
        )
        if sort_col:
            asc = str(args.get("order", "desc")).strip().lower() == "asc"
            res_df = res_df.sort_values(by=sort_col, ascending=asc, na_position="last")
    if args.get("limit") is not None and not res_df.empty:
        res_df = res_df.head(int(args["limit"]))

    return {
        "ok": True,
        "summary": out.written_finding,
        "columns": list(res_df.columns),
        "row_count": int(len(res_df)),
        "sample_rows": _compact_records_for_llm(res_df),
    }, {
        "table": _df_to_table_artifact(res_df),
        "plotly_spec": out.plotly_spec,
        "plot_image": out.plot_image_base64,
        "code": out.reproducible_code,
    }


def _handle_filter_and_sort(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    from backend.core.dataset_registry import dataset_registry
    source_handle = dataset_registry.get_handle(ds_id) if ds_id else None
    if source_handle is not None:
        from backend.ds_engine.streaming_engine import StreamingEngine

        schema_columns = [name for name, _ in source_handle.schema]
        by_lower = {name.lower(): name for name in schema_columns}
        raw_filters = [dict(item) for item in (args.get("filters") or [])]
        if args.get("column") is not None and args.get("operator"):
            raw_filters.append({"column": args["column"], "operator": args["operator"], "value": args.get("value")})
        engine = StreamingEngine()
        try:
            schema = engine.inspect_schema(source_handle.source_path)
            allowed = set(schema)
            predicates: List[str] = []
            parameters: List[Any] = []
            for item in raw_filters:
                raw_column = str(item.get("column") or "")
                column = raw_column if raw_column in allowed else by_lower.get(raw_column.lower())
                if not column or column not in allowed:
                    return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": f"Column '{raw_column}' was not found."}, {}
                ident = engine._sanitize_column_identifier(column, allowed)
                op = _normalize_filter_operator(item.get("operator"))
                value = item.get("value")
                if op in ("==", "!=", ">", ">=", "<", "<="):
                    predicates.append(f"{ident} {'=' if op == '==' else op} ?")
                    parameters.append(value)
                elif op in ("in", "not_in"):
                    values = value if isinstance(value, list) else [value]
                    if not values or values == [None]:
                        return {"ok": False, "error_code": "INVALID_FILTER_VALUE", "error": f"Operator '{op}' requires values."}, {}
                    placeholders = ", ".join("?" for _ in values)
                    predicates.append(f"{ident} {'NOT IN' if op == 'not_in' else 'IN'} ({placeholders})")
                    parameters.extend(values)
                elif op == "contains":
                    predicates.append(f"CAST({ident} AS VARCHAR) LIKE ?")
                    parameters.append(f"%{value}%")
                elif op in ("is_null", "is_not_null"):
                    predicates.append(f"{ident} IS {'NOT ' if op == 'is_not_null' else ''}NULL")
                else:
                    return {"ok": False, "error_code": "INVALID_FILTER_OPERATOR", "error": f"Unsupported operator '{op}'."}, {}

            reader = engine._get_reader_expression(source_handle.source_path)
            sql = f"SELECT * FROM {reader}"
            if predicates:
                sql += " WHERE " + " AND ".join(predicates)
            sort_by = args.get("sort_by")
            if sort_by:
                resolved_sort = sort_by if sort_by in allowed else by_lower.get(str(sort_by).lower())
                if not resolved_sort or resolved_sort not in allowed:
                    return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": f"Column '{sort_by}' was not found."}, {}
                sql += f" ORDER BY {engine._sanitize_column_identifier(resolved_sort, allowed)} {'ASC' if args.get('order') == 'asc' else 'DESC'}"
            sql += " LIMIT ?"
            parameters.append(int(args.get("limit") or 50))
            result_df = engine._execute(sql, parameters).df()
        except Exception as exc:
            return {"ok": False, "error_code": "SOURCE_NATIVE_FILTER_FAILED", "error": str(exc)}, {}
        finally:
            engine.close()
        return {
            "ok": True,
            "summary": f"Returned {len(result_df)} source-backed rows without full materialization.",
            "storage_mode": "source_backed",
            "columns": list(result_df.columns),
            "row_count": len(result_df),
            "sample_rows": _compact_records_for_llm(result_df),
        }, {"table": _df_to_table_artifact(result_df)}
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    raw_filters = [dict(f) if isinstance(f, dict) else f for f in (args.get("filters") or [])]
    if args.get("column") is not None and args.get("operator"):
        raw_filters.append({
            "column": args["column"],
            "operator": args["operator"],
            "value": args.get("value"),
        })
    raw_sort_by = args.get("sort_by")
    sort_by = raw_sort_by if raw_sort_by not in (None, "") else None
    check_cols = [f.get("column") for f in raw_filters if isinstance(f, dict)] + ([sort_by] if sort_by is not None else [])
    col_map, col_err = _resolve_columns_exist(df, check_cols)
    if col_err:
        return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}

    resolved_filters: List[Dict[str, Any]] = []
    for f in raw_filters:
        if not isinstance(f, dict):
            continue
        resolved_col = col_map[str(f["column"])]
        op = str(f.get("operator") or "").strip()
        val = f.get("value")
        if op in (">", ">=", "<", "<="):
            if val is None or (isinstance(val, str) and not val.strip()):
                return {
                    "ok": False,
                    "error_code": "INVALID_FILTER_VALUE",
                    "error": f"Comparison operator '{op}' on column '{resolved_col}' requires a non-null numeric value.",
                }, {}
            if not pd.api.types.is_numeric_dtype(df[resolved_col]) or pd.api.types.is_bool_dtype(df[resolved_col]):
                return {
                    "ok": False,
                    "error_code": "NON_NUMERIC_FILTER_COLUMN",
                    "error": f"Comparison operator '{op}' requires a numeric column; '{resolved_col}' has dtype '{df[resolved_col].dtype}'.",
                }, {}
            try:
                float(val)
            except (TypeError, ValueError):
                return {
                    "ok": False,
                    "error_code": "INVALID_FILTER_VALUE",
                    "error": f"Comparison operator '{op}' on numeric column '{resolved_col}' requires a numeric threshold, got {val!r}.",
                }, {}
        elif op in ("in", "not_in"):
            if val is None:
                return {
                    "ok": False,
                    "error_code": "INVALID_FILTER_VALUE",
                    "error": f"Operator '{op}' on column '{resolved_col}' requires a target value or list.",
                }, {}
            if not isinstance(val, list):
                val = [val]
        resolved_filters.append({**f, "column": resolved_col, "value": val})

    resolved_sort_by = col_map[str(sort_by)] if sort_by is not None else None

    from backend.ds_engine.intent_schema import AnalysisIntentV2, FilterSpec, TaskFamily
    from backend.ds_engine.typed_operators import TypedOperatorRegistry

    filter_specs = [FilterSpec.model_validate(f) for f in resolved_filters]
    if filter_specs:
        flt_args: Dict[str, Any] = {}
        if resolved_sort_by:
            flt_args["order"] = args.get("order", "desc")
        if args.get("limit") is not None:
            flt_args["limit"] = args.get("limit")
        intent = AnalysisIntentV2(
            task_family=TaskFamily.FILTER_SLICE,
            operations=["filter_data"],
            conditions=filter_specs,
            arguments=flt_args,
        )
        out = TypedOperatorRegistry.execute_intent(df, intent)
        if out.status != "SUCCEEDED":
            return {"ok": False, "error_code": out.error_code or "FILTER_FAILED", "error": out.error_message}, {}
        res_df = out.dataframe if isinstance(out.dataframe, pd.DataFrame) else df.copy()
        code = out.reproducible_code
        finding = out.written_finding
    else:
        res_df = df.copy()
        code = ""
        finding = f"Returned sorted dataset rows ({len(res_df)} total)."

    if resolved_sort_by and resolved_sort_by in res_df.columns:
        asc = str(args.get("order", "desc")).lower() == "asc"
        res_df = res_df.sort_values(by=resolved_sort_by, ascending=asc, na_position="last")
    if args.get("limit"):
        res_df = res_df.head(int(args["limit"]))

    return {
        "ok": True,
        "summary": finding,
        "columns": list(res_df.columns),
        "row_count": int(len(res_df)),
        "sample_rows": _compact_records_for_llm(res_df),
    }, {
        "table": _df_to_table_artifact(res_df),
        "code": code,
    }


def _apply_mutated_df(
    *,
    context: Dict[str, Any],
    ds_id: Optional[str],
    ds_name: str,
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    operation: str,
    capability: str,
    columns: List[str],
    parameters: Dict[str, Any],
    finding: str,
    code: str,
) -> Optional[str]:
    from backend.core.dataset_registry import dataset_registry
    context["df"] = df_after
    if ds_id and dataset_registry.get(ds_id) is not None:
        dataset_registry.update_dataframe(ds_id, df_after)
    if ds_id:
        try:
            from backend.core.run_events import dataset_version_manager
            dataset_version_manager.record_mutation(
                ds_id,
                dataset_name=ds_name,
                df_before=df_before,
                df_after=df_after,
                operation=operation,
                parameters=parameters,
                columns=columns,
                run_id=context.get("task_id"),
            )
        except Exception as ver_err:
            logger.warning("Dataset version snapshot failed for %s: %s", ds_id, ver_err)
    return _record_mutation_provenance(
        dataset_id=ds_id or "active_dataset",
        dataset_name=ds_name,
        operation=operation,
        capability=capability,
        columns=columns,
        parameters=parameters,
        df_before=df_before,
        df_after=df_after,
        finding=finding,
        code=code,
    )


def _handle_clean_nulls(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    cols = list(args.get("columns") or [])
    col_map, col_err = _resolve_columns_exist(df, cols)
    if col_err:
        return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}

    resolved_cols = [col_map[str(c)] for c in cols]
    method = args["method"]
    if not resolved_cols:
        if method in ("impute_mean", "impute_median", "clip_iqr"):
            numeric_cols = [
                str(c) for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            ]
            if method in ("impute_mean", "impute_median"):
                null_num_cols = [c for c in numeric_cols if df[c].isna().any()]
                resolved_cols = null_num_cols or numeric_cols
            else:
                resolved_cols = numeric_cols
            if not resolved_cols:
                return {
                    "ok": False,
                    "error_code": "NUMERIC_COLUMNS_REQUIRED",
                    "error": f"No applicable numeric columns found in active dataset for '{method}'.",
                }, {}
        elif method in ("impute_mode", "impute_constant"):
            null_cols = [str(c) for c in df.columns if df[c].isna().any()]
            resolved_cols = null_cols or [str(c) for c in df.columns]

    from backend.ds_engine.intent_schema import AnalysisIntentV2, TaskFamily
    from backend.ds_engine.typed_operators import TypedOperatorRegistry

    op_args: Dict[str, Any] = {"method": method}
    if resolved_cols:
        op_args["columns"] = list(resolved_cols)
    if args.get("fill_value") is not None:
        op_args["fill_value"] = args["fill_value"]

    intent = AnalysisIntentV2(
        task_family=TaskFamily.DATA_CLEANING,
        operations=[method],
        subjects=list(resolved_cols) if resolved_cols else list(df.columns),
        arguments=op_args,
    )
    out = TypedOperatorRegistry.execute_intent(df, intent)
    if out.status != "SUCCEEDED" or out.dataframe is None:
        return {"ok": False, "error_code": out.error_code or "CLEAN_FAILED", "error": out.error_message}, {}

    new_df = out.dataframe
    receipt_id = _apply_mutated_df(
        context=context,
        ds_id=ds_id,
        ds_name=ds_name,
        df_before=df,
        df_after=new_df,
        operation=method,
        capability="DATA_CLEAN",
        columns=list(resolved_cols) or list(df.columns),
        parameters=op_args,
        finding=out.written_finding,
        code=out.reproducible_code,
    )
    return {
        "ok": True,
        "summary": out.written_finding,
        "rows_before": int(len(df)),
        "rows_after": int(len(new_df)),
        "columns": list(new_df.columns),
        "sample_rows": _compact_records_for_llm(new_df, 5),
        "receipt_id": receipt_id,
    }, {
        "dataset_updated": True,
        "updated_df": new_df,
        "table": _df_to_table_artifact(new_df, 50),
        "code": out.reproducible_code,
        "receipt_id": receipt_id,
    }


def _handle_transform_features(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    cols = list(args.get("columns") or [])
    raw_t_col = args.get("time_column")
    t_col = raw_t_col if raw_t_col not in (None, "") else None
    raw_g_col = args.get("group_column")
    g_col = raw_g_col if raw_g_col not in (None, "") else None

    col_map, col_err = _resolve_columns_exist(df, cols + ([t_col] if t_col else []) + ([g_col] if g_col else []))
    if col_err:
        return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}

    resolved_cols = [col_map[str(c)] for c in cols]
    resolved_t_col = col_map[str(t_col)] if t_col is not None else None
    resolved_g_col = col_map[str(g_col)] if g_col is not None else None

    from backend.ds_engine.intent_schema import AnalysisIntentV2, TaskFamily
    from backend.ds_engine.typed_operators import TypedOperatorRegistry

    method = args["method"]
    if method in ("standardize", "normalize_minmax", "yeo_johnson", "log_transform"):
        empty_cols = [c for c in resolved_cols if df[c].dropna().empty]
        if empty_cols:
            return {
                "ok": False,
                "error_code": "INSUFFICIENT_DATA",
                "error": f"Cannot apply '{method}': column(s) {empty_cols} contain only missing values.",
            }, {}

    op_args: Dict[str, Any] = {"method": method, "columns": list(resolved_cols)}
    if resolved_t_col:
        op_args["time_column"] = resolved_t_col
    if resolved_g_col:
        op_args["group_column"] = resolved_g_col
    if args.get("new_name"):
        op_args["new_name"] = args["new_name"]

    if method == "create_lag":
        lag_order = args.get("lag_order") if args.get("lag_order") is not None else (
            args.get("window") if args.get("window") is not None else 1
        )
        op_args["lag_order"] = int(lag_order)
    elif method == "create_difference":
        lag_order = args.get("lag_order") if args.get("lag_order") is not None else (
            args.get("window") if args.get("window") is not None else 1
        )
        op_args["lag_order"] = int(lag_order)
    elif method == "create_rolling":
        win_size = args.get("window_size") if args.get("window_size") is not None else (
            args.get("window") if args.get("window") is not None else 3
        )
        op_args["window_size"] = int(win_size)
        op_args["aggregation"] = args.get("aggregation") or "mean"
    elif method == "create_calendar_features":
        cal_col = resolved_t_col or (resolved_cols[0] if resolved_cols else None)
        dt_fmt = args.get("datetime_format")
        if not dt_fmt and cal_col and cal_col in df.columns:
            dt_fmt = _infer_unambiguous_datetime_format(df[cal_col])
        if dt_fmt:
            op_args["datetime_format"] = dt_fmt

    if args.get("window") is not None:
        op_args["window"] = args["window"]

    work_df = df
    if method in ("create_lag", "create_rolling", "create_difference") and resolved_t_col and resolved_t_col in df.columns:
        inferred_t_fmt = _infer_unambiguous_datetime_format(df[resolved_t_col])
        if inferred_t_fmt:
            work_df = df.copy()
            parsed_t = pd.to_datetime(work_df[resolved_t_col], format=inferred_t_fmt, errors="coerce")
            if parsed_t.notna().all():
                work_df[resolved_t_col] = parsed_t
    else:
        inferred_t_fmt = None

    intent = AnalysisIntentV2(
        task_family=TaskFamily.FEATURE_ENGINEERING,
        operations=[method],
        subjects=list(resolved_cols),
        time_column=resolved_t_col,
        arguments=op_args,
    )
    out = TypedOperatorRegistry.execute_intent(work_df, intent)
    if out.status != "SUCCEEDED" or out.dataframe is None:
        return {"ok": False, "error_code": out.error_code or "TRANSFORM_FAILED", "error": out.error_message}, {}

    new_df = out.dataframe
    if (
        work_df is not df
        and inferred_t_fmt
        and resolved_t_col
        and resolved_t_col in new_df.columns
        and pd.api.types.is_datetime64_any_dtype(new_df[resolved_t_col])
    ):
        new_df = new_df.copy()
        new_df[resolved_t_col] = new_df[resolved_t_col].dt.strftime(inferred_t_fmt)
    receipt_id = _apply_mutated_df(
        context=context,
        ds_id=ds_id,
        ds_name=ds_name,
        df_before=df,
        df_after=new_df,
        operation=method,
        capability="FEATURE_ENGINEERING",
        columns=list(resolved_cols),
        parameters=op_args,
        finding=out.written_finding,
        code=out.reproducible_code,
    )
    return {
        "ok": True,
        "summary": out.written_finding,
        "rows_after": int(len(new_df)),
        "columns": list(new_df.columns),
        "sample_rows": _compact_records_for_llm(new_df, 5),
        "receipt_id": receipt_id,
    }, {
        "dataset_updated": True,
        "updated_df": new_df,
        "table": _df_to_table_artifact(new_df, 50),
        "code": out.reproducible_code,
        "receipt_id": receipt_id,
    }


def _handle_diagnose_missingness(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    cols = list(args.get("columns") or [])
    covs = list(args.get("covariate_cols") or [])
    raw_group_by = args.get("group_by_col")
    group_by_col = raw_group_by if raw_group_by not in (None, "") else None

    check_cols = cols + covs + ([group_by_col] if group_by_col is not None else [])
    col_map, col_err = _resolve_columns_exist(df, check_cols)
    if col_err:
        return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}

    resolved_cols = [col_map[str(c)] for c in cols]
    resolved_covs = [col_map[str(c)] for c in covs]
    resolved_group_by = col_map[str(group_by_col)] if group_by_col is not None else None

    resolved_args = dict(args)
    if args.get("columns") is not None:
        resolved_args["columns"] = resolved_cols
    if args.get("covariate_cols") is not None:
        resolved_args["covariate_cols"] = resolved_covs
    if group_by_col is not None:
        resolved_args["group_by_col"] = resolved_group_by

    raw_impute_method = resolved_args.get("impute_method")
    if isinstance(raw_impute_method, str):
        norm_imp = raw_impute_method.strip().lower()
        impute_alias_map = {
            "group_median": "median",
            "group_mean": "mean",
            "group_mode": "mode",
        }
        resolved_args["impute_method"] = impute_alias_map.get(norm_imp, norm_imp)

    from backend.ds_engine.typed_operators import TypedOperatorRegistry

    out = TypedOperatorRegistry.execute_tool(df, "diagnose_missingness", arguments=resolved_args)
    if out.status != "SUCCEEDED":
        return {"ok": False, "error_code": out.error_code or "MISSINGNESS_FAILED", "error": out.error_message}, {}

    res_df = pd.DataFrame(out.data.get("records") or [])
    did_impute = bool(out.data.get("imputed"))
    receipt_id = None
    updated_df = out.dataframe if isinstance(out.dataframe, pd.DataFrame) else None
    if did_impute and updated_df is not None:
        receipt_id = _apply_mutated_df(
            context=context,
            ds_id=ds_id,
            ds_name=ds_name,
            df_before=df,
            df_after=updated_df,
            operation="DIAGNOSE_AND_IMPUTE_MISSINGNESS",
            capability="DATA_CLEAN",
            columns=resolved_cols,
            parameters=resolved_args,
            finding=out.written_finding,
            code=out.reproducible_code,
        )

    return {
        "ok": True,
        "summary": out.written_finding,
        "mar_columns": out.data.get("mar_columns"),
        "mcar_columns": out.data.get("mcar_columns"),
        "imputed": did_impute,
        "sample_rows": _compact_records_for_llm(res_df),
        "receipt_id": receipt_id,
    }, {
        "table": _df_to_table_artifact(res_df),
        "plotly_spec": out.plotly_spec,
        "plot_image": out.plot_image_base64,
        "code": out.reproducible_code,
        "dataset_updated": did_impute,
        "updated_df": updated_df if did_impute else None,
        "receipt_id": receipt_id,
    }


_STAT_TEST_ALIASES: Dict[str, str] = {
    "ttest": "welch_ttest",
    "t_test": "welch_ttest",
    "t-test": "welch_ttest",
    "independent_ttest": "independent_ttest",
    "welch_ttest": "welch_ttest",
    "student_ttest": "student_ttest",
    "paired_ttest": "paired_ttest",
    "mannwhitney": "mann_whitney_u",
    "mann_whitney": "mann_whitney_u",
    "mann-whitney": "mann_whitney_u",
    "mann_whitney_u": "mann_whitney_u",
    "wilcoxon": "wilcoxon_signed_rank",
    "wilcoxon_signed_rank": "wilcoxon_signed_rank",
    "anova": "one_way_anova",
    "one_way_anova": "one_way_anova",
    "kruskal": "kruskal_wallis",
    "kruskal_wallis": "kruskal_wallis",
    "chi2": "chi_square_independence",
    "chi_square": "chi_square_independence",
    "chisquare": "chi_square_independence",
    "chi_square_independence": "chi_square_independence",
    "fisher": "fisher_exact",
    "fisher_exact": "fisher_exact",
    "stationarity": "stationarity",
    "stationarity_test": "stationarity",
    "adf": "stationarity",
    "kpss": "stationarity",
    "unit_root": "stationarity",
}

_EXTRA_SINGLE_COL_KEYS = (
    "col_x", "col_y", "duration_col", "event_col", "group_col",
    "variant_col", "outcome_col", "user_col", "entity_col", "timestamp_col",
    "numeric_predictor", "outcome_column", "group_by_col",
    "time_column", "target_column", "group_column", "value_column",
)
_EXTRA_LIST_COL_KEYS = ("columns", "guardrail_cols", "strata_cols", "confounder_cols")


def _handle_run_statistical_analysis(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    a_type = args["analysis_type"]
    cols = list(args.get("columns") or [])
    target = args.get("target_column") if args.get("target_column") not in (None, "") else None
    group = args.get("group_column") if args.get("group_column") not in (None, "") else None
    time_col = args.get("time_column") if args.get("time_column") not in (None, "") else None
    event_col = args.get("event_column") if args.get("event_column") not in (None, "") else None
    entity_col = args.get("entity_column") if args.get("entity_column") not in (None, "") else None
    confounders = list(args.get("confounder_cols") or [])
    extra = dict(args.get("extra_params") or {})

    extra_col_refs: List[str] = []
    for k in _EXTRA_SINGLE_COL_KEYS:
        if isinstance(extra.get(k), str) and extra[k]:
            extra_col_refs.append(extra[k])
    for k in _EXTRA_LIST_COL_KEYS:
        val = extra.get(k)
        if isinstance(val, list):
            extra_col_refs.extend(str(v) for v in val if v is not None)
    if isinstance(extra.get("comparisons"), list):
        for pair in extra["comparisons"]:
            if isinstance(pair, (list, tuple)):
                extra_col_refs.extend(str(v) for v in pair if v is not None)

    check_cols = (
        cols
        + confounders
        + [c for c in (target, group, time_col, event_col, entity_col) if c is not None]
        + extra_col_refs
    )
    col_map, col_err = _resolve_columns_exist(df, check_cols)
    if col_err:
        return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}

    cols = [col_map[str(c)] for c in cols]
    confounders = [col_map[str(c)] for c in confounders]
    target = col_map[str(target)] if target is not None else None
    group = col_map[str(group)] if group is not None else None
    time_col = col_map[str(time_col)] if time_col is not None else None
    event_col = col_map[str(event_col)] if event_col is not None else None
    entity_col = col_map[str(entity_col)] if entity_col is not None else None

    for k in _EXTRA_SINGLE_COL_KEYS:
        if isinstance(extra.get(k), str) and extra[k]:
            extra[k] = col_map[str(extra[k])]
    for k in _EXTRA_LIST_COL_KEYS:
        if isinstance(extra.get(k), list):
            extra[k] = [col_map[str(v)] for v in extra[k] if v is not None]
    if isinstance(extra.get("comparisons"), list):
        extra["comparisons"] = [
            [col_map[str(v)] for v in pair if v is not None] if isinstance(pair, (list, tuple)) else pair
            for pair in extra["comparisons"]
        ]

    from backend.ds_engine.intent_schema import AnalysisIntentV2, CorrelationSpec, TaskFamily, VisualizationSpec
    from backend.ds_engine.typed_operators import TypedOperatorRegistry

    work_df = df

    if a_type in ("survival_analysis", "ab_experiment", "simpson_paradox_check", "sessionize_events"):
        op_args: Dict[str, Any] = dict(extra)
        if a_type == "survival_analysis":
            if time_col:
                op_args["duration_col"] = time_col
            if event_col:
                op_args["event_col"] = event_col
            if group:
                op_args["group_col"] = group
        elif a_type == "ab_experiment":
            if group:
                op_args["variant_col"] = group
            if target:
                op_args["outcome_col"] = target
            if entity_col:
                op_args["user_col"] = entity_col
        elif a_type == "simpson_paradox_check":
            if confounders:
                op_args["confounder_cols"] = confounders
            if target:
                op_args["metric_col"] = target
            if group:
                op_args["group_col"] = group
            if cols and len(cols) >= 2 and not target:
                op_args["col_x"] = cols[0]
                op_args["col_y"] = cols[1]
            if args.get("method"):
                op_args["method"] = args["method"]
        elif a_type == "sessionize_events":
            if entity_col:
                op_args["entity_col"] = entity_col
            if time_col:
                op_args["timestamp_col"] = time_col
            if event_col:
                op_args["event_col"] = event_col
            ts_col = op_args.get("timestamp_col")
            if ts_col and ts_col in df.columns:
                inferred_fmt = _infer_unambiguous_datetime_format(df[ts_col])
                if inferred_fmt:
                    work_df = df.copy()
                    parsed_ts = pd.to_datetime(work_df[ts_col], format=inferred_fmt, errors="coerce")
                    if parsed_ts.notna().any():
                        work_df[ts_col] = parsed_ts
        op_args["alpha"] = args.get("alpha", 0.05)
        if args.get("chart_type"):
            op_args["chart_type"] = args["chart_type"]
        out = TypedOperatorRegistry.execute_tool(work_df, a_type, arguments=op_args)
    else:
        family_map = {
            "eda_data": TaskFamily.GENERAL_EDA,
            "correlate_data": TaskFamily.CORRELATION_ANALYSIS,
            "statistical_test": TaskFamily.STATISTICAL_TEST,
            "detect_anomalies": TaskFamily.ANOMALY_DETECTION,
            "cluster_data": TaskFamily.CLUSTERING,
            "pca_analysis": TaskFamily.DIMENSIONALITY_REDUCTION,
        }
        fam = family_map[a_type]
        op_args = dict(extra)
        if args.get("method"):
            op_args["method"] = args["method"]
        if args.get("sensitivity") is not None:
            op_args["sensitivity"] = args["sensitivity"]
        if args.get("n_clusters") is not None:
            op_args["n_clusters"] = args["n_clusters"]
            op_args["n_components"] = args["n_clusters"]
        op_args["alpha"] = args.get("alpha", 0.05)

        numeric_cols = [
            str(c) for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
        if not cols and target and a_type in ("detect_anomalies",):
            cols = [target]
        if not cols and a_type in ("eda_data", "correlate_data", "detect_anomalies", "cluster_data", "pca_analysis"):
            if a_type == "eda_data":
                cols = list(df.columns)
            else:
                cols = numeric_cols[:12]

        corr_spec: Optional[CorrelationSpec] = None
        vis_type = args.get("chart_type") or "none"

        if a_type == "correlate_data":
            raw_method = str(op_args.get("method") or "pearson").strip().lower()
            if raw_method not in ("pearson", "spearman", "kendall"):
                return {
                    "ok": False,
                    "error_code": "INVALID_CORRELATION_METHOD",
                    "error": f"Unsupported correlation method '{raw_method}'. Supported: pearson, spearman, kendall.",
                }, {}
            req_chart = str(args.get("chart_type") or "").strip().lower()
            raw_spec = extra.get("correlation_spec")
            if isinstance(raw_spec, dict):
                corr_spec = CorrelationSpec.model_validate(raw_spec)
            else:
                use_pairwise = (
                    len(cols) == 2
                    and (req_chart == "scatter" or extra.get("analysis_mode") == "pairwise" or raw_method == "kendall")
                )
                if raw_method == "kendall" and not use_pairwise:
                    return {
                        "ok": False,
                        "error_code": "INVALID_CORRELATION_METHOD",
                        "error": "Matrix correlation supports 'pearson' or 'spearman'; 'kendall' requires exactly 2 columns.",
                    }, {}
                rel_form = "monotonic" if raw_method == "spearman" else "linear"
                corr_methods = ["pearson", "kendall"] if raw_method == "kendall" else [raw_method]
                if use_pairwise:
                    c_chart = "none" if req_chart == "none" else "scatter"
                    corr_spec = CorrelationSpec(
                        analysis_mode="pairwise",
                        relationship_form=rel_form,
                        correlation_methods=corr_methods,
                        chart_type=c_chart,
                        smoother=extra.get("smoother", "none"),
                        expected_direction=extra.get("expected_direction", "unspecified"),
                    )
                else:
                    c_chart = "none" if req_chart == "none" else "heatmap"
                    corr_spec = CorrelationSpec(
                        analysis_mode="matrix",
                        relationship_form=rel_form,
                        correlation_methods=corr_methods,
                        chart_type=c_chart,
                        smoother="none",
                        expected_direction="unspecified",
                    )
            vis_type = corr_spec.chart_type

        elif a_type == "statistical_test":
            raw_test = str(args.get("method") or extra.get("test_type") or "").strip().lower()
            if raw_test:
                resolved_test = _STAT_TEST_ALIASES.get(raw_test, raw_test)
                op_args["test_type"] = resolved_test
            if "columns" not in op_args:
                if cols:
                    op_args["columns"] = list(cols)
                elif target and group:
                    op_args["columns"] = [target, group]
                elif target and time_col:
                    op_args["columns"] = [time_col, target]
            if group and "group_column" not in op_args:
                op_args["group_column"] = group
            if target and "target_column" not in op_args:
                op_args["target_column"] = target
            if time_col and "time_column" not in op_args:
                op_args["time_column"] = time_col
            if op_args.get("test_type") == "stationarity":
                st_time = op_args.get("time_column")
                if st_time and st_time in df.columns:
                    inferred_fmt = _infer_unambiguous_datetime_format(df[st_time])
                    if inferred_fmt:
                        work_df = df.copy()
                        parsed_t = pd.to_datetime(work_df[st_time], format=inferred_fmt, errors="coerce")
                        if parsed_t.notna().any():
                            work_df[st_time] = parsed_t.dt.strftime("%Y-%m-%d %H:%M:%S")

        elif a_type == "detect_anomalies":
            raw_anom_method = str(op_args.get("method") or "iqr").strip().lower()
            if raw_anom_method in ("z_score", "z-score"):
                raw_anom_method = "zscore"
            op_args["method"] = raw_anom_method
            if op_args.get("sensitivity") is None:
                op_args["sensitivity"] = {"iqr": 1.5, "zscore": 3.0, "isolation_forest": 0.05}.get(raw_anom_method, 1.5)

        elif a_type == "cluster_data":
            op_args.setdefault("scaling", "standard")
            if op_args.get("mode") != "elbow" and op_args.get("n_clusters") is None and op_args.get("k") is None:
                op_args["n_clusters"] = 3

        elif a_type == "pca_analysis":
            if op_args.get("n_components") is None:
                op_args["n_components"] = min(2, len(cols)) if len(cols) >= 2 else 2

        intent = AnalysisIntentV2(
            task_family=fam,
            operations=[a_type],
            subjects=cols,
            target_column=target,
            grouping=[group] if group else [],
            time_column=time_col,
            visualization=VisualizationSpec(type=vis_type),
            correlation_spec=corr_spec,
            arguments=op_args,
        )
        out = TypedOperatorRegistry.execute_intent(work_df, intent)

    if out.status != "SUCCEEDED":
        return {"ok": False, "error_code": out.error_code or "ANALYSIS_FAILED", "error": out.error_message}, {}

    res_df = out.dataframe if isinstance(out.dataframe, pd.DataFrame) else pd.DataFrame(out.data.get("records") or [])
    receipt_id = _record_mutation_provenance(
        dataset_id=ds_id or "active_dataset",
        dataset_name=ds_name,
        operation=a_type.upper(),
        capability=a_type.upper(),
        columns=out.manifest.columns_used if out.manifest else cols,
        parameters=args,
        df_before=df,
        df_after=res_df if not res_df.empty else df,
        finding=out.written_finding,
        code=out.reproducible_code,
    )
    scalar_metrics = {
        k: v for k, v in (out.data or {}).items()
        if k != "records" and isinstance(v, (int, float, str, bool))
    }
    return {
        "ok": True,
        "analysis_type": a_type,
        "summary": out.written_finding,
        "data_highlights": {k: v for k, v in (out.data or {}).items() if k != "records"},
        "columns": list(res_df.columns) if not res_df.empty else [],
        "row_count": int(len(res_df)),
        "sample_rows": _compact_records_for_llm(res_df),
        "receipt_id": receipt_id,
    }, {
        "type": "analysis",
        "table": _df_to_table_artifact(res_df) if not res_df.empty else None,
        "plotly_spec": out.plotly_spec,
        "plot_image": out.plot_image_base64,
        "code": out.reproducible_code,
        "metrics": scalar_metrics,
        "receipt_id": receipt_id,
    }


def _handle_forecast_timeseries(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    t_col = args["time_column"]
    y_col = args["target_column"]
    col_map, col_err = _resolve_columns_exist(df, [t_col, y_col])
    if col_err:
        return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}

    resolved_t = col_map[str(t_col)]
    resolved_y = col_map[str(y_col)]
    dt_fmt = args.get("datetime_format") or _infer_unambiguous_datetime_format(df[resolved_t])

    from backend.ds_engine.timeseries_engine import timeseries_engine
    try:
        trace_event("tool.delegate", tool="forecast_series", backend=format_target(timeseries_engine.run_forecast))
        res = timeseries_engine.run_forecast(
            df=df,
            time_column=resolved_t,
            target_column=resolved_y,
            model_type=args.get("model_type", "arima"),
            horizon=int(args.get("horizon", 7)),
            dataset_id=ds_id or "active_dataset",
            dataset_name=ds_name,
            datetime_format=dt_fmt,
        )
    except Exception as exc:
        return {"ok": False, "error_code": "FORECAST_FAILED", "error": str(exc)}, {}

    forecast_rows = res.get("forecast_records") or res.get("forecast") or res.get("forecast_values") or []
    res_df = pd.DataFrame(forecast_rows) if isinstance(forecast_rows, list) else pd.DataFrame()
    scalar_metrics = {
        k: v for k, v in (res.get("metrics") or {}).items()
        if isinstance(v, (int, float, str, bool))
    }
    return {
        "ok": True,
        "time_column": resolved_t,
        "target_column": resolved_y,
        "model_type": res.get("model_type") or res.get("model") or args.get("model_type"),
        "horizon": args.get("horizon", 7),
        "metrics": res.get("metrics"),
        "baseline_metrics": res.get("baseline_metrics"),
        "sample_rows": _compact_records_for_llm(res_df),
        "summary": res.get("summary") or res.get("finding") or f"Forecast generated for {resolved_y} over {args.get('horizon', 7)} steps.",
    }, {
        "type": "forecast",
        "table": _df_to_table_artifact(res_df) if not res_df.empty else None,
        "plotly_spec": res.get("plotly_spec"),
        "plot_image": res.get("plot_base64") or res.get("plot_image_base64"),
        "code": res.get("reproducible_code"),
        "metrics": scalar_metrics,
    }


def _handle_train_automl(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    raw_target = args["target_column"]
    raw_features = args.get("feature_columns")
    raw_time = args.get("time_column") if args.get("time_column") not in (None, "") else None
    check_cols = [raw_target] + (list(raw_features) if raw_features else []) + ([raw_time] if raw_time is not None else [])
    col_map, col_err = _resolve_columns_exist(df, check_cols)
    if col_err:
        return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}

    target = col_map[str(raw_target)]
    features = [col_map[str(c)] for c in raw_features] if raw_features else [str(c) for c in df.columns if str(c) != target]
    time_col = col_map[str(raw_time)] if raw_time is not None else None

    from backend.dataset_engine.ml_engine import ml_engine
    from backend.ds_engine.target_leakage import TargetLeakageDetector

    task = args.get("task", "auto")
    resolved_task = task
    if task == "auto":
        try:
            resolved_task = ml_engine.validate_target(df, target, task=task)["resolved_task"]
        except Exception:
            resolved_task = "auto"

    if resolved_task == "classification" and not args.get("allow_leakage_features", False):
        leakage = TargetLeakageDetector.assess_classification(df, target_column=target, feature_columns=features)
        if leakage.has_deterministic_signal:
            flagged = [s.feature for s in leakage.signals]
            return {
                "ok": False,
                "error_code": "TARGET_LEAKAGE_DETECTED",
                "error": (
                    f"Target leakage guard blocked training: feature(s) {flagged} nearly deterministically "
                    f"encode '{target}' on held-out folds. Drop leaking column(s) from feature_columns or confirm."
                ),
                "leaking_features": [s.to_dict() for s in leakage.signals],
            }, {}

    val_strategy = str(args.get("validation_strategy", "split")).strip().lower()
    if val_strategy == "cross_validation":
        val_strategy = "cv"

    work_df = df
    # Normalize datetime64 feature columns and unambiguous DD/MM/YYYY time columns on an execution copy
    # so sklearn SimpleImputer (which rejects datetime64) and pd.to_datetime (for time_series_split) succeed.
    dt_feat_cols = [c for c in features if c in df.columns and pd.api.types.is_datetime64_any_dtype(df[c])]
    inferred_time_fmt = _infer_unambiguous_datetime_format(df[time_col]) if (time_col and time_col in df.columns) else None
    if dt_feat_cols or (val_strategy == "time_series_split" and inferred_time_fmt):
        work_df = df.copy()
        for dc in dt_feat_cols:
            work_df[dc] = work_df[dc].dt.strftime("%Y-%m-%d %H:%M:%S").where(work_df[dc].notna(), None)
        if val_strategy == "time_series_split" and time_col and inferred_time_fmt:
            parsed_t = pd.to_datetime(work_df[time_col], format=inferred_time_fmt, errors="coerce")
            if parsed_t.notna().any():
                work_df[time_col] = parsed_t.dt.strftime("%Y-%m-%d %H:%M:%S").where(parsed_t.notna(), None)

    try:
        trace_event("tool.delegate", tool="train_automl", backend=format_target(ml_engine.train_model))
        res = ml_engine.train_model(
            df=work_df,
            target=target,
            features=features,
            task=task,
            algorithm=args.get("algorithm", "auto"),
            validation_strategy=val_strategy,
            test_size=float(args.get("test_size", 0.2)),
            cv_folds=int(args.get("cv_folds", 5)),
            dataset_id=ds_id or "active_dataset",
            time_column=time_col,
        )
    except Exception as exc:
        return {"ok": False, "error_code": "ML_TRAIN_FAILED", "error": str(exc)}, {}

    if res.get("model_id"):
        context["last_model_id"] = res.get("model_id")
        context["last_model_dataset_id"] = ds_id or "active_dataset"

    receipt_id = _record_mutation_provenance(
        dataset_id=ds_id or "active_dataset",
        dataset_name=ds_name,
        operation="AUTOML_TOURNAMENT" if args.get("algorithm") in ("auto", "automl") else "ML_TRAIN",
        capability="SUPERVISED_ML",
        columns=[target] + features,
        parameters=args,
        df_before=df,
        df_after=df,
        finding=res.get("summary") or f"Trained {res.get('algorithm')} for '{target}'.",
    )
    leaderboard = res.get("tournament") or res.get("leaderboard") or res.get("feature_importances") or []
    res_df = pd.DataFrame(leaderboard) if isinstance(leaderboard, list) and leaderboard else pd.DataFrame()
    scalar_metrics = {
        k: v for k, v in (res.get("metrics") or {}).items()
        if isinstance(v, (int, float, str, bool))
    }
    return {
        "ok": True,
        "model_id": res.get("model_id"),
        "target_column": target,
        "features": res.get("features") or features,
        "task": res.get("task"),
        "algorithm": res.get("algorithm"),
        "metrics": res.get("metrics"),
        "cross_validation": res.get("cross_validation"),
        "feature_importances": (res.get("feature_importances") or [])[:10],
        "leaderboard": (res.get("tournament") or res.get("leaderboard") or [])[:8],
        "receipt_id": receipt_id,
    }, {
        "type": "ml_model",
        "table": _df_to_table_artifact(res_df) if not res_df.empty else None,
        "plotly_spec": res.get("plotly_spec"),
        "plot_image": res.get("plot_base64") or res.get("plot_image_base64"),
        "metrics": scalar_metrics,
        "receipt_id": receipt_id,
    }


def _normalize_col_arg_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, list):
        return [str(item).strip() for item in val if item is not None and str(item).strip()]
    return []


def _dedupe_column_names(cols: List[Any]) -> List[str]:
    seen: Dict[str, int] = {}
    out: List[str] = []
    for raw in cols:
        name = str(raw)
        cnt = seen.get(name, 0)
        if cnt == 0:
            out.append(name)
        else:
            out.append(f"{name}_{cnt + 1}")
        seen[name] = cnt + 1
    return out


def _render_matplotlib_png(fig: Any, *, dpi: int = 110) -> str:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    try:
        FigureCanvasAgg(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none", bbox_inches="tight")
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    finally:
        fig.clear()


def _handle_join_datasets(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.core.dataset_registry import DatasetEntry, dataset_registry
    from backend.ds_engine.dataset_profiler import DatasetProfiler

    raw_left_id = str(args.get("left_dataset_id") or "").strip() or None
    raw_right_id = str(args["right_dataset_id"]).strip()

    if raw_left_id:
        if raw_left_id == context.get("dataset_id") and isinstance(context.get("df"), pd.DataFrame):
            left_id = raw_left_id
            left_df = context["df"]
            left_entry = dataset_registry.get(raw_left_id)
            left_name = (left_entry.name if left_entry else None) or context.get("dataset_name") or raw_left_id
        else:
            left_entry = dataset_registry.get(raw_left_id)
            left_df = dataset_registry.get_dataframe(raw_left_id)
            if left_df is None:
                avail = [d.dataset_id for d in dataset_registry.list_all()]
                return {
                    "ok": False,
                    "error_code": "DATASET_NOT_FOUND",
                    "error": f"Left dataset '{raw_left_id}' not found. Available datasets: {avail}",
                }, {}
            left_id = left_entry.dataset_id if left_entry else raw_left_id
            left_name = left_entry.name if left_entry else raw_left_id
    else:
        resolved_left_id, left_df, left_name = _get_active_context_df(context)
        if left_df is None:
            avail = [d.dataset_id for d in dataset_registry.list_all()]
            return {
                "ok": False,
                "error_code": "DATASET_NOT_FOUND" if avail else "NO_DATASET",
                "error": f"No active left dataset is loaded. Available datasets: {avail}",
            }, {}
        left_id = resolved_left_id or "active_dataset"

    if raw_right_id == context.get("dataset_id") and isinstance(context.get("df"), pd.DataFrame):
        right_df = context["df"]
        right_entry = dataset_registry.get(raw_right_id)
        right_name = (right_entry.name if right_entry else None) or context.get("dataset_name") or raw_right_id
    else:
        right_entry = dataset_registry.get(raw_right_id)
        right_df = dataset_registry.get_dataframe(raw_right_id)
        if right_df is None:
            avail = [d.dataset_id for d in dataset_registry.list_all()]
            return {
                "ok": False,
                "error_code": "DATASET_NOT_FOUND",
                "error": f"Right dataset '{raw_right_id}' not found. Available datasets: {avail}",
            }, {}
        right_name = right_entry.name if right_entry else raw_right_id

    on_cols = _normalize_col_arg_list(args.get("on"))
    left_on_cols = _normalize_col_arg_list(args.get("left_on"))
    right_on_cols = _normalize_col_arg_list(args.get("right_on"))

    if on_cols and (left_on_cols or right_on_cols):
        return {
            "ok": False,
            "error_code": "AMBIGUOUS_JOIN_KEYS",
            "error": "Provide either 'on' or ('left_on' and 'right_on'), not both.",
        }, {}

    if not on_cols:
        if not left_on_cols or not right_on_cols:
            return {
                "ok": False,
                "error_code": "KEY_COLUMNS_REQUIRED",
                "error": "Join key column(s) required: specify 'on', or both 'left_on' and 'right_on'.",
            }, {}
        if len(left_on_cols) != len(right_on_cols):
            return {
                "ok": False,
                "error_code": "KEY_COLUMNS_REQUIRED",
                "error": f"left_on ({len(left_on_cols)}) and right_on ({len(right_on_cols)}) must specify the same number of columns.",
            }, {}
        l_map, l_err = _resolve_columns_exist(left_df, left_on_cols)
        if l_err:
            return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": f"Left dataset '{left_name}': {l_err}"}, {}
        r_map, r_err = _resolve_columns_exist(right_df, right_on_cols)
        if r_err:
            return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": f"Right dataset '{right_name}': {r_err}"}, {}
        resolved_left_keys = [l_map[c] for c in left_on_cols]
        resolved_right_keys = [r_map[c] for c in right_on_cols]
    else:
        l_map, l_err = _resolve_columns_exist(left_df, on_cols)
        if l_err:
            return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": f"Left dataset '{left_name}': {l_err}"}, {}
        r_map, r_err = _resolve_columns_exist(right_df, on_cols)
        if r_err:
            return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": f"Right dataset '{right_name}': {r_err}"}, {}
        resolved_left_keys = [l_map[c] for c in on_cols]
        resolved_right_keys = [r_map[c] for c in on_cols]

    # Guard against runaway cartesian joins before allocating memory
    if not left_df.empty and not right_df.empty:
        est_inner_rows: Optional[int] = None
        try:
            l_vc = left_df.groupby(resolved_left_keys, dropna=False).size()
            r_vc = right_df.groupby(resolved_right_keys, dropna=False).size()
            l_vc.index = pd.MultiIndex.from_tuples([idx if isinstance(idx, tuple) else (idx,) for idx in l_vc.index])
            r_vc.index = pd.MultiIndex.from_tuples([idx if isinstance(idx, tuple) else (idx,) for idx in r_vc.index])
            common_idx = l_vc.index.intersection(r_vc.index)
            est_inner_rows = int((l_vc.loc[common_idx] * r_vc.loc[common_idx]).sum()) if len(common_idx) > 0 else 0
        except Exception:
            est_inner_rows = None
        if est_inner_rows is not None and est_inner_rows > 5_000_000:
            return {
                "ok": False,
                "error_code": "CARTESIAN_EXPLOSION_BLOCKED",
                "error": f"Join would produce ~{est_inner_rows:,} rows due to duplicate join keys (limit 5,000,000).",
            }, {}

    how = str(args.get("how") or "inner").strip().lower()
    suffix_left = str(args.get("suffix_left") if args.get("suffix_left") is not None else "_left")
    suffix_right = str(args.get("suffix_right") if args.get("suffix_right") is not None else "_right")

    try:
        if on_cols and resolved_left_keys == resolved_right_keys:
            merged_df = pd.merge(
                left_df,
                right_df,
                how=how,
                on=resolved_left_keys,
                suffixes=(suffix_left, suffix_right),
            )
        else:
            merged_df = pd.merge(
                left_df,
                right_df,
                how=how,
                left_on=resolved_left_keys,
                right_on=resolved_right_keys,
                suffixes=(suffix_left, suffix_right),
            )
    except Exception as exc:
        return {"ok": False, "error_code": "JOIN_FAILED", "error": f"Dataset join failed: {exc}"}, {}

    if merged_df.columns.duplicated().any():
        merged_df.columns = _dedupe_column_names(list(merged_df.columns))

    warnings_list: List[str] = []
    if len(merged_df) == 0:
        warnings_list.append("Join produced 0 rows (no matching key values under the selected join type).")
    elif (
        len(left_df) > 0
        and len(right_df) > 0
        and len(merged_df) > max(len(left_df), len(right_df)) * 2
        and len(merged_df) > len(left_df) + len(right_df)
    ):
        warnings_list.append(
            f"Many-to-many / cartesian expansion warning: merged output has {len(merged_df)} rows "
            f"(left={len(left_df)}, right={len(right_df)})."
        )

    out_name = str(args.get("output_name") or "").strip() or f"{left_name}_{how}_{right_name}"
    safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", out_name).strip("_")[:32] or "joined"
    new_ds_id = f"joined_{safe_slug}_{uuid.uuid4().hex[:6]}"
    df_hash = DatasetProfiler.compute_hash(merged_df, dataset_name=out_name)

    entry = DatasetEntry(
        dataset_id=new_ds_id,
        name=out_name,
        file_path="",
        format="memory",
        row_count=int(len(merged_df)),
        column_count=int(len(merged_df.columns)),
        knowledge_model={
            "columns": [str(c) for c in merged_df.columns],
            "row_count": int(len(merged_df)),
            "column_count": int(len(merged_df.columns)),
            "join_lineage": {
                "left_dataset_id": left_id,
                "right_dataset_id": raw_right_id,
                "how": how,
                "left_keys": resolved_left_keys,
                "right_keys": resolved_right_keys,
            },
        },
        loaded_at=datetime.now(timezone.utc).isoformat(),
        file_hash=df_hash,
        initial_df_hash=df_hash,
        is_mutated=False,
        is_source_native=False,
        source_storage="joined_dataset",
    )

    set_active = bool(args.get("set_active", True))
    prev_active = dataset_registry.get_active()
    dataset_registry.register(new_ds_id, entry)
    dataset_registry.register(new_ds_id, merged_df)

    if set_active:
        dataset_registry.set_active(new_ds_id)
        context["df"] = merged_df
        context["dataset_id"] = new_ds_id
        context["dataset_name"] = out_name
    elif prev_active is not None:
        dataset_registry.set_active(prev_active.dataset_id)
        try:
            from backend.sql_engine.relation_catalog import relation_catalog
            prev_df = dataset_registry.get_dataframe(prev_active.dataset_id)
            if prev_df is not None:
                relation_catalog.register_dataset(
                    dataset_id=prev_active.dataset_id,
                    name=prev_active.name,
                    df=prev_df,
                    is_active=True,
                )
            relation_catalog.register_dataset(
                dataset_id=new_ds_id,
                name=out_name,
                df=merged_df,
                is_active=False,
            )
        except Exception as rel_err:
            logger.warning("Failed restoring relation_catalog active dataset after join: %s", rel_err)

    try:
        from backend.core.run_events import dataset_version_manager
        dataset_version_manager.ensure_baseline(new_ds_id, merged_df, dataset_name=out_name)
    except Exception as ver_err:
        logger.warning("Failed initializing version baseline for joined dataset %s: %s", new_ds_id, ver_err)

    receipt_id = _record_mutation_provenance(
        dataset_id=new_ds_id,
        dataset_name=out_name,
        operation="JOIN_DATASETS",
        capability="DATASET_JOIN",
        columns=[str(c) for c in merged_df.columns],
        parameters={
            "left_dataset_id": left_id,
            "right_dataset_id": raw_right_id,
            "how": how,
            "left_keys": resolved_left_keys,
            "right_keys": resolved_right_keys,
            "set_active": set_active,
        },
        df_before=left_df,
        df_after=merged_df,
        finding=f"{how.upper()} joined '{left_name}' ({len(left_df)} rows) + '{right_name}' ({len(right_df)} rows) -> '{out_name}' ({len(merged_df)} rows, {len(merged_df.columns)} cols).",
    )

    obs: Dict[str, Any] = {
        "ok": True,
        "dataset_id": new_ds_id,
        "dataset_name": out_name,
        "left_dataset_id": left_id,
        "right_dataset_id": raw_right_id,
        "how": how,
        "left_keys": resolved_left_keys,
        "right_keys": resolved_right_keys,
        "set_active": set_active,
        "row_count": int(len(merged_df)),
        "column_count": int(len(merged_df.columns)),
        "columns": [str(c) for c in merged_df.columns],
        "sample_rows": _compact_records_for_llm(merged_df, 5),
        "receipt_id": receipt_id,
    }
    if warnings_list:
        obs["warnings"] = warnings_list

    artifacts: Dict[str, Any] = {
        "type": "dataset_join",
        "dataset_id": new_ds_id,
        "dataset_name": out_name,
        "table": _df_to_table_artifact(merged_df, 100),
        "receipt_id": receipt_id,
    }
    if set_active:
        artifacts["dataset_updated"] = True
        artifacts["updated_df"] = merged_df
    return obs, artifacts


def _handle_export_dataset(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent import tools as agent_tools
    from backend.agent.permissions import (
        AgentAction,
        PermissionDeniedError,
        enforce_operation_permission,
        revalidate_path_containment,
        workspace_registry,
    )
    from backend.agent.security import SecurityContainmentError

    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    raw_path = str(args["output_path"]).strip()
    if not raw_path:
        return {"ok": False, "error_code": "INVALID_PATH", "error": "output_path cannot be empty."}, {}

    ws = context.get("workspace_path") or workspace_registry.get_active_workspace()
    if not ws:
        return {"ok": False, "error_code": "NO_WORKSPACE", "error": "No authorized workspace is active."}, {}

    overwrite = bool(args.get("overwrite", False))
    try:
        target_path, canon_ws = agent_tools._resolve_workspace_scoped_path(raw_path, workspace_path=ws)
        agent_tools._assert_scoped_containment(target_path, canon_ws, raw_path)
        exists_target = bool(target_path and os.path.exists(target_path))

        approval_token = context.get("approval_token")
        if not approval_token:
            if not context.get("act_approved"):
                return {
                    "ok": False,
                    "error_code": "APPROVAL_REQUIRED",
                    "error": "Dataset export requires user approval.",
                }, {}
            approval_token = f"act_{secrets.token_urlsafe(16)}"
            workspace_registry.register_approval_token(approval_token)

        action = AgentAction.WRITE if (exists_target and overwrite) else AgentAction.CREATE
        decision = enforce_operation_permission(action, target_path=target_path, approval_token=approval_token)
        resolved_path = decision.resolved_path
        agent_tools._assert_scoped_containment(resolved_path, canon_ws, raw_path)
        revalidate_path_containment(resolved_path, workspace_registry.get_authorized_workspaces())
    except PermissionDeniedError as perm_err:
        return {"ok": False, "error_code": perm_err.code, "error": perm_err.message}, {}
    except SecurityContainmentError as sec_err:
        return {"ok": False, "error_code": sec_err.code, "error": sec_err.message}, {}

    if os.path.exists(resolved_path):
        if os.path.isdir(resolved_path):
            return {"ok": False, "error_code": "INVALID_PATH", "error": f"Target path '{raw_path}' is a directory."}, {}
        if not overwrite:
            return {
                "ok": False,
                "error_code": "FILE_EXISTS",
                "error": f"Target file '{resolved_path}' already exists. Set overwrite=True to replace.",
            }, {}

    req_fmt = str(args.get("format") or "auto").strip().lower()
    ext = os.path.splitext(resolved_path)[1].lower()
    ext_map = {
        ".csv": "csv",
        ".xlsx": "xlsx",
        ".parquet": "parquet",
        ".pq": "parquet",
        ".json": "json",
    }
    if req_fmt == "auto":
        fmt = ext_map.get(ext)
        if not fmt:
            return {
                "ok": False,
                "error_code": "UNSUPPORTED_FORMAT",
                "error": f"Cannot infer export format from extension '{ext}'. Specify format explicitly (csv, xlsx, parquet, json).",
            }, {}
    else:
        fmt = req_fmt

    parent_dir = os.path.dirname(resolved_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    tmp_path = os.path.join(parent_dir or ".", f".tmp_{uuid.uuid4().hex}.{fmt}")
    try:
        if fmt == "csv":
            df.to_csv(tmp_path, index=False, encoding="utf-8")
        elif fmt == "xlsx":
            df.to_excel(tmp_path, index=False, engine="openpyxl")
        elif fmt == "parquet":
            df.to_parquet(tmp_path, index=False)
        elif fmt == "json":
            df.to_json(tmp_path, orient="records", date_format="iso", indent=2)
        else:
            return {"ok": False, "error_code": "UNSUPPORTED_FORMAT", "error": f"Unsupported format '{fmt}'."}, {}

        os.replace(tmp_path, resolved_path)
    except Exception as exc:
        return {"ok": False, "error_code": "EXPORT_FAILED", "error": f"Failed exporting dataset as {fmt}: {exc}"}, {}
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    sha256_hash = hashlib.sha256()
    size_bytes = 0
    with open(resolved_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            size_bytes += len(chunk)
            sha256_hash.update(chunk)
    sha256_hex = sha256_hash.hexdigest()

    receipt_id = _record_mutation_provenance(
        dataset_id=ds_id or "active_dataset",
        dataset_name=ds_name,
        operation="EXPORT_DATASET",
        capability="DATASET_EXPORT",
        columns=[str(c) for c in df.columns],
        parameters={
            "path": resolved_path,
            "format": fmt,
            "overwrite": overwrite,
            "sha256": sha256_hex,
            "size_bytes": size_bytes,
        },
        df_before=df,
        df_after=df,
        finding=f"Exported '{ds_name}' ({len(df)} rows, {len(df.columns)} cols) as {fmt.upper()} to {os.path.basename(resolved_path)}.",
    )

    return {
        "ok": True,
        "path": resolved_path,
        "format": fmt,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "sha256": sha256_hex,
        "size_bytes": int(size_bytes),
        "receipt_id": receipt_id,
    }, {
        "type": "dataset_export",
        "path": resolved_path,
        "format": fmt,
        "sha256": sha256_hex,
        "size_bytes": int(size_bytes),
        "receipt_id": receipt_id,
    }


def _handle_pivot_table(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}
    if df.empty:
        return {"ok": False, "error_code": "EMPTY_DATASET", "error": "Active dataset has 0 rows."}, {}

    raw_index = _normalize_col_arg_list(args.get("index"))
    if not raw_index:
        return {"ok": False, "error_code": "INDEX_COLUMNS_REQUIRED", "error": "At least one 'index' column is required."}, {}
    raw_cols = _normalize_col_arg_list(args.get("columns"))
    raw_values = str(args["values"]).strip() if args.get("values") not in (None, "") else None

    col_map, col_err = _resolve_columns_exist(df, raw_index + raw_cols + ([raw_values] if raw_values else []))
    if col_err:
        return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}

    idx_cols = [col_map[c] for c in raw_index]
    col_dims = [col_map[c] for c in raw_cols]
    val_col = col_map[raw_values] if raw_values else None

    if set(idx_cols) & set(col_dims):
        return {
            "ok": False,
            "error_code": "INVALID_PIVOT_SPEC",
            "error": "Pivot 'index' and 'columns' cannot share the same column.",
        }, {}
    if val_col and (val_col in idx_cols or val_col in col_dims):
        return {
            "ok": False,
            "error_code": "INVALID_PIVOT_SPEC",
            "error": "'values' column cannot also appear in 'index' or 'columns'.",
        }, {}

    aggfunc = str(args.get("aggfunc") or "sum").strip().lower()
    include_totals = bool(args.get("include_totals", True))
    fill_value = args.get("fill_value", 0.0)
    max_rows = int(args.get("max_rows", 50))

    if val_col is None:
        if aggfunc in ("mean", "min", "max", "median"):
            return {
                "ok": False,
                "error_code": "VALUES_COLUMN_REQUIRED",
                "error": f"Numeric 'values' column is required for aggfunc='{aggfunc}'. Omit 'values' only for record-count cross-tabs.",
            }, {}
        eff_agg = "count"
    else:
        if aggfunc != "count" and (
            not pd.api.types.is_numeric_dtype(df[val_col]) or pd.api.types.is_bool_dtype(df[val_col])
        ):
            return {
                "ok": False,
                "error_code": "NON_NUMERIC_VALUES_COLUMN",
                "error": f"Column '{val_col}' must be numeric for aggfunc='{aggfunc}'.",
            }, {}
        eff_agg = aggfunc

    if col_dims:
        try:
            n_col_combos = int(df[col_dims].drop_duplicates().shape[0])
        except Exception:
            n_col_combos = 0
        if n_col_combos > 250:
            return {
                "ok": False,
                "error_code": "PIVOT_TOO_WIDE",
                "error": f"Pivot columns would generate {n_col_combos} columns (limit 250). Filter or choose coarser column dimensions.",
            }, {}

    work_cols = list(dict.fromkeys(idx_cols + col_dims + ([val_col] if val_col else [])))
    work_df = df[work_cols].copy()
    for dcol in idx_cols + col_dims:
        if isinstance(work_df[dcol].dtype, pd.CategoricalDtype):
            work_df[dcol] = work_df[dcol].astype(object)
        work_df[dcol] = work_df[dcol].where(work_df[dcol].notna(), "(Missing)")

    target_val = val_col
    if target_val is None:
        target_val = "_count"
        while target_val in work_df.columns:
            target_val += "_"
        work_df[target_val] = 1
        pd_agg = "sum"
    else:
        pd_agg = eff_agg

    margins_name = "Total"
    if include_totals:
        existing_vals = {str(v) for c in (idx_cols + col_dims) for v in work_df[c].unique()}
        if margins_name in existing_vals:
            margins_name = "Grand Total"

    try:
        piv = pd.pivot_table(
            work_df,
            index=idx_cols,
            columns=col_dims if col_dims else None,
            values=target_val,
            aggfunc=pd_agg,
            fill_value=fill_value,
            margins=include_totals,
            margins_name=margins_name,
        )
    except Exception as exc:
        return {"ok": False, "error_code": "PIVOT_FAILED", "error": f"Pivot computation failed: {exc}"}, {}

    if isinstance(piv, pd.Series):
        piv = piv.to_frame(name=val_col or "count")

    if isinstance(piv.columns, pd.MultiIndex):
        piv.columns = [
            " | ".join(str(p) for p in col if str(p) != "").strip() or f"col_{i}"
            for i, col in enumerate(piv.columns.to_flat_index())
        ]
    else:
        if val_col is None and not col_dims:
            piv.columns = ["count" if str(c) == target_val else str(c) for c in piv.columns]
        else:
            piv.columns = [str(c) for c in piv.columns]

    piv_df = piv.reset_index()
    if piv_df.columns.duplicated().any():
        piv_df.columns = _dedupe_column_names(list(piv_df.columns))

    total_rows = int(len(piv_df))
    if total_rows > max_rows:
        if include_totals and total_rows >= 2 and max_rows >= 2:
            out_df = pd.concat([piv_df.iloc[: max_rows - 1], piv_df.iloc[-1:]], ignore_index=True)
        else:
            out_df = piv_df.head(max_rows)
    else:
        out_df = piv_df

    return {
        "ok": True,
        "index": idx_cols,
        "columns_axis": col_dims,
        "values": val_col,
        "aggfunc": eff_agg,
        "include_totals": include_totals,
        "columns": [str(c) for c in out_df.columns],
        "row_count": total_rows,
        "returned_rows": int(len(out_df)),
        "truncated": total_rows > max_rows,
        "sample_rows": _compact_records_for_llm(out_df, max_rows=min(max_rows, 25)),
    }, {
        "type": "pivot_table",
        "table": _df_to_table_artifact(out_df, max_ui_rows=200),
    }


_MODEL_META_CACHE: Dict[str, Tuple[float, Optional[str], str]] = {}


def _resolve_latest_model_id(ml_engine: Any, ds_id: Optional[str], context: Dict[str, Any]) -> Optional[str]:
    list_fn = getattr(ml_engine, "list_models", None)
    cls_list_fn = getattr(type(ml_engine), "list_models", None)
    is_patched = (list_fn is None) or (getattr(list_fn, "__func__", None) is not cls_list_fn)
    models_dir = getattr(ml_engine, "models_dir", None)

    if is_patched or not models_dir or not os.path.isdir(models_dir):
        if callable(list_fn):
            models = list_fn(dataset_id=ds_id) if ds_id else []
            if not models:
                models = list_fn()
            if models:
                return str(models[0].get("model_id") or "") or None
        return None

    with os.scandir(models_dir) as it:
        entries = [(e.stat().st_mtime, e.path) for e in it if e.is_file() and e.name.endswith(".joblib")]
    if not entries:
        return None
    if len(entries) <= 25 and callable(list_fn):
        models = list_fn(dataset_id=ds_id) if ds_id else []
        if not models:
            models = list_fn()
        if models:
            return str(models[0].get("model_id") or "") or None

    entries.sort(key=lambda item: item[0], reverse=True)
    ctx_mid = str(context.get("last_model_id") or "").strip()
    ctx_mds = context.get("last_model_dataset_id")
    if ctx_mid and (ds_id is None or ctx_mds == ds_id) and os.path.isfile(os.path.join(models_dir, f"{ctx_mid}.joblib")):
        return ctx_mid

    import joblib

    newest_overall: Optional[str] = None
    for idx, (mtime, fpath) in enumerate(entries):
        cached = _MODEL_META_CACHE.get(fpath)
        if cached and cached[0] == mtime:
            m_ds_id, m_id = cached[1], cached[2]
        else:
            if idx >= 40 and newest_overall is not None:
                break
            try:
                loaded = joblib.load(fpath)
                meta = loaded.get("metadata", {}) if isinstance(loaded, dict) else {}
                m_ds_id = meta.get("dataset_id")
                m_id = str(meta.get("model_id") or "")
                if m_id:
                    _MODEL_META_CACHE[fpath] = (mtime, m_ds_id, m_id)
            except Exception:
                continue
        if not m_id:
            continue
        if newest_overall is None:
            newest_overall = m_id
        if ds_id is None or m_ds_id == ds_id:
            return m_id
    return newest_overall


def _handle_predict_with_model(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.dataset_engine.ml_engine import ml_engine

    ds_id, df, ds_name = _get_active_context_df(context)
    rows = args.get("rows")
    save_to_active = bool(args.get("save_to_active_dataset", False))
    output_col = str(args.get("output_column") or "prediction").strip() or "prediction"
    max_preview = int(args.get("max_preview_rows", 25))

    if rows is not None:
        if len(rows) == 0:
            return {"ok": False, "error_code": "INVALID_INPUT_DATA", "error": "'rows' cannot be an empty list; omit 'rows' to score the active dataset."}, {}
        if save_to_active:
            return {
                "ok": False,
                "error_code": "INVALID_ARGUMENTS",
                "error": "save_to_active_dataset=True is only supported when scoring the active dataset (omit 'rows').",
            }, {}
        raw_preview_source = pd.DataFrame(rows)
        score_input = raw_preview_source.copy()
    else:
        if df is None:
            return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded and no 'rows' were provided."}, {}
        if df.empty:
            return {"ok": False, "error_code": "EMPTY_DATASET", "error": "Active dataset has 0 rows to score."}, {}
        raw_preview_source = df
        score_input = df.copy()

    # Align datetime64 feature columns with the ISO string formatting used during train_automl
    for col in score_input.columns:
        if pd.api.types.is_datetime64_any_dtype(score_input[col]):
            score_input[col] = score_input[col].dt.strftime("%Y-%m-%d %H:%M:%S").where(score_input[col].notna(), None)

    model_id = str(args.get("model_id") or "").strip() or None
    if model_id is None:
        model_id = _resolve_latest_model_id(ml_engine, ds_id, context)
        if not model_id:
            return {
                "ok": False,
                "error_code": "MODEL_NOT_FOUND",
                "error": "No trained models found. Train a supervised model first using train_automl.",
            }, {}

    try:
        trace_event("tool.delegate", tool="predict_with_model", backend=format_target(ml_engine.predict_with_model))
        res = ml_engine.predict_with_model(model_id=model_id, input_data=score_input)
    except ValueError as exc:
        msg = str(exc)
        err_code = "ML_PREDICT_FAILED"
        for prefix in ("MODEL_NOT_FOUND", "MODEL_SCHEMA_MISMATCH", "INVALID_INPUT_DATA"):
            if msg.startswith(prefix):
                err_code = prefix
                break
        return {"ok": False, "error_code": err_code, "error": msg}, {}
    except Exception as exc:
        return {"ok": False, "error_code": "ML_PREDICT_FAILED", "error": str(exc)}, {}

    preds = res.get("predictions") or []
    task = res.get("task")
    if task == "classification":
        vc = pd.Series(preds).value_counts(dropna=False)
        pred_summary: Dict[str, Any] = {
            "type": "classification_counts",
            "class_counts": {str(k): int(v) for k, v in vc.items()},
        }
    else:
        num_preds = pd.to_numeric(pd.Series(preds), errors="coerce").dropna()
        pred_summary = {
            "type": "regression_stats",
            "count": int(len(num_preds)),
            "min": float(num_preds.min()) if not num_preds.empty else None,
            "max": float(num_preds.max()) if not num_preds.empty else None,
            "mean": float(num_preds.mean()) if not num_preds.empty else None,
            "median": float(num_preds.median()) if not num_preds.empty else None,
            "std": float(num_preds.std()) if len(num_preds) > 1 else 0.0,
        }

    preview_df = raw_preview_source.head(max_preview).copy()
    preview_df[output_col] = preds[: len(preview_df)]

    receipt_id: Optional[str] = None
    artifacts: Dict[str, Any] = {
        "type": "ml_prediction",
        "table": _df_to_table_artifact(preview_df, max_ui_rows=200),
    }
    if save_to_active and df is not None:
        new_df = df.copy()
        new_df[output_col] = preds
        receipt_id = _apply_mutated_df(
            context=context,
            ds_id=ds_id,
            ds_name=ds_name,
            df_before=df,
            df_after=new_df,
            operation="PREDICT_WITH_MODEL",
            capability="ML_INFERENCE",
            columns=[output_col],
            parameters={"model_id": model_id, "output_column": output_col, "prediction_count": len(preds)},
            finding=f"Scored {len(preds)} rows with model '{model_id}' ({res.get('algorithm')}) and saved column '{output_col}'.",
            code="",
        )
        artifacts["dataset_updated"] = True
        artifacts["updated_df"] = new_df
        artifacts["receipt_id"] = receipt_id

    obs: Dict[str, Any] = {
        "ok": True,
        "model_id": model_id,
        "target": res.get("target"),
        "task": task,
        "algorithm": res.get("algorithm"),
        "prediction_count": int(res.get("prediction_count", len(preds))),
        "output_column": output_col,
        "saved_to_active_dataset": save_to_active,
        "prediction_summary": pred_summary,
        "sample_rows": _compact_records_for_llm(preview_df, max_rows=max_preview),
    }
    if receipt_id is not None:
        obs["receipt_id"] = receipt_id
    return obs, artifacts


def _chart_histogram(df: pd.DataFrame, col: Optional[str], title: Optional[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    target_col = col
    if target_col is None:
        num_cols = [
            str(c) for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
        if not num_cols:
            return {"ok": False, "error_code": "CHART_INVALID", "error": "Histogram requires at least one numeric column.", "columns": list(df.columns)}, {}
        target_col = num_cols[0]
    elif not pd.api.types.is_numeric_dtype(df[target_col]) or pd.api.types.is_bool_dtype(df[target_col]):
        return {"ok": False, "error_code": "CHART_INVALID", "error": f"Histogram column '{target_col}' must be numeric.", "columns": list(df.columns)}, {}

    vals = pd.to_numeric(df[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return {"ok": False, "error_code": "CHART_INVALID", "error": f"Column '{target_col}' has no finite numeric values.", "columns": list(df.columns)}, {}

    vmin, vmax = float(vals.min()), float(vals.max())
    span = vmax - vmin
    n_bins = 1 if span == 0.0 else min(20, max(5, int(np.ceil(np.log2(len(vals)) + 1))))
    counts, edges = np.histogram(vals, bins=n_bins)

    def _fmt_edge(v: float) -> str:
        if span == 0.0 or (0 < abs(span) < 1.0) or abs(v) >= 10000:
            return f"{v:.4g}"
        return f"{v:.2f}"

    rows: List[Dict[str, Any]] = []
    for i, cnt in enumerate(counts):
        lbl = f"{_fmt_edge(float(edges[i]))}–{_fmt_edge(float(edges[i + 1]))}"
        rows.append({
            "bin": lbl,
            "bin_start": float(edges[i]),
            "bin_end": float(edges[i + 1]),
            "count": int(cnt),
            "pct": round(float(cnt) * 100.0 / len(vals), 2),
        })
    hist_df = pd.DataFrame(rows)
    chart_title = title or f"Distribution of {target_col}"
    from backend.core.display_bundle import build_echarts_option_from_chart
    echarts_option = build_echarts_option_from_chart(
        "histogram",
        title=chart_title,
        x_label=target_col,
        y_label="Count",
        x_values=[r["bin"] for r in rows],
        series=[{"name": "count", "data": [r["count"] for r in rows]}],
    )
    plotly_spec = {
        "data": [{
            "type": "bar",
            "name": "count",
            "x": [r["bin"] for r in rows],
            "y": [r["count"] for r in rows],
            "marker": {"color": "#38bdf8"},
        }],
        "layout": {
            "title": chart_title,
            "xaxis": {"title": target_col},
            "yaxis": {"title": "Count"},
        },
    }
    return {
        "ok": True,
        "chart_type": "histogram",
        "title": chart_title,
        "x_field": target_col,
        "y_field": "count",
        "bins": int(len(counts)),
        "points_count": int(len(vals)),
        "sample_rows": rows[:12],
    }, {
        "type": "chart",
        "plotly_spec": plotly_spec,
        "echarts_option": echarts_option,
        "table": _df_to_table_artifact(hist_df, max_ui_rows=200),
    }


def _chart_box(df: pd.DataFrame, x_col: Optional[str], y_col: Optional[str], title: Optional[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from matplotlib.figure import Figure

    if x_col is not None and y_col is not None and x_col == y_col:
        return {"ok": False, "error_code": "CHART_INVALID", "error": "x_field and y_field must be distinct columns.", "columns": list(df.columns)}, {}

    groups: List[Tuple[str, np.ndarray]] = []
    if x_col is not None and y_col is not None:
        if not pd.api.types.is_numeric_dtype(df[y_col]) or pd.api.types.is_bool_dtype(df[y_col]):
            return {"ok": False, "error_code": "CHART_INVALID", "error": f"Boxplot metric column '{y_col}' must be numeric.", "columns": list(df.columns)}, {}
        work = df[[x_col, y_col]].copy()
        work[x_col] = work[x_col].fillna("(Missing)").astype(str)
        work[y_col] = pd.to_numeric(work[y_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        work = work.dropna(subset=[y_col])
        top_cats = work[x_col].value_counts().head(15).index.tolist()
        for cat in top_cats:
            arr = work.loc[work[x_col] == cat, y_col].to_numpy(dtype=float)
            if len(arr) > 0:
                groups.append((str(cat), arr))
        metric_label = y_col
        dim_label = x_col
    else:
        single_col = y_col or x_col
        if single_col is not None:
            if not pd.api.types.is_numeric_dtype(df[single_col]) or pd.api.types.is_bool_dtype(df[single_col]):
                return {"ok": False, "error_code": "CHART_INVALID", "error": f"Boxplot column '{single_col}' must be numeric.", "columns": list(df.columns)}, {}
            arr = pd.to_numeric(df[single_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
            if len(arr) > 0:
                groups.append((single_col, arr))
            metric_label = single_col
            dim_label = single_col
        else:
            num_cols = [
                str(c) for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            ][:8]
            for nc in num_cols:
                arr = pd.to_numeric(df[nc], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
                if len(arr) > 0:
                    groups.append((nc, arr))
            metric_label = "value"
            dim_label = "columns"

    if not groups:
        return {"ok": False, "error_code": "CHART_INVALID", "error": "No finite numeric data available for boxplot.", "columns": list(df.columns)}, {}

    summary_rows: List[Dict[str, Any]] = []
    for gname, arr in groups:
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        summary_rows.append({
            "group": gname,
            "count": int(len(arr)),
            "min": round(float(np.min(arr)), 4),
            "q1": round(float(q1), 4),
            "median": round(float(med), 4),
            "q3": round(float(q3), 4),
            "max": round(float(np.max(arr)), 4),
        })
    summary_df = pd.DataFrame(summary_rows)
    chart_title = title or (f"{y_col} Distribution by {x_col}" if (x_col and y_col) else f"Boxplot: {metric_label}")

    fig = Figure(figsize=(8.5, 4.6), facecolor="#090d16", constrained_layout=True)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#0f172a")
    bp = ax.boxplot(
        [g[1] for g in groups],
        tick_labels=[g[0] for g in groups],
        patch_artist=True,
        boxprops={"facecolor": "#1e3a5f", "edgecolor": "#38bdf8", "linewidth": 1.4},
        medianprops={"color": "#f59e0b", "linewidth": 2.0},
        whiskerprops={"color": "#94a3b8", "linewidth": 1.2},
        capprops={"color": "#94a3b8", "linewidth": 1.2},
        flierprops={"marker": "o", "markerfacecolor": "#38bdf8", "markeredgecolor": "#38bdf8", "markersize": 3.5, "alpha": 0.7},
    )
    _ = bp
    ax.set_title(chart_title, color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel(metric_label, color="#cbd5e1", fontsize=9)
    if x_col and y_col:
        ax.set_xlabel(x_col, color="#cbd5e1", fontsize=9)
    ax.grid(True, axis="y", color="#1e293b", linestyle="--", alpha=0.7)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    if len(groups) > 4 or any(len(g[0]) > 10 for g in groups):
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(25)
            lbl.set_ha("right")
    img_b64 = _render_matplotlib_png(fig)
    from backend.core.display_bundle import build_echarts_option_from_chart
    echarts_option = build_echarts_option_from_chart(
        "boxplot",
        title=chart_title,
        x_label=dim_label,
        y_label=metric_label,
        x_values=[r["group"] for r in summary_rows],
        rows=summary_rows,
    )

    return {
        "ok": True,
        "chart_type": "box",
        "title": chart_title,
        "x_field": dim_label,
        "y_field": metric_label,
        "groups_count": int(len(summary_rows)),
        "points_count": int(sum(r["count"] for r in summary_rows)),
        "sample_rows": summary_rows[:12],
    }, {
        "type": "chart",
        "plot_image": img_b64,
        "echarts_option": echarts_option,
        "table": _df_to_table_artifact(summary_df, max_ui_rows=200),
    }


def _chart_heatmap(df: pd.DataFrame, x_col: Optional[str], y_col: Optional[str], title: Optional[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from matplotlib.figure import Figure

    if (x_col is None) != (y_col is None):
        return {
            "ok": False,
            "error_code": "CHART_INVALID",
            "error": "Heatmap requires either both x_field and y_field (2D matrix) or neither (correlation matrix across numeric columns).",
            "columns": list(df.columns),
        }, {}

    is_corr = x_col is None and y_col is None
    if is_corr:
        num_cols = [
            str(c) for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and int(df[c].notna().sum()) >= 2
        ][:14]
        if len(num_cols) < 2:
            return {"ok": False, "error_code": "CHART_INVALID", "error": "Correlation heatmap requires at least 2 numeric columns.", "columns": list(df.columns)}, {}
        matrix_df = df[num_cols].corr().round(3).fillna(0.0)
        cmap = "RdBu_r"
        vmin, vmax = -1.0, 1.0
        chart_title = title or "Correlation Matrix Heatmap"
        row_label_col = "feature"
    else:
        if x_col == y_col:
            return {"ok": False, "error_code": "CHART_INVALID", "error": "x_field and y_field must be distinct columns.", "columns": list(df.columns)}, {}

        def _prep_dim(series: pd.Series) -> pd.Series:
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series) and int(series.nunique(dropna=True)) > 12:
                num_s = pd.to_numeric(series, errors="coerce")
                try:
                    binned = pd.cut(num_s, bins=8, duplicates="drop").astype(str)
                    return binned.where(num_s.notna(), "(Missing)")
                except Exception:
                    pass
            cleaned = series.fillna("(Missing)").astype(str)
            top_vals = cleaned.value_counts().head(12).index
            return cleaned.where(cleaned.isin(top_vals), "Other")

        x_dim = _prep_dim(df[x_col])
        y_dim = _prep_dim(df[y_col])
        matrix_df = pd.crosstab(y_dim, x_dim)
        if matrix_df.empty:
            return {"ok": False, "error_code": "CHART_INVALID", "error": "No data available to construct 2D heatmap.", "columns": list(df.columns)}, {}
        cmap = "YlGnBu"
        vmin = 0.0
        vmax = float(matrix_df.to_numpy().max()) or 1.0
        chart_title = title or f"{y_col} vs {x_col} Heatmap"
        row_label_col = str(y_col)

    arr = matrix_df.to_numpy(dtype=float)
    n_rows, n_cols = arr.shape
    fig_w = min(13.0, max(6.5, 1.2 + n_cols * 0.65))
    fig_h = min(10.0, max(4.5, 1.2 + n_rows * 0.55))
    fig = Figure(figsize=(fig_w, fig_h), facecolor="#090d16", constrained_layout=True)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#0f172a")
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#94a3b8", labelsize=8)
    cbar.outline.set_edgecolor("#334155")

    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
    ax.set_xticklabels([str(c)[:18] for c in matrix_df.columns], color="#cbd5e1", fontsize=8, rotation=35, ha="right")
    ax.set_yticklabels([str(r)[:18] for r in matrix_df.index], color="#cbd5e1", fontsize=8)
    ax.set_title(chart_title, color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    if not is_corr:
        ax.set_xlabel(str(x_col), color="#cbd5e1", fontsize=9)
        ax.set_ylabel(str(y_col), color="#cbd5e1", fontsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    if n_rows * n_cols <= 196:
        mid = (vmin + vmax) / 2.0
        for i in range(n_rows):
            for j in range(n_cols):
                val = arr[i, j]
                txt = f"{val:.2f}" if is_corr else f"{int(round(val))}"
                if is_corr:
                    txt_color = "#ffffff" if abs(val) > 0.45 else "#0f172a"
                else:
                    txt_color = "#0f172a" if val > mid else "#f8fafc"
                ax.text(j, i, txt, ha="center", va="center", color=txt_color, fontsize=7.5, fontweight="bold")

    img_b64 = _render_matplotlib_png(fig)
    from backend.core.display_bundle import build_echarts_option_from_chart
    echarts_option = build_echarts_option_from_chart(
        "heatmap",
        title=chart_title,
        x_label=x_col or "features",
        y_label=y_col or "features",
        matrix={
            "x_labels": [str(c) for c in matrix_df.columns],
            "y_labels": [str(r) for r in matrix_df.index],
            "values": arr.tolist(),
            "vmin": vmin,
            "vmax": vmax,
            "is_corr": is_corr,
        },
    )
    table_df = matrix_df.copy()
    table_df.index = [str(idx) for idx in table_df.index]
    table_df = table_df.reset_index().rename(columns={"index": row_label_col})
    if table_df.columns.duplicated().any():
        table_df.columns = _dedupe_column_names(list(table_df.columns))

    return {
        "ok": True,
        "chart_type": "heatmap",
        "title": chart_title,
        "x_field": x_col or "features",
        "y_field": y_col or "features",
        "shape": [int(n_rows), int(n_cols)],
        "points_count": int(n_rows * n_cols),
        "sample_rows": _compact_records_for_llm(table_df, 12),
    }, {
        "type": "chart",
        "plot_image": img_b64,
        "echarts_option": echarts_option,
        "table": _df_to_table_artifact(table_df, max_ui_rows=200),
    }


def _chart_pie(
    df: pd.DataFrame,
    x_col: Optional[str],
    y_col: Optional[str],
    aggregation: Optional[str],
    title: Optional[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from matplotlib.figure import Figure

    cat_col = x_col or y_col
    if cat_col is None:
        return {"ok": False, "error_code": "CHART_INVALID", "error": "Pie chart requires x_field category column.", "columns": list(df.columns)}, {}
    if x_col is not None and y_col is not None and x_col == y_col:
        return {"ok": False, "error_code": "CHART_INVALID", "error": "x_field and y_field must be distinct columns.", "columns": list(df.columns)}, {}

    work = df.copy()
    work[cat_col] = work[cat_col].fillna("(Missing)").astype(str)
    req_agg = str(aggregation or "").strip().lower()

    if y_col is None or x_col is None or req_agg == "count":
        grouped = work.groupby(cat_col, dropna=False).size().reset_index(name="count")
        val_col = "count"
        eff_agg = "count"
    else:
        if not pd.api.types.is_numeric_dtype(work[y_col]) or pd.api.types.is_bool_dtype(work[y_col]):
            return {"ok": False, "error_code": "CHART_INVALID", "error": f"Pie metric column '{y_col}' must be numeric.", "columns": list(df.columns)}, {}
        eff_agg = "sum" if req_agg in ("", "raw") else req_agg
        grouped = work.groupby(cat_col, dropna=False)[y_col].agg(eff_agg).reset_index()
        val_col = y_col

    grouped[val_col] = pd.to_numeric(grouped[val_col], errors="coerce")
    grouped = grouped.dropna(subset=[val_col])
    if grouped.empty:
        return {"ok": False, "error_code": "CHART_INVALID", "error": "No valid data points for pie chart.", "columns": list(df.columns)}, {}
    if (grouped[val_col] < 0).any():
        return {"ok": False, "error_code": "CHART_INVALID", "error": "Pie chart cannot represent negative values; use a bar chart instead.", "columns": list(df.columns)}, {}

    grouped = grouped.sort_values(by=val_col, ascending=False).reset_index(drop=True)
    if len(grouped) > 8:
        if eff_agg in ("sum", "count"):
            top = grouped.iloc[:7].copy()
            other_val = float(grouped.iloc[7:][val_col].sum())
            grouped = pd.concat([top, pd.DataFrame([{cat_col: "Other", val_col: other_val}])], ignore_index=True)
        else:
            grouped = grouped.iloc[:8].copy()

    total_val = float(grouped[val_col].sum())
    if total_val <= 0.0:
        return {"ok": False, "error_code": "CHART_INVALID", "error": "Total value must be positive to compute percentage shares.", "columns": list(df.columns)}, {}

    grouped["share_pct"] = (grouped[val_col].astype(float) / total_val * 100.0).round(2)
    chart_title = title or (f"{val_col} Share by {cat_col}" if val_col != "count" else f"Share by {cat_col}")

    palette = ["#38bdf8", "#10b981", "#f59e0b", "#a855f7", "#ec4899", "#6366f1", "#06b6d4", "#f97316"]
    colors = [palette[i % len(palette)] for i in range(len(grouped))]
    vals = [float(v) for v in grouped[val_col].tolist()]
    labels = [str(v) for v in grouped[cat_col].tolist()]
    pcts = [float(v) for v in grouped["share_pct"].tolist()]

    fig = Figure(figsize=(8.2, 4.6), facecolor="#090d16", constrained_layout=True)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#090d16")
    wedges, _, autotexts = ax.pie(
        vals,
        labels=None,
        autopct=lambda p: f"{p:.1f}%" if p >= 3.5 else "",
        pctdistance=0.77,
        startangle=90,
        colors=colors,
        wedgeprops={"width": 0.44, "edgecolor": "#090d16", "linewidth": 2.0},
    )
    for at in autotexts:
        at.set_color("#f8fafc")
        at.set_fontsize(8)
        at.set_fontweight("bold")
    total_str = f"{int(round(total_val)):,}" if abs(total_val - round(total_val)) < 1e-6 else f"{total_val:,.2f}"
    ax.text(0, 0, f"Total\n{total_str}", ha="center", va="center", color="#cbd5e1", fontsize=9, fontweight="bold")
    legend_labels = [f"{lbl[:20]} ({pct:.1f}%)" for lbl, pct in zip(labels, pcts)]
    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=8,
    )
    ax.set_title(chart_title, color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    img_b64 = _render_matplotlib_png(fig)

    from backend.core.display_bundle import build_echarts_option_from_chart
    echarts_option = build_echarts_option_from_chart(
        "pie",
        title=chart_title,
        x_label=cat_col,
        y_label=val_col,
        labels=labels,
        values=vals,
    )

    plotly_spec = {
        "data": [{
            "type": "bar",
            "name": val_col,
            "x": labels,
            "y": vals,
            "marker": {"color": "#38bdf8"},
        }],
        "layout": {
            "title": chart_title,
            "xaxis": {"title": cat_col},
            "yaxis": {"title": val_col},
        },
    }

    return {
        "ok": True,
        "chart_type": "pie",
        "title": chart_title,
        "x_field": cat_col,
        "y_field": val_col,
        "points_count": int(len(grouped)),
        "sample_rows": _compact_records_for_llm(grouped, 15),
    }, {
        "type": "chart",
        "plot_image": img_b64,
        "plotly_spec": plotly_spec,
        "echarts_option": echarts_option,
        "table": _df_to_table_artifact(grouped, max_ui_rows=200),
    }


def _handle_generate_chart(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    raw_x = args.get("x_field")
    raw_y = args.get("y_field")
    col_map, col_err = _resolve_columns_exist(df, [raw_x, raw_y])
    if col_err:
        return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}

    resolved_x = col_map[str(raw_x)] if raw_x is not None else None
    resolved_y = col_map[str(raw_y)] if raw_y is not None else None

    raw_ct = args.get("chart_type")
    norm_ct: Optional[str] = None
    if raw_ct is not None and str(raw_ct).strip():
        norm_ct = str(raw_ct).strip().lower()

    if norm_ct == "histogram":
        if df.empty:
            return {"ok": False, "error_code": "CHART_INVALID", "error": "Active dataset is empty.", "columns": list(df.columns)}, {}
        return _chart_histogram(df, resolved_x or resolved_y, args.get("title"))
    if norm_ct == "box":
        if df.empty:
            return {"ok": False, "error_code": "CHART_INVALID", "error": "Active dataset is empty.", "columns": list(df.columns)}, {}
        return _chart_box(df, resolved_x, resolved_y, args.get("title"))
    if norm_ct == "heatmap":
        if df.empty:
            return {"ok": False, "error_code": "CHART_INVALID", "error": "Active dataset is empty.", "columns": list(df.columns)}, {}
        return _chart_heatmap(df, resolved_x, resolved_y, args.get("title"))
    if norm_ct == "pie":
        if df.empty:
            return {"ok": False, "error_code": "CHART_INVALID", "error": "Active dataset is empty.", "columns": list(df.columns)}, {}
        return _chart_pie(df, resolved_x, resolved_y, args.get("aggregation"), args.get("title"))

    from backend.agent.planner import PlannerError
    from backend.agent.visualization import build_visualization_spec, StructuredVisualizationIntent, ChartType

    chart_df = df
    req_agg = args.get("aggregation")
    vis_intent = None

    if resolved_x is not None and resolved_y is None and req_agg == "count":
        chart_df = df.groupby(resolved_x, dropna=False).size().reset_index(name="count")
        resolved_y = "count"
        req_agg = "raw"
        if norm_ct is None:
            norm_ct = "bar"

    if resolved_x is not None and resolved_y is not None:
        if norm_ct is None:
            x_is_num = pd.api.types.is_numeric_dtype(chart_df[resolved_x]) and not pd.api.types.is_bool_dtype(chart_df[resolved_x])
            y_is_num = pd.api.types.is_numeric_dtype(chart_df[resolved_y]) and not pd.api.types.is_bool_dtype(chart_df[resolved_y])
            x_is_dt = pd.api.types.is_datetime64_any_dtype(chart_df[resolved_x]) or (
                _infer_unambiguous_datetime_format(chart_df[resolved_x]) is not None
            )
            if x_is_dt:
                norm_ct = "line"
            elif x_is_num and y_is_num and req_agg in (None, "raw"):
                norm_ct = "scatter"
            else:
                norm_ct = "bar"

        try:
            ct_enum = ChartType(norm_ct)
        except ValueError as exc:
            return {
                "ok": False,
                "error_code": "INVALID_CHART_TYPE",
                "error": f"Unsupported chart_type '{raw_ct}': {exc}",
            }, {}

        eff_agg = req_agg or "raw"
        if (
            ct_enum == ChartType.BAR
            and eff_agg in ("count", "min", "max")
            and resolved_x != resolved_y
            and (eff_agg == "count" or pd.api.types.is_numeric_dtype(chart_df[resolved_y]))
        ):
            chart_df = chart_df.groupby(resolved_x, dropna=False)[resolved_y].agg(eff_agg).reset_index()
            eff_agg = "raw"

        vis_intent = StructuredVisualizationIntent(
            has_visual_intent=True,
            chart_type=ct_enum,
            x_field=resolved_x,
            y_field=resolved_y,
            aggregation=eff_agg,
            title=args.get("title") or args["query"],
        )

    try:
        spec = build_visualization_spec(
            query=args["query"],
            df=chart_df,
            source_dataset=ds_name,
            dataset_id=ds_id,
            visualization_intent=vis_intent,
        )
    except PlannerError as exc:
        return {"ok": False, "error_code": exc.code or "CHART_INVALID", "error": exc.message, "columns": list(df.columns)}, {}
    except Exception as exc:
        return {"ok": False, "error_code": "CHART_INVALID", "error": str(exc), "columns": list(df.columns)}, {}

    if spec is None or not spec.is_valid:
        errs = spec.validation_errors if spec else ["No visual specification could be derived."]
        return {"ok": False, "error_code": "CHART_INVALID", "error": "; ".join(errs), "columns": list(df.columns)}, {}

    from backend.core.display_bundle import plotly_spec_to_echarts_option
    echarts_option = plotly_spec_to_echarts_option(spec.plotly_spec)
    chart_artifact: Dict[str, Any] = {
        "type": "chart",
        "plotly_spec": spec.plotly_spec,
        "visualization_spec": spec.model_dump(),
        "table": _df_to_table_artifact(pd.DataFrame(spec.data_points)) if spec.data_points else None,
    }
    if echarts_option:
        chart_artifact["echarts_option"] = echarts_option

    return {
        "ok": True,
        "chart_type": spec.chart_type.value,
        "title": spec.title,
        "x_field": spec.x_field,
        "y_field": spec.series[0].y_field if spec.series else resolved_y,
        "points_count": len(spec.x_values),
    }, chart_artifact


def _handle_audit_pii(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    action = args.get("action", "scan")
    from backend.governance.pii_sanitizer import PIIScanner, pii_vault

    if action == "audit_log":
        entries = pii_vault.get_audit_ledger(dataset_id=ds_id)
        rows = [e.model_dump() for e in entries[-50:]]
        return {
            "ok": True,
            "action": "audit_log",
            "entry_count": len(entries),
            "sample_rows": rows[:15],
        }, {"table": _df_to_table_artifact(pd.DataFrame(rows)) if rows else None}

    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    raw_cols = args.get("columns")
    resolved_cols: Optional[List[str]] = None
    if raw_cols:
        col_map, col_err = _resolve_columns_exist(df, list(raw_cols))
        if col_err:
            return {"ok": False, "error_code": "COLUMN_NOT_FOUND", "error": col_err}, {}
        resolved_cols = [col_map[str(c)] for c in raw_cols]

    if action == "scan":
        scan_df = df[resolved_cols] if resolved_cols else df
        reports = PIIScanner.scan_dataframe(scan_df)
        findings = [
            {
                "column": rep.column_name,
                "detected_types": [t.value for t in rep.detected_types],
                "pii_ratio": round(float(rep.pii_ratio), 4),
                "is_pii_column": rep.is_pii_column,
            }
            for rep in reports.values()
            if rep.is_pii_column or rep.detected_types
        ]
        return {
            "ok": True,
            "action": "scan",
            "pii_columns_count": sum(1 for f in findings if f["is_pii_column"]),
            "findings": findings[:25],
        }, {"table": _df_to_table_artifact(pd.DataFrame(findings)) if findings else None}

    sanitized_df, audit_entries = pii_vault.tokenize_dataframe(df, target_columns=resolved_cols, dataset_id=ds_id)
    receipt_id = _apply_mutated_df(
        context=context,
        ds_id=ds_id,
        ds_name=ds_name,
        df_before=df,
        df_after=sanitized_df,
        operation="PII_TOKENIZATION",
        capability="GOVERNANCE",
        columns=resolved_cols or list(df.columns),
        parameters={"columns": resolved_cols},
        finding=f"Tokenized {len(audit_entries)} PII values in memory.",
        code="",
    )
    return {
        "ok": True,
        "action": "tokenize",
        "tokenized_count": len(audit_entries),
        "sample_rows": _compact_records_for_llm(sanitized_df, 5),
        "receipt_id": receipt_id,
    }, {
        "dataset_updated": True,
        "updated_df": sanitized_df,
        "table": _df_to_table_artifact(sanitized_df, 50),
        "receipt_id": receipt_id,
    }


def _handle_reconcile_folder(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from fastapi import HTTPException
    from backend.api.datasets import sanitize_dataset_path
    from backend.workflows.folder_reconciler import CustomerFolderReconciler

    try:
        clean_folder = sanitize_dataset_path(args["folder_path"])
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        return {"ok": False, "error_code": detail.get("error_code", "ACCESS_DENIED"), "error": detail.get("message", str(exc.detail))}, {}

    norm_dir = os.path.normpath(clean_folder).lower().replace("\\", "/").rstrip("/")
    blocked_roots = ("/etc", "/root", "/proc", "/sys", "/dev", "/boot", "/var/log", "c:/windows")
    if norm_dir in blocked_roots or any(norm_dir.startswith(r + "/") for r in blocked_roots):
        return {
            "ok": False,
            "error_code": "ACCESS_DENIED",
            "error": "Access to system directories is strictly prohibited.",
        }, {}

    if not os.path.isdir(clean_folder):
        return {"ok": False, "error_code": "FOLDER_NOT_FOUND", "error": f"Directory not found: {clean_folder}"}, {}

    try:
        result = CustomerFolderReconciler().reconcile_folder(clean_folder)
    except Exception as exc:
        return {"ok": False, "error_code": "RECONCILE_FAILED", "error": str(exc)}, {}

    payload = result.model_dump() if hasattr(result, "model_dump") else (result if isinstance(result, dict) else {"result": str(result)})
    return {
        "ok": True,
        "summary": payload.get("executive_summary") or payload.get("summary") or f"Reconciled folder '{os.path.basename(clean_folder)}'.",
        "files_discovered": len(payload.get("discovered_files") or payload.get("files") or []),
        "details": {k: v for k, v in payload.items() if k in ("file_count", "reconciled_count", "anomalies", "summary", "executive_summary")},
    }, {"reconciliation_report": payload}


def _handle_generate_report(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_id, df, ds_name = _get_active_context_df(context)
    if df is None:
        return {"ok": False, "error_code": "NO_DATASET", "error": "No active dataset is loaded."}, {}

    from backend.reporting.report_generator import GovernedReportGenerator
    from backend.api.reports import _LATEST_REPORTS, _REPORTS_BY_ID

    resolved_id = ds_id or "active_dataset"
    try:
        report = GovernedReportGenerator.generate(
            dataset_id=resolved_id,
            df=df,
            dataset_name=ds_name,
            title=args.get("title"),
            record_provenance=True,
        )
    except Exception as exc:
        logger.exception("[generate_report] failed")
        return {"ok": False, "error_code": "REPORT_GENERATION_FAILED", "error": str(exc)}, {}

    _LATEST_REPORTS[resolved_id] = report
    _REPORTS_BY_ID[report.report_id] = report
    report_url = f"/api/reports/latest?dataset_id={resolved_id}"
    return {
        "ok": True,
        "report_id": report.report_id,
        "title": report.title,
        "sections_count": len(report.sections),
        "evidence_count": report.total_evidence_count,
        "report_url": report_url,
    }, {
        "type": "report",
        "report_url": report_url,
        "report": report.model_dump(),
    }


def _handle_export_receipt(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.ds_engine.execution_receipt import ReceiptHTMLExporter, receipt_repo, verify_receipt

    rid = args.get("receipt_id")
    receipt = receipt_repo.get_receipt(rid) if rid else receipt_repo.get_latest(dataset_id=context.get("dataset_id"))
    if not receipt:
        return {"ok": False, "error_code": "RECEIPT_NOT_FOUND", "error": "No matching execution receipt found."}, {}

    ver = verify_receipt(receipt)
    fmt = args.get("format", "json")
    exported = receipt.to_receipt_json() if fmt == "json" else ReceiptHTMLExporter.render_badge(receipt, verified=ver.valid)
    return {
        "ok": True,
        "receipt_id": receipt.receipt_id,
        "task_name": receipt.task_name,
        "valid": ver.valid,
        "tampered": ver.tampered,
        "format": fmt,
    }, {
        "type": "receipt",
        "receipt_id": receipt.receipt_id,
        "receipt_valid": ver.valid,
        "receipt_export": exported,
    }


def _resolve_mutation_path(raw_path: str, workspace: str) -> str:
    return raw_path if os.path.isabs(raw_path) else os.path.join(workspace, raw_path)


def _mutation_targets(tool_name: str, args: Dict[str, Any], workspace: str) -> List[str]:
    keys = {
        "create_file": ("path",),
        "apply_file_patch": ("path",),
        "ws_edit_file": ("path",),
        "edit_file": ("path",),
        "delete_file": ("path",),
        "move_file": ("source_path", "target_path"),
    }.get(tool_name, ("path",))
    targets: List[str] = []
    for key in keys:
        raw = args.get(key)
        if raw:
            targets.append(_resolve_mutation_path(str(raw), workspace))
    return targets


def _handle_workspace_tool(tool_name: str, args: Dict[str, Any], context: Dict[str, Any], *, is_mutating: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.permissions import AgentPolicy, workspace_registry
    from backend.agent.registry import agent_tool_registry

    ws = context.get("workspace_path") or workspace_registry.get_active_workspace()
    if not ws:
        return {
            "ok": False,
            "error_code": "NO_WORKSPACE",
            "error": "No authorized workspace is active.",
        }, {}

    dispatch_args = dict(args)
    dispatch_args["workspace_path"] = ws
    approval_token: Optional[str] = None
    if is_mutating:
        if not context.get("act_approved"):
            return {
                "ok": False,
                "error_code": "APPROVAL_REQUIRED",
                "error": f"Workspace mutation '{tool_name}' requires user approval.",
            }, {}
        policy = workspace_registry.get_policy()
        bound_approval = bool(context.get("bound_approval"))
        auto_edit_sensitive = tool_name == "execute_command"
        if (
            (policy == AgentPolicy.REVIEW and not bound_approval)
            or (policy == AgentPolicy.AUTO_EDIT and auto_edit_sensitive and not bound_approval)
            or (tool_name == "delete_file" and not bound_approval)
        ):
            return {
                "ok": False,
                "error_code": "APPROVAL_REQUIRED",
                "error": f"Workspace mutation '{tool_name}' requires user approval under '{policy.value}' policy.",
            }, {}
        approval_token = f"act_{secrets.token_urlsafe(16)}"
        workspace_registry.register_approval_token(approval_token)
        dispatch_args["approval_token"] = approval_token
        dispatch_args["task_id"] = context.get("run_id") or context.get("task_id")
        dispatch_args["run_id"] = context.get("run_id") or context.get("task_id")
        dispatch_args["tool_call_id"] = context.get("tool_call_id")
        dispatch_args["canonical_args_hash"] = context.get("canonical_args_hash")
        dispatch_args["idempotency_key"] = context.get("idempotency_key")
    elif context.get("bound_approval"):
        approval_token = f"read_{secrets.token_urlsafe(16)}"
        workspace_registry.register_approval_token(approval_token)
        dispatch_args["approval_token"] = approval_token

    registry_tool_name = "edit_file" if tool_name == "ws_edit_file" else tool_name
    from backend.agent import tools as agent_tools
    target_tool_obj = agent_tool_registry.get(registry_tool_name) if hasattr(agent_tool_registry, "get") else None
    target_handler = getattr(target_tool_obj, "handler", None) or getattr(agent_tools, registry_tool_name, None)
    if target_handler is not None:
        try:
            sig = inspect.signature(target_handler)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if not has_var_kw:
                for meta_k in ("task_id", "run_id", "tool_call_id", "canonical_args_hash", "idempotency_key"):
                    if meta_k not in sig.parameters:
                        dispatch_args.pop(meta_k, None)
        except Exception:
            pass

    trace_event(
        "tool.delegate",
        tool=tool_name,
        backend=format_target(target_handler) or f"agent_tool_registry:{registry_tool_name}",
    )
    from backend.agent.execution_context import ExternalToolSource, make_execution_context
    dispatch_task_id = str(context.get("task_id") or "copilot")
    execution_context = make_execution_context(
        ExternalToolSource.COPILOT,
        dispatch_task_id,
        request_id=str(context.get("request_id") or ""),
        session_id=str(context.get("session_id") or ""),
        approval_token=approval_token,
    )
    if agent_tool_registry.is_valid_tool(registry_tool_name):
        res = agent_tool_registry.dispatch(
            registry_tool_name,
            dispatch_args,
            dispatch_task_id,
            execution_context=execution_context,
        )
    elif registry_tool_name == "edit_file":
        res = agent_tools.edit_file(**dispatch_args)
    else:
        res = agent_tool_registry.dispatch(
            registry_tool_name,
            dispatch_args,
            dispatch_task_id,
            execution_context=execution_context,
        )

    if not res.success:
        err_obs: Dict[str, Any] = {
            "ok": False,
            "error_code": res.error_code or "WORKSPACE_TOOL_FAILED",
            "error": res.error or f"Workspace tool '{tool_name}' failed.",
        }
        err_meta = getattr(res, "metadata", None)
        if isinstance(err_meta, dict):
            for meta_key in ("authorized_roots", "suggested_paths"):
                meta_val = err_meta.get(meta_key)
                if meta_val:
                    err_obs[meta_key] = meta_val
        return err_obs, {}

    raw_output = getattr(res, "output", None)
    if raw_output is None and hasattr(res, "data"):
        raw_output = getattr(res, "data")
    meta = res.metadata if isinstance(getattr(res, "metadata", None), dict) else {}

    obs: Dict[str, Any] = {"ok": True, "tool": tool_name}
    if getattr(res, "path", None):
        obs["path"] = res.path

    artifacts: Dict[str, Any] = {}
    if tool_name == "read_file":
        text_val = raw_output if isinstance(raw_output, str) else ""
        obs["content"] = text_val[:4000]
        obs["truncated"] = len(text_val) > 4000
        if isinstance(raw_output, dict):
            obs["binary"] = raw_output
            obs["truncated"] = bool(raw_output.get("truncated"))
            if isinstance(raw_output.get("summary"), str):
                obs["summary"] = raw_output["summary"]
            if isinstance(raw_output.get("image_metadata"), dict):
                obs["image_metadata"] = raw_output["image_metadata"]
        for meta_k in ("line_start", "line_end", "total_lines", "encoding", "sha256", "hash_status", "fingerprint", "is_binary", "size_bytes", "offset", "bytes_read", "next_cursor", "truncated", "image_metadata", "summary"):
            if meta_k in meta:
                obs[meta_k] = meta[meta_k]
    elif tool_name in {"apply_file_patch", "ws_edit_file", "edit_file", "get_diff"}:
        diff_str = raw_output if isinstance(raw_output, str) else (raw_output.get("diff") if isinstance(raw_output, dict) else "")
        if isinstance(diff_str, str):
            obs["diff"] = diff_str[:4000]
            obs["diff_truncated"] = len(diff_str) > 4000
            if diff_str:
                artifacts["code"] = diff_str
                artifacts["diff"] = obs.get("diff")
                if obs.get("path"):
                    artifacts["path"] = obs["path"]
        for meta_k, meta_v in meta.items():
            if meta_k not in obs:
                obs[meta_k] = meta_v
    elif isinstance(raw_output, dict):
        for k, v in raw_output.items():
            if k == "content" and isinstance(v, str):
                obs["content"] = v[:4000]
                obs["truncated"] = len(v) > 4000
            elif k in {"stdout", "stderr"} and isinstance(v, str):
                obs[k] = v[:4000]
            else:
                obs[k] = v
        for meta_k, meta_v in meta.items():
            if meta_k not in obs:
                obs[meta_k] = meta_v
        if isinstance(raw_output.get("diff"), str):
            artifacts["code"] = raw_output["diff"]
            if raw_output["diff"]:
                artifacts["diff"] = obs.get("diff")
                if obs.get("path"):
                    artifacts["path"] = obs["path"]
        elif isinstance(raw_output.get("stdout"), str) or isinstance(raw_output.get("stderr"), str):
            artifacts["command_output"] = {
                "exit_code": raw_output.get("exit_code"),
                "stdout": raw_output.get("stdout", ""),
                "stderr": raw_output.get("stderr", ""),
            }
    else:
        if isinstance(raw_output, str):
            obs["output"] = raw_output[:4000]
            if len(raw_output) > 4000:
                obs["truncated"] = True
        else:
            obs["output"] = raw_output
        for meta_k, meta_v in meta.items():
            if meta_k not in obs:
                obs[meta_k] = meta_v
    if is_mutating and tool_name not in {"execute_command", "delete_file"}:
        try:
            from backend.agent.auto_verify import run_auto_verification

            verification = run_auto_verification(
                ws,
                _mutation_targets(tool_name, args, ws),
                str(context.get("task_id") or "") or None,
            )
        except Exception as exc:
            logger.exception("[auto_verify] verification dispatch failed")
            verification = {"auto": True, "passed": False, "error": f"{type(exc).__name__}: {exc}"}
        if verification:
            obs["verification"] = verification
    return obs, artifacts


def _make_ws_handler(ws_tool_name: str, *, is_mutating: bool) -> Callable[[Dict[str, Any], Dict[str, Any]], Tuple[Dict[str, Any], Dict[str, Any]]]:
    def _runner(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return _handle_workspace_tool(ws_tool_name, args, context, is_mutating=is_mutating)
    return _runner


_PENDING_BACKEND_RESTART = threading.Event()


def _is_electron_supervised() -> bool:
    return bool((os.getenv("DATAPILOT_LOG_FILE") or "").strip())


def _handle_restart_backend(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not _is_electron_supervised():
        return {
            "ok": False,
            "error_code": "NOT_SUPERVISED",
            "error": "Self-restart is only available in the DataPilot desktop app, where the supervisor relaunches the backend.",
        }, {}
    reason = str(args.get("reason") or "").strip()
    _PENDING_BACKEND_RESTART.set()
    logger.info("[copilot] backend restart requested reason=%s", sanitize_for_trace(reason, max_len=160) if reason else "(none)")
    return {
        "ok": True,
        "message": "Backend restart scheduled; it happens after this response finishes streaming.",
        "reason": reason,
    }, {}


def trigger_pending_backend_restart() -> bool:
    """Exit the backend after a response that requested a restart; Electron relaunches it."""
    if not _PENDING_BACKEND_RESTART.is_set():
        return False
    _PENDING_BACKEND_RESTART.clear()
    if not _is_electron_supervised():
        return False

    def _exit_process() -> None:
        # Give the in-flight HTTP response time to reach the renderer first.
        time.sleep(3.0)
        os._exit(0)

    threading.Thread(target=_exit_process, daemon=True, name="datapilot_supervised_restart").start()
    return True


def _handle_manage_steps(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.task_checklist import task_checklist_manager

    run_id = str(context.get("task_id") or context.get("session_id") or "copilot").strip() or "copilot"
    raw_steps = args.get("steps") or []
    try:
        saved = task_checklist_manager.set_steps(run_id, raw_steps)
    except ValueError as exc:
        return {"ok": False, "error_code": "INVALID_STEPS", "error": str(exc)}, {}

    return {
        "ok": True,
        "task_id": run_id,
        "steps": saved,
        "count": len(saved),
    }, {"steps_updated": saved}


def _handle_discover_tools(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from backend.agent.mcp_bridge import mcp_bridge

    query = str(args["capability_query"]).strip()
    q_lower = query.lower()
    q_tokens = [tok for tok in re.findall(r"[a-z0-9]+", q_lower) if len(tok) >= 2]

    catalog_specs = [s for s in COPILOT_TOOL_CATALOG.values() if s.name != "discover_tools"]
    docs = [
        f"{s.name} {s.category} {s.description} {' '.join(s.args_model.model_fields.keys())}"
        for s in catalog_specs
    ]

    tfidf_scores: List[float] = [0.0] * len(catalog_specs)
    if catalog_specs:
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")
            mat = vec.fit_transform(docs + [query])
            tfidf_scores = [float(x) for x in (mat[:-1] @ mat[-1].T).toarray().ravel().tolist()]
        except Exception as exc:
            logger.debug("discover_tools TF-IDF fallback: %s", exc)

    scored_matches: List[Tuple[float, Dict[str, Any], Optional[str]]] = []
    for spec, doc, vec_score in zip(catalog_specs, docs, tfidf_scores):
        name_l = spec.name.lower()
        doc_l = doc.lower()
        score = vec_score
        if q_lower in name_l:
            score += 3.0
        elif q_lower in doc_l:
            score += 1.5
        if q_tokens:
            name_hits = sum(1 for tok in q_tokens if tok in name_l)
            doc_hits = sum(1 for tok in q_tokens if tok in doc_l)
            score += name_hits * 1.2 + doc_hits * 0.4
        if score > 0:
            scored_matches.append((
                score,
                {
                    "name": spec.name,
                    "description": spec.description[:180],
                    "category": spec.category,
                    "side_effect_level": spec.side_effect_level,
                    "source": "catalog",
                },
                spec.name,
            ))

    try:
        servers = mcp_bridge.list_servers()
        if any(s.get("allowed") for s in servers):
            for mt in mcp_bridge.list_tools():
                m_name = str(mt.get("name") or "").strip()
                m_desc = str(mt.get("description") or "").strip()
                m_srv = str(mt.get("server") or "").strip()
                if not m_name:
                    continue
                m_doc = f"mcp {m_srv} {m_name} {m_desc}".lower()
                m_score = 0.0
                if q_lower in m_name.lower():
                    m_score += 3.0
                elif q_lower in m_doc:
                    m_score += 1.5
                if q_tokens:
                    m_score += sum(1.2 for tok in q_tokens if tok in m_name.lower())
                    m_score += sum(0.4 for tok in q_tokens if tok in m_doc)
                if m_score > 0:
                    scored_matches.append((
                        m_score,
                        {
                            "name": m_name,
                            "server": m_srv,
                            "description": (m_desc or f"MCP tool on server '{m_srv}'")[:180],
                            "category": "mcp",
                            "side_effect_level": "mutating",
                            "source": f"mcp:{m_srv}",
                            "invoke_via": "mcp_tool",
                        },
                        "mcp_tool",
                    ))
    except Exception as exc:
        logger.warning("discover_tools failed querying MCP bridge: %s", exc)

    scored_matches.sort(key=lambda item: (-item[0], str(item[1].get("name", ""))))
    top_entries = scored_matches[:8]
    matches = [entry for _, entry, _ in top_entries]
    discovered_names: List[str] = []
    for _, _, cat_name in top_entries:
        if cat_name and cat_name not in discovered_names:
            discovered_names.append(cat_name)

    return {
        "ok": True,
        "query": query,
        "count": len(matches),
        "matches": matches,
        "discovered_tools": discovered_names,
    }, {"discovered_tools": discovered_names}


def _handle_ask_user_clarification(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    question = str(args["question"]).strip()
    options = [str(opt).strip() for opt in (args.get("options") or []) if opt is not None and str(opt).strip()]
    raw_slot = args.get("slot_name")
    slot_name = str(raw_slot).strip() if raw_slot not in (None, "") and str(raw_slot).strip() else None

    return {
        "ok": True,
        "clarification_required": True,
        "question": question,
        "options": options,
        "slot_name": slot_name,
    }, {
        "clarification": {
            "prompt": question,
            "candidate_columns": options,
            "slot_name": slot_name,
        }
    }


def _handle_list_skills(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.skills_loader import skill_registry

    skills = skill_registry.list_skills()
    compact_skills = [
        {
            "name": s.get("name", ""),
            "source": s.get("source", ""),
            "description": str(s.get("description") or "")[:180],
        }
        for s in skills
    ]
    return {
        "ok": True,
        "count": len(compact_skills),
        "skills": compact_skills,
    }, {"skills": skills}


def _handle_load_skill(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.skills_loader import skill_registry

    name = str(args["name"]).strip()
    skill = skill_registry.load_skill(name)
    if skill is None:
        avail = [s["name"] for s in skill_registry.list_skills()]
        return {
            "ok": False,
            "error_code": "SKILL_NOT_FOUND",
            "error": f"Skill '{name}' not found. Available skills: {avail}",
        }, {}

    instructions = str(skill.get("instructions") or "")
    return {
        "ok": True,
        "name": skill["name"],
        "source": skill.get("source", ""),
        "description": str(skill.get("description") or "")[:240],
        "instructions": instructions[:1800],
        "instructions_truncated": len(instructions) > 1800,
    }, {"skill": skill}


def _handle_invoke_subagent(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.subagent_runner import SubagentTaskSpec, subagent_runner

    raw_tasks = args.get("tasks")
    top_allow_mut = bool(args.get("allow_mutations", False))
    specs: List[SubagentTaskSpec] = []

    if raw_tasks:
        for idx, raw_t in enumerate(raw_tasks):
            t_dict = dict(raw_t)
            if t_dict.get("scoped_paths") is None:
                t_dict["scoped_paths"] = []
            if top_allow_mut:
                t_dict["allow_mutations"] = True
            try:
                specs.append(SubagentTaskSpec.model_validate(t_dict))
            except Exception as exc:
                return {
                    "ok": False,
                    "error_code": "INVALID_SUBAGENT_TASKS",
                    "error": f"Invalid subagent task at index {idx}: {exc}",
                }, {}
    else:
        objective = str(args.get("objective") or "").strip()
        if not objective:
            return {
                "ok": False,
                "error_code": "INVALID_SUBAGENT_TASKS",
                "error": "Provide either 'tasks' or 'objective' (with optional 'role').",
            }, {}
        role = str(args.get("role") or "analyst").strip() or "analyst"
        try:
            specs.append(
                SubagentTaskSpec(
                    role=role,
                    objective=objective,
                    allow_mutations=top_allow_mut,
                )
            )
        except Exception as exc:
            return {"ok": False, "error_code": "INVALID_SUBAGENT_TASKS", "error": str(exc)}, {}

    any_mutating = any(spec.allow_mutations for spec in specs)
    if any_mutating and not context.get("act_approved"):
        return {
            "ok": False,
            "error_code": "APPROVAL_REQUIRED",
            "error": "Mutating subagent execution requires user approval in Plan mode.",
        }, {}

    trace_event(
        "tool.delegate",
        tool="invoke_subagent",
        backend=format_target(subagent_runner.run_parallel),
        workers=len(specs),
    )
    res = subagent_runner.run_parallel(
        specs,
        parent_mode="act" if context.get("act_approved") else "plan",
        df=context.get("df"),
        dataset_id=context.get("dataset_id"),
        dataset_name=context.get("dataset_name"),
        workspace_path=context.get("workspace_path"),
        source_authorization=context.get("source_authorization"),
        model=context.get("model"),
        cancel_check=context.get("cancel_check"),
        on_worker_event=context.get("on_subagent_event"),
        parent_task_id=context.get("task_id"),
    )

    worker_summaries = [
        {
            "worker_id": w.get("worker_id"),
            "role": w.get("role"),
            "mode": w.get("mode"),
            "ok": bool(w.get("ok")),
            "status": w.get("status"),
            "answer": str(w.get("answer") or "")[:500],
            "tool_calls_count": int(w.get("tool_calls_count", 0) or 0),
            "error_code": w.get("error_code"),
            "error": w.get("error"),
        }
        for w in (res.get("workers") or [])
    ]
    obs: Dict[str, Any] = {
        "ok": bool(res.get("ok")),
        "run_id": res.get("run_id"),
        "status": res.get("status"),
        "summary": str(res.get("summary") or "")[:900],
        "workers": worker_summaries,
        "errors": res.get("errors") or [],
        "latency_ms": res.get("latency_ms"),
    }
    if res.get("error_code"):
        obs["error_code"] = res["error_code"]
        obs["error"] = res.get("summary") or (res.get("errors") or ["Subagent execution failed."])[0]
    return obs, {"subagent_results": res}


def _handle_manage_subagents(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.subagent_runner import subagent_runner

    action = str(args["action"]).strip().lower()
    if action in {"cancel", "send_message"} and not context.get("act_approved"):
        return {
            "ok": False,
            "error_code": "APPROVAL_REQUIRED",
            "error": f"Subagent action '{action}' requires user approval in Plan mode.",
        }, {}

    if action == "list":
        include_completed = bool(args.get("include_completed", True))
        runs = subagent_runner.list_runs(include_completed=include_completed)
        return {"ok": True, "action": "list", "count": len(runs), "runs": runs}, {"subagent_runs": runs}

    run_id = str(args.get("run_id") or "").strip()
    if not run_id:
        return {
            "ok": False,
            "error_code": "INVALID_ARGUMENTS",
            "error": f"run_id is required for action='{action}'.",
        }, {}

    if action == "status":
        st = subagent_runner.get_run_status(run_id)
        if st is None:
            return {
                "ok": False,
                "error_code": "SUBAGENT_RUN_NOT_FOUND",
                "error": f"Subagent run '{run_id}' not found.",
            }, {}
        return {"ok": True, "action": "status", **st}, {"subagent_run": st}

    if action == "cancel":
        res = subagent_runner.cancel_run(run_id)
        return res, ({"subagent_run": res} if res.get("ok") else {})

    if action == "send_message":
        msg = str(args.get("message") or "").strip()
        if not msg:
            return {
                "ok": False,
                "error_code": "INVALID_ARGUMENTS",
                "error": "message is required for action='send_message'.",
            }, {}
        res = subagent_runner.send_message(run_id, msg)
        return res, ({"subagent_message": res} if res.get("ok") else {})

    return {"ok": False, "error_code": "INVALID_ACTION", "error": f"Unsupported subagent action '{action}'."}, {}


def _handle_manage_background_task(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.background_tasks import background_task_manager

    action = str(args["action"]).strip().lower()
    if action in {"start", "send_input", "stop"} and not context.get("act_approved"):
        return {
            "ok": False,
            "error_code": "APPROVAL_REQUIRED",
            "error": f"Background task action '{action}' requires user approval in Plan mode.",
        }, {}

    if action == "list":
        tasks = background_task_manager.list_tasks()
        return {"ok": True, "action": "list", "count": len(tasks), "tasks": tasks}, {"background_tasks": tasks}

    if action == "start":
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            return {"ok": False, "error_code": "EMPTY_COMMAND", "error": "command is required for action='start'."}, {}
        res = background_task_manager.start(
            command=cmd,
            workspace_path=context.get("workspace_path"),
            label=str(args.get("label") or "").strip(),
        )
        return res, ({"background_task": res} if res.get("ok") else {})

    task_id = str(args.get("task_id") or "").strip()
    if not task_id:
        return {"ok": False, "error_code": "TASK_NOT_FOUND", "error": f"task_id is required for action='{action}'."}, {}

    if action == "status":
        st = background_task_manager.status(task_id, tail_lines=int(args.get("tail_lines", 40)))
        if st is None:
            return {"ok": False, "error_code": "TASK_NOT_FOUND", "error": f"Background task '{task_id}' not found."}, {}
        return {"ok": True, "action": "status", **st}, {"background_task": st}

    if action == "send_input":
        data = args.get("data")
        if data is None:
            return {"ok": False, "error_code": "INVALID_INPUT", "error": "data is required for action='send_input'."}, {}
        res = background_task_manager.send_input(task_id, str(data))
        return res, ({"background_task": res} if res.get("ok") else {})

    if action == "stop":
        res = background_task_manager.stop(task_id)
        return res, ({"background_task": res} if res.get("ok") else {})

    return {"ok": False, "error_code": "INVALID_ACTION", "error": f"Unsupported background task action '{action}'."}, {}


def _extract_mcp_ui_uri(meta_obj: Any) -> Optional[str]:
    if not isinstance(meta_obj, dict):
        return None
    ui_block = meta_obj.get("ui")
    if isinstance(ui_block, dict):
        uri = ui_block.get("resourceUri") or ui_block.get("resource_uri")
        if isinstance(uri, str) and uri.strip():
            return uri.strip()
    alt_uri = meta_obj.get("ui/resourceUri")
    if isinstance(alt_uri, str) and alt_uri.strip():
        return alt_uri.strip()
    return None


def _extract_mcp_ui_from_items(items: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not isinstance(items, list):
        return None, None
    for item in items:
        if not isinstance(item, dict):
            continue
        item_mime = str(item.get("mimeType") or "").strip()
        item_uri = str(item.get("uri") or "").strip()
        text_val = item.get("text") if isinstance(item.get("text"), str) else None
        if not text_val and isinstance(item.get("blob"), str) and "html" in item_mime.lower():
            try:
                text_val = base64.b64decode(item["blob"]).decode("utf-8", errors="replace")
            except Exception:
                text_val = None
        if text_val and text_val.strip() and ("mcp-app" in item_mime.lower() or "html" in item_mime.lower() or item_uri.startswith("ui://")):
            return {
                "uri": item_uri or None,
                "mimeType": item_mime or "text/html;profile=mcp-app",
                "html": text_val,
            }, None
        res_obj = item.get("resource") if isinstance(item.get("resource"), dict) else None
        if res_obj:
            r_uri = str(res_obj.get("uri") or "").strip()
            r_mime = str(res_obj.get("mimeType") or "").strip()
            r_text = res_obj.get("text") if isinstance(res_obj.get("text"), str) else None
            if r_text and r_text.strip() and ("html" in r_mime.lower() or r_uri.startswith("ui://")):
                return {
                    "uri": r_uri or None,
                    "mimeType": r_mime or "text/html;profile=mcp-app",
                    "html": r_text,
                }, None
            if r_uri.startswith("ui://"):
                return None, r_uri
    return None, None


def _resolve_mcp_ui_resource(
    mcp_bridge: Any,
    server_name: str,
    tool_name: str,
    mcp_result: Dict[str, Any],
    timeout: float,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    existing_ui = mcp_result.get("ui_resource")
    if isinstance(existing_ui, dict) and isinstance(existing_ui.get("html"), str) and existing_ui["html"].strip():
        return {
            "uri": existing_ui.get("uri"),
            "mimeType": existing_ui.get("mimeType") or "text/html;profile=mcp-app",
            "html": existing_ui["html"],
        }, None

    inline_ui, content_uri = _extract_mcp_ui_from_items(mcp_result.get("content"))
    if inline_ui is not None:
        return inline_ui, None

    raw_res = mcp_result.get("raw") if isinstance(mcp_result.get("raw"), dict) else {}
    ui_uri = (
        _extract_mcp_ui_uri(mcp_result.get("_meta"))
        or _extract_mcp_ui_uri(raw_res.get("_meta"))
        or content_uri
    )

    if not ui_uri and mcp_result.get("ok"):
        try:
            tools_meta = mcp_bridge.list_tools(server_name=server_name)
            for t in tools_meta or []:
                if isinstance(t, dict) and t.get("name") == tool_name:
                    ui_uri = _extract_mcp_ui_uri(t.get("_meta"))
                    if ui_uri:
                        break
        except Exception as exc:
            logger.warning("MCP tool metadata lookup failed for %s.%s: %s", server_name, tool_name, exc)

    if not ui_uri or not str(ui_uri).strip().startswith("ui://"):
        return None, None

    clean_uri = str(ui_uri).strip()
    try:
        res_doc = mcp_bridge.read_resource(server_name, clean_uri, timeout=timeout)
    except Exception as exc:
        logger.warning("Failed fetching MCP UI resource '%s' on server '%s': %s", clean_uri, server_name, exc)
        return None, f"Failed fetching MCP UI resource '{clean_uri}': {exc}"

    if not isinstance(res_doc, dict):
        return None, f"MCP UI resource '{clean_uri}' returned invalid response payload."

    extracted_ui, _ = _extract_mcp_ui_from_items(res_doc.get("contents"))
    if extracted_ui is not None:
        return {
            "uri": clean_uri,
            "mimeType": extracted_ui.get("mimeType") or "text/html;profile=mcp-app",
            "html": extracted_ui["html"],
        }, None

    fallback_html = res_doc.get("text") if isinstance(res_doc.get("text"), str) else ""
    if fallback_html.strip():
        return {
            "uri": clean_uri,
            "mimeType": res_doc.get("mimeType") or "text/html;profile=mcp-app",
            "html": fallback_html,
        }, None
    return None, f"MCP UI resource '{clean_uri}' contained no HTML content."


def _handle_mcp_tool(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.mcp_bridge import MCPBridgeError, mcp_bridge

    action = str(args["action"]).strip().lower()
    if action == "call_tool" and not context.get("act_approved"):
        return {
            "ok": False,
            "error_code": "APPROVAL_REQUIRED",
            "error": "MCP tool call requires user approval in Plan mode.",
        }, {}

    server_name = str(args.get("server_name") or "").strip() or None
    timeout = float(args.get("timeout", 30.0))

    try:
        if action == "list_servers":
            servers = mcp_bridge.list_servers()
            return {"ok": True, "action": "list_servers", "count": len(servers), "servers": servers}, {"mcp_servers": servers}

        if action == "list_tools":
            tools = mcp_bridge.list_tools(server_name=server_name)
            compact_tools = [
                {
                    "server": t.get("server"),
                    "name": t.get("name"),
                    "description": str(t.get("description") or "")[:180],
                    "inputSchema": t.get("inputSchema"),
                }
                for t in tools
            ]
            return {"ok": True, "action": "list_tools", "count": len(compact_tools), "tools": compact_tools}, {"mcp_tools": tools}

        if action == "list_resources":
            resources = mcp_bridge.list_resources(server_name=server_name)
            return {"ok": True, "action": "list_resources", "count": len(resources), "resources": resources}, {"mcp_resources": resources}

        if action == "read_resource":
            uri = str(args.get("uri") or "").strip()
            if not server_name or not uri:
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": "server_name and uri are required for action='read_resource'.",
                }, {}
            trace_event("tool.delegate", tool="mcp_tool", backend=format_target(mcp_bridge.read_resource), server=server_name)
            res = mcp_bridge.read_resource(server_name, uri, timeout=timeout)
            obs = {
                "ok": bool(res.get("ok")),
                "action": "read_resource",
                "server": res.get("server"),
                "uri": res.get("uri"),
                "text": str(res.get("text") or "")[:1800],
            }
            return obs, {"mcp_resource": res}

        if action == "call_tool":
            tool_name = str(args.get("tool_name") or "").strip()
            if not server_name or not tool_name:
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": "server_name and tool_name are required for action='call_tool'.",
                }, {}
            trace_event(
                "tool.delegate",
                tool="mcp_tool",
                backend=format_target(mcp_bridge.call_tool),
                server=server_name,
                remote_tool=tool_name,
            )
            res = mcp_bridge.call_tool(
                server_name,
                tool_name,
                arguments=args.get("arguments") or {},
                timeout=timeout,
            )
            mcp_result = dict(res) if isinstance(res, dict) else {"raw": res}
            ui_resource, ui_warning = _resolve_mcp_ui_resource(mcp_bridge, server_name, tool_name, mcp_result, timeout)
            if ui_resource is not None:
                mcp_result["ui_resource"] = ui_resource
            if ui_warning:
                mcp_result["ui_resource_warning"] = ui_warning

            obs = {
                "ok": bool(mcp_result.get("ok")),
                "action": "call_tool",
                "server": mcp_result.get("server"),
                "tool": mcp_result.get("tool"),
                "isError": bool(mcp_result.get("isError", False)),
                "text": str(mcp_result.get("text") or "")[:1600],
                "structuredContent": mcp_result.get("structuredContent"),
            }
            if ui_resource is not None:
                obs["ui_resource_uri"] = ui_resource.get("uri")
            if ui_warning:
                obs["ui_resource_warning"] = ui_warning
            return obs, {"mcp_result": mcp_result}

        return {"ok": False, "error_code": "INVALID_ACTION", "error": f"Unsupported MCP action '{action}'."}, {}
    except MCPBridgeError as exc:
        return {
            "ok": False,
            "error_code": exc.code,
            "error": exc.message,
            "server": exc.server_name,
        }, {}
    except Exception as exc:
        logger.exception("mcp_tool action='%s' raised error", action)
        return {"ok": False, "error_code": "MCP_ERROR", "error": str(exc)}, {}


_ALLOWED_PYTHON_MODULES = frozenset({
    "math", "cmath", "decimal", "fractions", "statistics",
    "datetime", "time", "calendar", "json", "re",
    "collections", "itertools", "functools", "operator", "string",
    "random", "hashlib", "base64", "pandas", "numpy", "scipy", "sklearn",
})
_FORBIDDEN_PYTHON_CALLS = frozenset({
    "open", "eval", "exec", "compile", "__import__", "input",
    "breakpoint", "globals", "locals", "vars", "dir", "getattr",
    "setattr", "delattr",
})


def _validate_safe_python_ast(source_code: str) -> ast.Module:
    tree = ast.parse(source_code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = str(alias.name or "").split(".")[0]
                if root_mod not in _ALLOWED_PYTHON_MODULES:
                    raise ValueError(f"Import '{alias.name}' is not permitted in run_python.")
        elif isinstance(node, ast.ImportFrom):
            root_mod = str(node.module or "").split(".")[0]
            if not node.module or root_mod not in _ALLOWED_PYTHON_MODULES:
                raise ValueError(f"Import from '{node.module}' is not permitted in run_python.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError(f"Access to private/dunder attribute '{node.attr}' is not permitted in run_python.")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ValueError(f"Access to dunder identifier '{node.id}' is not permitted in run_python.")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_PYTHON_CALLS:
                raise ValueError(f"Builtin '{node.func.id}()' is not permitted in run_python.")
    return tree


def _serialize_python_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        v = float(val)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(val, np.ndarray):
        return val.tolist()[:50]
    if isinstance(val, pd.Series):
        return val.head(20).to_dict()
    if isinstance(val, pd.DataFrame):
        return _compact_records_for_llm(val, 15)
    if isinstance(val, dict):
        return {str(k): _serialize_python_value(v) for k, v in list(val.items())[:30]}
    if isinstance(val, (list, tuple)):
        return [_serialize_python_value(x) for x in val[:50]]
    return str(val)[:600]


def _handle_run_python(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import calendar
    import collections
    import datetime as dt_mod
    import decimal
    import fractions
    import functools
    import itertools
    import math
    import operator
    import statistics

    code = str(args["code"]).strip()
    timeout_sec = int(args.get("timeout_seconds", 15))
    try:
        tree = _validate_safe_python_ast(code)
    except SyntaxError as syn_exc:
        return {
            "ok": False,
            "error_code": "PYTHON_SYNTAX_ERROR",
            "error": f"SyntaxError at line {syn_exc.lineno}: {syn_exc.msg}",
        }, {}
    except ValueError as val_exc:
        return {
            "ok": False,
            "error_code": "UNSAFE_PYTHON_CODE",
            "error": str(val_exc),
        }, {}

    safe_builtins = {
        "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool,
        "complex": complex, "dict": dict, "divmod": divmod, "enumerate": enumerate,
        "filter": filter, "float": float, "format": format, "frozenset": frozenset,
        "hex": hex, "int": int, "isinstance": isinstance, "len": len, "list": list,
        "map": map, "max": max, "min": min, "next": next, "oct": oct, "ord": ord,
        "chr": chr, "pow": pow, "print": print, "range": range, "repr": repr,
        "reversed": reversed, "round": round, "set": set, "slice": slice,
        "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "type": type, "zip": zip,
        "Exception": Exception, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
        "KeyError": KeyError, "IndexError": IndexError, "TypeError": TypeError,
    }

    def _restricted_import(name: str, globals_=None, locals_=None, fromlist=(), level=0):
        root = str(name or "").split(".")[0]
        if level != 0 or root not in _ALLOWED_PYTHON_MODULES:
            raise ImportError(f"Module '{name}' is not allowed in run_python.")
        return __import__(name, globals_, locals_, fromlist, 0)

    safe_builtins["__import__"] = _restricted_import
    df_ctx = context.get("df")
    env: Dict[str, Any] = {
        "__builtins__": safe_builtins,
        "math": math,
        "statistics": statistics,
        "decimal": decimal,
        "fractions": fractions,
        "datetime": dt_mod,
        "calendar": calendar,
        "json": json,
        "re": re,
        "collections": collections,
        "itertools": itertools,
        "functools": functools,
        "operator": operator,
        "pd": pd,
        "np": np,
        "df": df_ctx.copy(deep=True) if isinstance(df_ctx, pd.DataFrame) else None,
        "active_dataset": df_ctx.copy(deep=True) if isinstance(df_ctx, pd.DataFrame) else None,
        "workspace_path": context.get("workspace_path"),
    }

    last_expr: Optional[ast.Expression] = None
    body_stmts = list(tree.body)
    if body_stmts and isinstance(body_stmts[-1], ast.Expr):
        last_expr = ast.Expression(body=body_stmts.pop().value)
        ast.fix_missing_locations(last_expr)
    exec_mod = ast.Module(body=body_stmts, type_ignores=[])
    ast.fix_missing_locations(exec_mod)

    buf = io.StringIO()
    t_start = time.time()

    def _run_block() -> Any:
        with contextlib.redirect_stdout(buf):
            if exec_mod.body:
                exec(compile(exec_mod, "<run_python>", "exec"), env, env)
            if last_expr is not None:
                return eval(compile(last_expr, "<run_python>", "eval"), env, env)
            return env.get("result")

    trace_event("tool.delegate", tool="run_python", backend=format_target(_run_block), timeout_s=timeout_sec)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="run_python")
    fut = pool.submit(_run_block)
    try:
        computed = fut.result(timeout=timeout_sec)
        pool.shutdown(wait=False)
    except concurrent.futures.TimeoutError:
        fut.cancel()
        pool.shutdown(wait=False)
        return {
            "ok": False,
            "error_code": "PYTHON_TIMEOUT",
            "error": f"run_python timed out after {timeout_sec}s.",
        }, {}
    except Exception as exc:
        pool.shutdown(wait=False)
        err_str = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, FileNotFoundError) and isinstance(df_ctx, pd.DataFrame):
            err_str += ". Hint: the active dataset is already preloaded as `df` (and `active_dataset`); use `df` directly instead of reading a CSV path."
        return {
            "ok": False,
            "error_code": "PYTHON_EXEC_ERROR",
            "error": err_str,
            "stdout": buf.getvalue()[:1200],
        }, {}

    stdout_txt = buf.getvalue()
    if len(stdout_txt) > 2500:
        stdout_txt = stdout_txt[:2500] + "\n...[truncated]"
    serialized = _serialize_python_value(computed)
    obs: Dict[str, Any] = {
        "ok": True,
        "result": serialized,
        "stdout": stdout_txt,
        "latency_ms": round((time.time() - t_start) * 1000.0, 2),
    }
    return obs, {"python_result": obs}


def _read_memory_telemetry() -> Dict[str, Any]:
    if os.name == "nt":
        try:
            import ctypes

            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatusEx()
            stat.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_gb = round(stat.ullTotalPhys / (1024 ** 3), 2)
                avail_gb = round(stat.ullAvailPhys / (1024 ** 3), 2)
                return {
                    "total_gb": total_gb,
                    "available_gb": avail_gb,
                    "used_percent": int(stat.dwMemoryLoad),
                }
        except Exception:
            pass
    elif os.path.exists("/proc/meminfo"):
        try:
            info: Dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        nums = re.findall(r"\d+", v)
                        if nums:
                            info[k.strip()] = int(nums[0])
            total_kb = info.get("MemTotal", 0)
            avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
            if total_kb > 0:
                return {
                    "total_gb": round(total_kb / (1024 ** 2), 2),
                    "available_gb": round(avail_kb / (1024 ** 2), 2),
                    "used_percent": round(100.0 * (total_kb - avail_kb) / total_kb, 1),
                }
        except Exception:
            pass
    return {}


def _handle_get_system_info(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.permissions import workspace_registry

    disks: List[Dict[str, Any]] = []
    roots: List[str] = []
    if os.name == "nt":
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
            drive_root = f"{letter}:\\"
            if os.path.exists(drive_root):
                roots.append(drive_root)
    else:
        roots.append("/")

    for root in roots[:6]:
        try:
            usage = shutil.disk_usage(root)
            disks.append({
                "mount": root,
                "total_gb": round(usage.total / (1024 ** 3), 2),
                "free_gb": round(usage.free / (1024 ** 3), 2),
                "used_percent": round(100.0 * usage.used / usage.total, 1) if usage.total else 0.0,
            })
        except OSError:
            continue

    folders: Dict[str, Any] = {}
    if args.get("include_folders", True):
        home = Path.home()
        for label, p in (
            ("home", home),
            ("desktop", home / "Desktop"),
            ("documents", home / "Documents"),
            ("downloads", home / "Downloads"),
        ):
            if p.exists() and p.is_dir():
                try:
                    item_count = sum(1 for _ in p.iterdir())
                except OSError:
                    item_count = None
                folders[label] = {"path": str(p), "exists": True, "item_count": item_count}
            else:
                folders[label] = {"path": str(p), "exists": False}

    ollama_online = False
    ollama_models: List[str] = []
    try:
        from backend.intelligence.ollama_service import OllamaService
        models_raw = OllamaService().list_models()
        ollama_online = True
        ollama_models = [str(m.get("name") or "") for m in (models_raw or [])[:8] if m.get("name")]
    except Exception:
        pass

    obs: Dict[str, Any] = {
        "ok": True,
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "python_version": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "memory": _read_memory_telemetry(),
        "disks": disks,
        "full_laptop_access": bool(workspace_registry.get_full_access()),
        "active_workspace": context.get("workspace_path") or workspace_registry.get_active_workspace(),
        "ollama_online": ollama_online,
        "ollama_models": ollama_models,
        "folders": folders,
    }
    return obs, {"system_info": obs}


def _handle_read_document(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent import tools as agent_tools
    from backend.agent.file_content import inspect_document
    from backend.agent.permissions import (
        AgentAction,
        PermissionDeniedError,
        enforce_operation_permission,
        workspace_registry,
    )
    from backend.agent.security import SecurityContainmentError

    raw_path = str(args["path"]).strip()
    ws = context.get("workspace_path") or workspace_registry.get_active_workspace()
    if not ws:
        return {"ok": False, "error_code": "NO_WORKSPACE", "error": "No authorized workspace is active."}, {}

    try:
        target_path, canon_ws = agent_tools._resolve_workspace_scoped_path(raw_path, workspace_path=ws)
        approval_token = None
        if context.get("bound_approval"):
            approval_token = f"read_{secrets.token_urlsafe(16)}"
            workspace_registry.register_approval_token(approval_token)
        decision = enforce_operation_permission(AgentAction.READ, target_path=target_path, approval_token=approval_token)
        resolved_path = decision.resolved_path
        agent_tools._assert_scoped_containment(resolved_path, canon_ws, raw_path)
    except PermissionDeniedError as perm_err:
        return {"ok": False, "error_code": perm_err.code, "error": perm_err.message}, {}
    except SecurityContainmentError as sec_err:
        return {"ok": False, "error_code": sec_err.code, "error": sec_err.message}, {}

    if not os.path.exists(resolved_path) or not os.path.isfile(resolved_path):
        suffix, meta = agent_tools._build_not_found_details(resolved_path, expect_dir=False)
        err_obs: Dict[str, Any] = {
            "ok": False,
            "error_code": "FILE_NOT_FOUND",
            "error": f"File not found: {raw_path}{suffix}",
        }
        for meta_key in ("authorized_roots", "suggested_paths"):
            if meta.get(meta_key):
                err_obs[meta_key] = meta[meta_key]
        return err_obs, {}

    max_pages = int(args.get("max_pages", 8))
    max_rows = int(args.get("max_rows", 25))
    requested_sheet = str(args.get("sheet_name") or "").strip()
    result = inspect_document(resolved_path, max_pages=max_pages, max_rows=max_rows)
    obs = dict(result)
    obs["path"] = resolved_path
    obs["format"] = str(result.get("extension") or os.path.splitext(resolved_path)[1]).lstrip(".")
    if isinstance(result.get("pages"), list):
        obs["pages_extracted"] = len(result["pages"])
    if not result.get("ok"):
        return obs, {"document_preview": obs}
    if requested_sheet and isinstance(obs.get("sheets"), dict):
        matched_sheet = (
            requested_sheet
            if requested_sheet in obs["sheets"]
            else next((k for k in obs["sheets"] if str(k).casefold() == requested_sheet.casefold()), None)
        )
        if matched_sheet is None:
            avail = list(obs.get("sheet_names") or obs["sheets"].keys())
            return {
                "ok": False,
                "error_code": "SHEET_NOT_FOUND",
                "error": f"Sheet '{requested_sheet}' not found. Available sheets: {avail}",
                "sheet_names": avail,
            }, {}
        sheet_data = obs["sheets"].get(matched_sheet) or {}
        obs["active_sheet"] = matched_sheet
        obs["columns"] = sheet_data.get("columns", [])
        obs["sample_rows"] = sheet_data.get("rows", [])
    if isinstance(result.get("content"), str):
        obs["text_preview"] = result["content"][:8000]
    return obs, {"document_preview": obs}


_MAX_WEB_PAGE_BYTES = 250_000
_MAX_WEB_SEARCH_BYTES = 500_000
_WEB_REQUEST_TIMEOUT_SEC = 12
_VOID_HTML_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
})
_IGNORED_HTML_TAGS = frozenset({"script", "style", "noscript", "template", "svg"})
_BLOCK_HTML_TAGS = frozenset({
    "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt",
    "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4",
    "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section",
    "table", "td", "th", "title", "tr", "ul",
})


def _extract_response_charset(resp: Any) -> str:
    headers_obj = getattr(resp, "headers", None)
    if headers_obj is not None:
        if hasattr(headers_obj, "get_content_charset"):
            cs = headers_obj.get_content_charset()
            if cs:
                return str(cs)
        if hasattr(headers_obj, "get"):
            ct = str(headers_obj.get("Content-Type") or "")
            m = re.search(r"charset=([A-Za-z0-9_\-]+)", ct, re.IGNORECASE)
            if m:
                return m.group(1)
    return "utf-8"


def _decode_http_bytes(raw_bytes: bytes, charset: str) -> str:
    try:
        return raw_bytes.decode(charset, errors="replace")
    except LookupError:
        return raw_bytes.decode("utf-8", errors="replace")


def _unwrap_ddg_url(raw_href: str) -> str:
    href = str(raw_href or "").strip()
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    elif href.startswith("/l/?"):
        href = "https://duckduckgo.com" + href
    parsed = urllib.parse.urlparse(href)
    if parsed.path.startswith("/l/") or "uddg=" in parsed.query:
        qs = urllib.parse.parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return uddg[0].strip()
    return href


class _DuckDuckGoHTMLParser(HTMLParser):
    """Stdlib HTML parser extracting {title, url, snippet} items from DuckDuckGo HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: List[Dict[str, str]] = []
        self._ignore_depth = 0
        self._in_title_depth = 0
        self._title_parts: List[str] = []
        self._current_href = ""
        self._in_snippet_depth = 0
        self._snippet_parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        is_void = t in _VOID_HTML_TAGS
        if t in _IGNORED_HTML_TAGS and not is_void:
            self._ignore_depth += 1
            return
        if self._ignore_depth > 0:
            return

        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())

        if self._in_title_depth > 0:
            if not is_void:
                self._in_title_depth += 1
        elif t == "a" and ("result__a" in classes or "result-link" in classes):
            self._in_title_depth = 1
            self._title_parts = []
            self._current_href = _unwrap_ddg_url(attr_map.get("href", ""))

        if self._in_snippet_depth > 0:
            if not is_void:
                self._in_snippet_depth += 1
        elif "result__snippet" in classes or "result-snippet" in classes:
            self._in_snippet_depth = 1
            self._snippet_parts = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _VOID_HTML_TAGS:
            return
        if t in _IGNORED_HTML_TAGS and self._ignore_depth > 0:
            self._ignore_depth -= 1
            return
        if self._ignore_depth > 0:
            return

        if self._in_title_depth > 0:
            self._in_title_depth -= 1
            if self._in_title_depth == 0:
                title = re.sub(r"\s+", " ", "".join(self._title_parts)).strip()
                url = self._current_href
                if title or url:
                    self.results.append({"title": title, "url": url, "snippet": ""})
                self._title_parts = []
                self._current_href = ""

        if self._in_snippet_depth > 0:
            self._in_snippet_depth -= 1
            if self._in_snippet_depth == 0:
                snippet = re.sub(r"\s+", " ", "".join(self._snippet_parts)).strip()
                if self.results and not self.results[-1]["snippet"]:
                    self.results[-1]["snippet"] = snippet
                self._snippet_parts = []

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0:
            return
        if self._in_title_depth > 0:
            self._title_parts.append(data)
        if self._in_snippet_depth > 0:
            self._snippet_parts.append(data)


class _PlainTextHTMLParser(HTMLParser):
    """Stdlib HTML parser that strips tags/scripts/styles into clean readable text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignore_depth = 0
        self._chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in _IGNORED_HTML_TAGS and t not in _VOID_HTML_TAGS:
            self._ignore_depth += 1
        elif self._ignore_depth == 0 and t in _BLOCK_HTML_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _IGNORED_HTML_TAGS and self._ignore_depth > 0:
            self._ignore_depth -= 1
        elif self._ignore_depth == 0 and t in _BLOCK_HTML_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignore_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in raw.splitlines()]
        joined = "\n".join(lines)
        return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _fetch_outbound_url_bytes(
    *,
    tool_name: str,
    target_url: str,
    max_bytes: int,
    accept_header: str,
    network_policy_manager: Any,
    redacted: bool,
) -> Tuple[Optional[bytes], str, str, Optional[Dict[str, Any]]]:
    """Perform bounded urllib.request.urlopen fetch with redirect SSRF check and error/audit handling."""
    from backend.agent.security import redact_secrets

    req = urllib.request.Request(
        target_url,
        headers={
            "User-Agent": "DataPilotOS/2.0 (Privacy-Safe Local Copilot)",
            "Accept": accept_header,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=_WEB_REQUEST_TIMEOUT_SEC) as resp:
            final_url = resp.geturl() if hasattr(resp, "geturl") else target_url
            if final_url and final_url != target_url:
                redir_ok, redir_reason = network_policy_manager.validate_outbound_url(final_url, require_https=True)
                if not redir_ok:
                    network_policy_manager.record_outbound_audit(
                        tool_name,
                        final_url,
                        "blocked",
                        redir_reason,
                        redacted=redacted,
                    )
                    return None, "utf-8", "", {
                        "ok": False,
                        "error_code": "SSRF_BLOCKED",
                        "error": redir_reason,
                    }
            raw_bytes = resp.read(max_bytes)
            charset = _extract_response_charset(resp)
            headers_obj = getattr(resp, "headers", None)
            content_type = (
                str(headers_obj.get("Content-Type") or "").lower()
                if headers_obj and hasattr(headers_obj, "get")
                else ""
            )
            return raw_bytes, charset, content_type, None
    except urllib.error.HTTPError as exc:
        err_msg = redact_secrets(f"{tool_name} HTTP error {exc.code}: {exc.reason}")
        network_policy_manager.record_outbound_audit(
            tool_name,
            target_url,
            "error",
            err_msg,
            redacted=redacted,
        )
        code = "WEB_SEARCH_HTTP_ERROR" if tool_name == "web_search" else "WEB_FETCH_HTTP_ERROR"
        return None, "utf-8", "", {"ok": False, "error_code": code, "error": err_msg}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        err_msg = redact_secrets(f"{tool_name} network error: {exc}")
        network_policy_manager.record_outbound_audit(
            tool_name,
            target_url,
            "error",
            err_msg,
            redacted=redacted,
        )
        code = "WEB_SEARCH_ERROR" if tool_name == "web_search" else "WEB_FETCH_ERROR"
        return None, "utf-8", "", {"ok": False, "error_code": code, "error": err_msg}


def _handle_web_search(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.network_policy import network_policy_manager

    policy = network_policy_manager.get_policy()
    if not policy.get("allow_web_search"):
        network_policy_manager.record_outbound_audit(
            "web_search",
            "https://html.duckduckgo.com/html/",
            "blocked",
            "AIRGAP_BLOCKED",
            redacted=False,
        )
        return {
            "ok": False,
            "error_code": "AIRGAP_BLOCKED",
            "error": (
                "Web search is disabled in 100% Air-Gapped mode. "
                "Enable 'Web Search' in Skills & MCP → Privacy Shield to allow PII-redacted search."
            ),
        }, {}

    query_sent, pii_redacted = network_policy_manager.sanitize_outbound_text(args["query"])
    if not query_sent.strip():
        return {
            "ok": False,
            "error_code": "INVALID_QUERY",
            "error": "Search query cannot be empty after sanitization.",
        }, {}

    search_url = f"https://html.duckduckgo.com/html/?{urllib.parse.urlencode({'q': query_sent})}"
    allowed, reason = network_policy_manager.validate_outbound_url(search_url, require_https=True)
    if not allowed:
        network_policy_manager.record_outbound_audit(
            "web_search",
            search_url,
            "blocked",
            reason,
            redacted=bool(pii_redacted),
        )
        return {
            "ok": False,
            "error_code": "NETWORK_POLICY_BLOCKED",
            "error": reason,
        }, {}

    raw_bytes, charset, _, err_obs = _fetch_outbound_url_bytes(
        tool_name="web_search",
        target_url=search_url,
        max_bytes=_MAX_WEB_SEARCH_BYTES,
        accept_header="text/html,application/xhtml+xml",
        network_policy_manager=network_policy_manager,
        redacted=bool(pii_redacted),
    )
    if err_obs is not None or raw_bytes is None:
        return err_obs or {"ok": False, "error_code": "WEB_SEARCH_ERROR", "error": "Web search failed."}, {}

    html_text = _decode_http_bytes(raw_bytes, charset)
    parser = _DuckDuckGoHTMLParser()
    parser.feed(html_text)
    parser.close()

    max_results = int(args.get("max_results", 5))
    results = [
        {
            "title": item["title"],
            "url": item["url"],
            "snippet": item["snippet"],
        }
        for item in parser.results[:max_results]
    ]

    network_policy_manager.record_outbound_audit(
        "web_search",
        search_url,
        "allowed",
        f"results={len(results)}",
        redacted=bool(pii_redacted),
    )
    obs = {
        "ok": True,
        "query_sent": query_sent,
        "pii_redacted": bool(pii_redacted),
        "results": results,
    }
    return obs, {"web_search": obs}


def _handle_fetch_web_page(args: Dict[str, Any], context: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from backend.agent.network_policy import network_policy_manager

    target_url = str(args["url"]).strip()
    max_chars = int(args.get("max_chars", 4000))

    policy = network_policy_manager.get_policy()
    if not policy.get("allow_web_search"):
        network_policy_manager.record_outbound_audit(
            "fetch_web_page",
            target_url,
            "blocked",
            "AIRGAP_BLOCKED",
            redacted=False,
        )
        return {
            "ok": False,
            "error_code": "AIRGAP_BLOCKED",
            "error": (
                "Web page fetch is disabled in 100% Air-Gapped mode. "
                "Enable 'Web Search' in Skills & MCP → Privacy Shield to allow outbound web access."
            ),
        }, {}

    allowed, reason = network_policy_manager.validate_outbound_url(target_url, require_https=True)
    if not allowed:
        network_policy_manager.record_outbound_audit(
            "fetch_web_page",
            target_url,
            "blocked",
            reason,
            redacted=False,
        )
        return {
            "ok": False,
            "error_code": "SSRF_BLOCKED" if "SSRF" in reason.upper() else "NETWORK_POLICY_BLOCKED",
            "error": reason,
        }, {}

    raw_bytes, charset, content_type, err_obs = _fetch_outbound_url_bytes(
        tool_name="fetch_web_page",
        target_url=target_url,
        max_bytes=_MAX_WEB_PAGE_BYTES + 1,
        accept_header="text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
        network_policy_manager=network_policy_manager,
        redacted=False,
    )
    if err_obs is not None or raw_bytes is None:
        return err_obs or {"ok": False, "error_code": "WEB_FETCH_ERROR", "error": "Web fetch failed."}, {}

    byte_truncated = len(raw_bytes) > _MAX_WEB_PAGE_BYTES
    raw_bytes = raw_bytes[:_MAX_WEB_PAGE_BYTES]

    decoded = _decode_http_bytes(raw_bytes, charset)
    looks_like_html = ("html" in content_type) or (not content_type and "<" in decoded and ">" in decoded)
    if looks_like_html:
        parser = _PlainTextHTMLParser()
        parser.feed(decoded)
        parser.close()
        plain_text = parser.get_text()
    else:
        plain_text = re.sub(r"\n{3,}", "\n\n", decoded).strip()

    char_truncated = len(plain_text) > max_chars
    content = plain_text[:max_chars]
    truncated = bool(byte_truncated or char_truncated)

    network_policy_manager.record_outbound_audit(
        "fetch_web_page",
        target_url,
        "allowed",
        f"chars={len(content)},bytes={len(raw_bytes)},truncated={truncated}",
        redacted=False,
    )
    obs = {
        "ok": True,
        "url": target_url,
        "content": content,
        "truncated": truncated,
    }
    return obs, {"web_page": obs}


# ---------------------------------------------------------------------------
# Catalog Construction, Lookup & Compatibility Class Wrapper
# ---------------------------------------------------------------------------

def _desktop_error(exc: Exception) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return {"ok": False, "error_code": "DESKTOP_REQUEST_REJECTED", "error": str(exc)}, {}


def _handle_list_desktop_windows(args: Dict[str, Any], context: Dict[str, Any]):
    try:
        from backend.desktop.service import desktop_service
        trace_event("tool.delegate", tool="list_desktop_windows", backend=format_target(desktop_service.list_windows))
        windows = desktop_service.list_windows()
        return {"ok": True, "windows": windows}, {"desktop_windows": windows}
    except Exception as exc:
        return _desktop_error(exc)


def _handle_inspect_desktop_window(args: Dict[str, Any], context: Dict[str, Any]):
    try:
        from backend.desktop.service import desktop_service
        run_id = str(context.get("task_id") or context.get("session_id") or "").strip()
        trace_event("tool.delegate", tool="inspect_desktop_window", backend=format_target(desktop_service.inspect))
        result = desktop_service.inspect(args["target"], run_id=run_id)
        return {"ok": True, **result}, {"desktop_observation": result}
    except Exception as exc:
        return _desktop_error(exc)


def _handle_capture_desktop_window(args: Dict[str, Any], context: Dict[str, Any]):
    approval_id = str(context.get("desktop_approval_id") or "")
    if not context.get("bound_approval") or not approval_id:
        return {"ok": False, "error_code": "DESKTOP_APPROVAL_REQUIRED", "error": "Target capture requires exact user approval."}, {}
    try:
        from backend.desktop.service import desktop_service
        run_id = str(context.get("task_id") or context.get("session_id") or "").strip()
        trace_event("tool.delegate", tool="capture_desktop_window", backend=format_target(desktop_service.issue_capture_grant))
        grant = desktop_service.issue_capture_grant(
            args["observation"], run_id=run_id, approval_id=approval_id, approval_verified=True
        )
        supports_vision = ollama_service.model_supports_vision(context.get("model"))
        result = {
            "ok": True,
            "capture_grant": grant,
            "vision_supported": supports_vision,
            "message": "Use the desktop capture bridge once with this exact target grant."
            if supports_vision else "Capture can be previewed locally, but the selected model cannot inspect images.",
        }
        return result, {"target_capture_grant": grant}
    except Exception as exc:
        return _desktop_error(exc)


def _handle_interact_desktop_element(args: Dict[str, Any], context: Dict[str, Any]):
    try:
        from backend.desktop.service import desktop_service
        run_id = str(context.get("task_id") or context.get("session_id") or "").strip()
        trace_event("tool.delegate", tool="interact_desktop_element", backend=format_target(desktop_service.interact))
        result = desktop_service.interact(
            args["action"],
            run_id=run_id,
            approval_verified=bool(context.get("bound_approval")),
            mode=str(context.get("mode") or "act"),
        )
        return {"ok": True, **result}, {"desktop_evidence": result}
    except Exception as exc:
        return _desktop_error(exc)


def _handle_interact_desktop_pointer(args: Dict[str, Any], context: Dict[str, Any]):
    return {
        "ok": False,
        "error_code": "POINTER_PROVIDER_UNAVAILABLE",
        "error": "Physical pointer injection is disabled until an exact target-bound Windows input provider is verified.",
    }, {}


def _handle_wait_for_desktop_state(args: Dict[str, Any], context: Dict[str, Any]):
    try:
        from backend.desktop.service import desktop_service
        run_id = str(context.get("task_id") or context.get("session_id") or "").strip()
        trace_event("tool.delegate", tool="wait_for_desktop_state", backend=format_target(desktop_service.wait))
        result = desktop_service.wait(args, run_id=run_id)
        return {"ok": True, **result}, {"desktop_wait": result}
    except Exception as exc:
        return _desktop_error(exc)

def _build_catalog() -> Dict[str, CopilotToolSpec]:
    specs = [
        CopilotToolSpec("list_datasets", "List all connected datasets and identify the active dataset.", ListDatasetsArgs, "read_only", "discovery", _handle_list_datasets, is_core=True),
        CopilotToolSpec("switch_dataset", "Switch the active dataset to another connected dataset_id.", SwitchDatasetArgs, "read_only", "discovery", _handle_switch_dataset, is_core=False),
        CopilotToolSpec("connect_dataset", "Connect and profile a local dataset file (.csv, .xlsx, .parquet, .json, .sqlite) into DataPilot.", ConnectDatasetArgs, "mutating", "discovery", _handle_connect_dataset, is_core=False),
        CopilotToolSpec("join_datasets", "Join or merge two connected datasets (inner, left, right, outer) on shared or mapped key columns and register the result.", JoinDatasetsArgs, "mutating", "discovery", _handle_join_datasets, is_core=False),
        CopilotToolSpec("profile_dataset", "Inspect active dataset schema, column types, missing counts, numeric ranges, and top categories.", ProfileDatasetArgs, "read_only", "discovery", _handle_profile_dataset, requires_dataset=True, is_core=True),
        CopilotToolSpec("query_sql", "Run a read-only DuckDB SELECT/WITH SQL query against table 'active_dataset'.", QuerySQLArgs, "read_only", "sql", _handle_query_sql, requires_dataset=True, is_core=True),
        CopilotToolSpec("aggregate_or_group", "Group active dataset by dimensions and compute sum, mean, count, min, max, or median.", AggregateOrGroupArgs, "read_only", "sql", _handle_aggregate_or_group, requires_dataset=True, is_core=True),
        CopilotToolSpec("pivot_table", "Build a 2D pivot table or cross-tabulation with row/column groupings, aggregations (sum, mean, count, min, max, median), and totals.", PivotTableArgs, "read_only", "analysis", _handle_pivot_table, requires_dataset=True, is_core=False),
        CopilotToolSpec("filter_and_sort", "Filter rows using structured conditions and optionally sort and limit rows.", FilterAndSortArgs, "read_only", "sql", _handle_filter_and_sort, requires_dataset=True, is_core=False),
        CopilotToolSpec("clean_nulls", "Clean active dataset (drop missing/duplicates, impute mean/median/mode/constant, clip IQR).", CleanNullsArgs, "mutating", "cleaning", _handle_clean_nulls, requires_dataset=True, is_core=True),
        CopilotToolSpec("transform_features", "Engineer/transform features (standardize, minmax, one-hot, log, yeo-johnson, lags, rolling).", TransformFeaturesArgs, "mutating", "cleaning", _handle_transform_features, requires_dataset=True, is_core=False),
        CopilotToolSpec("diagnose_missingness", "Diagnose MCAR/MAR missingness mechanisms and optionally apply group-stratified imputation.", DiagnoseMissingnessArgs, "mutating", "cleaning", _handle_diagnose_missingness, requires_dataset=True, is_core=False),
        CopilotToolSpec("run_statistical_analysis", "Run EDA, correlations, hypothesis tests, anomaly detection, clustering, PCA, survival, A/B tests, Simpson's paradox, or sessionization.", RunStatisticalAnalysisArgs, "read_only", "analysis", _handle_run_statistical_analysis, requires_dataset=True, is_core=True),
        CopilotToolSpec("forecast_timeseries", "Forecast a numeric time series using naive, autoreg, ARIMA, or SARIMAX with holdout evaluation.", ForecastTimeseriesArgs, "read_only", "analysis", _handle_forecast_timeseries, requires_dataset=True, is_core=False),
        CopilotToolSpec("train_automl", "Train and evaluate supervised ML or AutoML models with automatic target leakage verification.", TrainAutoMLArgs, "mutating", "ml", _handle_train_automl, requires_dataset=True, is_core=False),
        CopilotToolSpec("predict_with_model", "Run inference/scoring using a trained ML model on active dataset or input rows, optionally saving predictions to a new column.", PredictWithModelArgs, "mutating", "ml", _handle_predict_with_model, is_core=False),
        CopilotToolSpec("generate_chart", "Generate a validated chart (bar, line, scatter, histogram, box, heatmap, pie) from dataset columns.", GenerateChartArgs, "read_only", "analysis", _handle_generate_chart, requires_dataset=True, is_core=True),
        CopilotToolSpec("audit_pii", "Scan dataset columns for PII, tokenize sensitive columns, or retrieve PII audit ledger.", AuditPIIArgs, "mutating", "governance", _handle_audit_pii, is_core=False),
        CopilotToolSpec("reconcile_folder", "Reconcile and summarize multiple tabular export files in a local folder.", ReconcileFolderArgs, "read_only", "governance", _handle_reconcile_folder, is_core=False),
        CopilotToolSpec("generate_report", "Generate a governed analytical evidence report for the active dataset.", GenerateReportArgs, "read_only", "governance", _handle_generate_report, requires_dataset=True, is_core=False),
        CopilotToolSpec("export_dataset", "Atomically export the active dataset to .csv, .xlsx, .parquet, or .json inside the authorized workspace with SHA-256 checksum.", ExportDatasetArgs, "mutating", "governance", _handle_export_dataset, requires_dataset=True, requires_workspace=True, is_core=False),
        CopilotToolSpec("export_receipt", "Verify and export cryptographic HMAC ExecutionReceipt as JSON or HTML audit badge.", ExportReceiptArgs, "read_only", "governance", _handle_export_receipt, is_core=False),
        CopilotToolSpec("list_directory", "List files and folders on any authorized drive, directory path (e.g. D:\\projects, C:\\Users\\..., Desktop), or active workspace, returning separate folder/file counts and names.", WsListDirectoryArgs, "read_only", "workspace", _make_ws_handler("list_directory", is_mutating=False), requires_workspace=True),
        CopilotToolSpec("read_file", "Read lines from a file inside the authorized workspace.", WsReadFileArgs, "read_only", "workspace", _make_ws_handler("read_file", is_mutating=False), requires_workspace=True),
        CopilotToolSpec("get_file_metadata", "Inspect bounded metadata, fingerprint, format and hash status for a file inside authorized scope.", WsGetFileMetadataArgs, "read_only", "workspace", _make_ws_handler("get_file_metadata", is_mutating=False), requires_workspace=True),
        CopilotToolSpec("search_files", "Find files matching a filename glob pattern or substring inside any authorized directory (e.g. Downloads, Desktop, D:\\projects, or active workspace).", WsSearchFilesArgs, "read_only", "workspace", _make_ws_handler("search_files", is_mutating=False), requires_workspace=True),
        CopilotToolSpec("search_file_contents", "Search text matches across workspace files.", WsSearchContentsArgs, "read_only", "workspace", _make_ws_handler("search_file_contents", is_mutating=False), requires_workspace=True),
        CopilotToolSpec("inspect_project_structure", "Inspect project manifests, dependencies, and entry points in the workspace.", WsInspectProjectArgs, "read_only", "workspace", _make_ws_handler("inspect_project_structure", is_mutating=False), requires_workspace=True),
        CopilotToolSpec("trace_code_relationships", "Trace symbol definitions, imports, and call sites in the workspace.", WsTraceCodeArgs, "read_only", "workspace", _make_ws_handler("trace_code_relationships", is_mutating=False), requires_workspace=True),
        CopilotToolSpec("get_diff", "Preview a unified diff between an existing workspace file and proposed content.", WsGetDiffArgs, "read_only", "workspace", _make_ws_handler("get_diff", is_mutating=False), requires_workspace=True),
        CopilotToolSpec("read_document", "Read and inspect .pdf text, .xlsx/.xls sheets and rows, or .parquet schemas inside authorized scope.", ReadDocumentArgs, "read_only", "workspace", _handle_read_document, requires_workspace=True),
        CopilotToolSpec("create_file", "Create a new file inside the authorized workspace.", WsCreateFileArgs, "mutating", "workspace", _make_ws_handler("create_file", is_mutating=True), requires_workspace=True),
        CopilotToolSpec("create_directory", "Create a new folder/directory inside the authorized workspace.", WsCreateDirectoryArgs, "mutating", "workspace", _make_ws_handler("create_directory", is_mutating=True), requires_workspace=True),
        CopilotToolSpec("apply_file_patch", "Update an existing file inside the authorized workspace.", WsApplyPatchArgs, "mutating", "workspace", _make_ws_handler("apply_file_patch", is_mutating=True), requires_workspace=True),
        CopilotToolSpec("ws_edit_file", "Surgically replace an exact unique target text block in an existing workspace file.", WsEditFileArgs, "mutating", "workspace", _make_ws_handler("ws_edit_file", is_mutating=True), requires_workspace=True),
        CopilotToolSpec("execute_command", "Run a shell/test command inside the authorized workspace.", WsExecuteCommandArgs, "mutating", "workspace", _make_ws_handler("execute_command", is_mutating=True), requires_workspace=True),
        CopilotToolSpec("delete_file", "Move a file or directory into recoverable quarantine. Always requires explicit user approval; permanent purge is separate.", WsDeleteFileArgs, "mutating", "workspace", _make_ws_handler("delete_file", is_mutating=True), requires_workspace=True, is_destructive=True),
        CopilotToolSpec("move_file", "Move or rename a file/directory.", WsMoveFileArgs, "mutating", "workspace", _make_ws_handler("move_file", is_mutating=True), requires_workspace=True),
        CopilotToolSpec("run_python", "Execute safe pure Python calculation, math, finance, date, regex, or read-only pandas/numpy/scipy analysis (df = active_dataset).", RunPythonArgs, "read_only", "analysis", _handle_run_python, is_core=True),
        CopilotToolSpec("get_system_info", "Inspect laptop OS, CPU cores, RAM usage, disk free space, Ollama models, and Desktop/Documents/Downloads folder paths.", GetSystemInfoArgs, "read_only", "system", _handle_get_system_info, is_core=False),
        CopilotToolSpec("restart_backend", "Restart the DataPilot backend process after the current response (desktop app only).", RestartBackendArgs, "mutating", "system", _handle_restart_backend),
        CopilotToolSpec("manage_steps", "Create or update a dynamic 1..N stage task checklist with step titles and statuses.", ManageStepsArgs, "read_only", "workflow", _handle_manage_steps, is_core=True),
        CopilotToolSpec("discover_tools", "Search all catalog and configured MCP tools by capability query and activate matches.", DiscoverToolsArgs, "read_only", "workflow", _handle_discover_tools, is_core=True),
        CopilotToolSpec("ask_user_clarification", "Ask the user a focused clarification question with optional choices when inputs are ambiguous.", AskUserClarificationArgs, "read_only", "workflow", _handle_ask_user_clarification, is_core=True),
        CopilotToolSpec("list_skills", "List available built-in, plugin, and workspace skills.", ListSkillsArgs, "read_only", "skills", _handle_list_skills),
        CopilotToolSpec("load_skill", "Load full SKILL.md instructions for an available skill by name.", LoadSkillArgs, "read_only", "skills", _handle_load_skill),
        CopilotToolSpec("invoke_subagent", "Run 1..4 isolated parallel subagent workers for independent read-only or non-overlapping tasks.", InvokeSubagentArgs, "mutating", "orchestration", _handle_invoke_subagent),
        CopilotToolSpec("manage_subagents", "List, inspect status of, send a message to, or cancel active/recent subagent runs.", ManageSubagentsArgs, "mutating", "orchestration", _handle_manage_subagents),
        CopilotToolSpec("manage_background_task", "Start, inspect status, send input, stop, or list workspace background processes.", ManageBackgroundTaskArgs, "mutating", "workspace", _handle_manage_background_task, requires_workspace=True),
        CopilotToolSpec("mcp_tool", "List MCP servers/tools/resources, read resources, or call an allowed MCP tool.", McpToolArgs, "mutating", "mcp", _handle_mcp_tool),
        CopilotToolSpec("web_search", "Search the public web via DuckDuckGo with automatic PII and secret redaction (requires Privacy Shield Web Search enabled).", WebSearchArgs, "read_only", "web", _handle_web_search, is_core=False),
        CopilotToolSpec("fetch_web_page", "Fetch and extract clean plain text from a public HTTPS web page with SSRF protection (requires Privacy Shield Web Search enabled).", FetchWebPageArgs, "read_only", "web", _handle_fetch_web_page, is_core=False),
        CopilotToolSpec("list_desktop_windows", "List controllable top-level desktop windows with exact process identity and physical bounds.", ListDesktopWindowsArgs, "read_only", "desktop", _handle_list_desktop_windows, is_core=False),
        CopilotToolSpec("inspect_desktop_window", "Inspect one exact desktop target through Windows UI Automation and return its accessible element tree.", InspectDesktopWindowArgs, "read_only", "desktop", _handle_inspect_desktop_window, is_core=False),
        CopilotToolSpec("capture_desktop_window", "Issue a one-use grant to capture only the exact inspected target window; never substitutes the whole screen.", CaptureDesktopWindowArgs, "mutating", "desktop", _handle_capture_desktop_window, is_core=False, is_destructive=True),
        CopilotToolSpec("interact_desktop_element", "Perform one UI Automation pattern action on an exact observed element and verify its postcondition.", InteractDesktopElementArgs, "mutating", "desktop", _handle_interact_desktop_element, is_core=False, is_destructive=True),
        CopilotToolSpec("interact_desktop_pointer", "Use target-relative physical input only when UI Automation cannot act; requires exact strong approval.", InteractDesktopPointerArgs, "mutating", "desktop", _handle_interact_desktop_pointer, is_core=False, is_destructive=True),
        CopilotToolSpec("wait_for_desktop_state", "Wait for a verified UI Automation state on the exact desktop target.", WaitForDesktopStateArgs, "read_only", "desktop", _handle_wait_for_desktop_state, is_core=False),
    ]
    return {s.name: s for s in specs}


COPILOT_TOOL_CATALOG: Dict[str, CopilotToolSpec] = _build_catalog()


def get_copilot_tool_spec(name: str) -> Optional[CopilotToolSpec]:
    return COPILOT_TOOL_CATALOG.get(str(name or "").strip())


def is_mutating_tool_call(name: str, arguments: Optional[Dict[str, Any]] = None) -> bool:
    """Resolve effective side-effect level per call (supports read-only vs mutating sub-actions)."""
    spec = get_copilot_tool_spec(name)
    if spec is None:
        return True
    args = arguments or {}
    if name == "audit_pii":
        return str(args.get("action", "scan")).strip().lower() == "tokenize"
    if name == "diagnose_missingness":
        action = str(args.get("action", "diagnose")).strip().lower()
        return bool(args.get("impute", False)) or action in {"impute", "diagnose_and_impute"}
    if name == "manage_background_task":
        action = str(args.get("action", "status")).strip().lower()
        return action not in {"status", "list"}
    if name == "manage_subagents":
        action = str(args.get("action", "status")).strip().lower()
        return action not in {"status", "list"}
    if name == "mcp_tool":
        action = str(args.get("action", "list_servers")).strip().lower()
        return action not in {"list_servers", "list_tools", "list_resources", "read_resource"}
    if name == "predict_with_model":
        return bool(args.get("save_to_active_dataset", False))
    if name == "invoke_subagent":
        if bool(args.get("allow_mutations", False)):
            return True
        raw_tasks = args.get("tasks")
        if isinstance(raw_tasks, list):
            return any(isinstance(t, dict) and bool(t.get("allow_mutations", False)) for t in raw_tasks)
        return False
    return spec.side_effect_level == "mutating"


def is_destructive_tool_call(name: str) -> bool:
    """Destructive calls always take the explicit approval path, even under act/autonomous mode."""
    spec = get_copilot_tool_spec(name)
    return bool(spec and spec.is_destructive)


def _compact_tool_parameters(params: Dict[str, Any]) -> Dict[str, Any]:
    """Strip verbose prose descriptions from tool JSON schemas while preserving types, enums, and required fields."""
    if not isinstance(params, dict):
        return params
    out: Dict[str, Any] = {}
    for k, v in params.items():
        if k in ("description", "title", "additionalProperties", "default"):
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {
                prop_name: _compact_tool_parameters(prop_schema)
                if isinstance(prop_schema, dict)
                else prop_schema
                for prop_name, prop_schema in v.items()
            }
        elif isinstance(v, dict):
            out[k] = _compact_tool_parameters(v)
        elif isinstance(v, list):
            out[k] = [_compact_tool_parameters(item) if isinstance(item, dict) else item for item in v]
        else:
            out[k] = v
    return out


def _compact_tool_description(text: str, max_chars: int = 60) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= max_chars:
        return clean
    first_sentence = clean.split(". ", 1)[0].strip()
    if 12 <= len(first_sentence) <= max_chars:
        return first_sentence.rstrip(".") + "."
    return clean[: max_chars - 3].rstrip() + "..."


def build_ollama_tool_schemas(specs: List[CopilotToolSpec], compact: bool = False) -> List[Dict[str, Any]]:
    from modules.capability_registry import CapabilityRegistry
    defs: List[Dict[str, Any]] = []
    for spec in specs:
        raw_schema = spec.args_model.model_json_schema()
        flat_params = CapabilityRegistry.flatten_schema_for_ollama(raw_schema)
        desc = _compact_tool_description(spec.description) if compact else spec.description
        params = _compact_tool_parameters(flat_params) if compact else flat_params
        defs.append({
            "type": "function",
            "function": {
                "name": spec.name,
                "description": desc,
                "parameters": params,
            },
        })
    return defs


_TOOL_DEPENDENCIES: Dict[str, List[str]] = {
    "train_automl": ["profile_dataset", "diagnose_missingness"],
    "forecast_timeseries": ["profile_dataset"],
    "clean_nulls": ["profile_dataset", "diagnose_missingness"],
    "transform_features": ["profile_dataset"],
    "run_statistical_analysis": ["profile_dataset"],
    "query_sql": ["profile_dataset"],
}


CORE_COPILOT_TOOL_NAMES: Tuple[str, ...] = (
    "list_datasets",
    "switch_dataset",
    "connect_dataset",
    "profile_dataset",
    "query_sql",
    "aggregate_or_group",
    "generate_chart",
    "read_file",
    "read_document",
    "list_directory",
    "search_files",
    "search_content",
    "create_file",
    "edit_file",
    "execute_command",
    "get_system_info",
    "run_python",
    "discover_tools",
    "load_skill",
    "manage_steps",
    "ask_user_clarification",
)


def get_core_copilot_tools(
    *,
    has_dataset: bool,
    has_workspace: bool,
) -> List[CopilotToolSpec]:
    """Return essential core tool specs for Turn-1 context efficiency; extra tools load on-demand via discover_tools."""
    active_by_name = {
        spec.name: spec
        for spec in get_active_copilot_tools(has_dataset=has_dataset, has_workspace=has_workspace)
    }
    return [active_by_name[name] for name in CORE_COPILOT_TOOL_NAMES if name in active_by_name]


def get_active_copilot_tools(
    *,
    has_dataset: bool,
    has_workspace: bool,
) -> List[CopilotToolSpec]:
    """Return all active tool specs eligible for the active dataset/workspace without heuristic filtering."""
    eligible: List[CopilotToolSpec] = []
    for spec in COPILOT_TOOL_CATALOG.values():
        if spec.requires_dataset and not has_dataset:
            continue
        if spec.requires_workspace and not has_workspace:
            continue
        eligible.append(spec)
    return eligible


def select_copilot_tools(
    query: str = "",
    *,
    has_dataset: bool,
    has_workspace: bool,
    max_tools: Optional[int] = 14,
    extra_tools: Optional[List[str]] = None,
    include_all: bool = False,
) -> List[CopilotToolSpec]:
    """Select core and query-matched tools, or return all eligible tools when uncapped."""
    eligible = get_active_copilot_tools(
        has_dataset=has_dataset,
        has_workspace=has_workspace,
    )
    if include_all or max_tools is None:
        return eligible

    from sklearn.feature_extraction.text import TfidfVectorizer

    effective_cap = max(1, int(max_tools or 14))
    if len(eligible) <= effective_cap:
        return eligible

    eligible_by_name = {s.name: s for s in eligible}
    core_pinned_names = (
        "profile_dataset",
        "query_sql",
        "read_file",
        "ws_edit_file",
    )
    secondary_pinned_names = (
        "run_python",
        "search_file_contents",
        "execute_command",
        "manage_steps",
        "discover_tools",
    )

    selected: List[CopilotToolSpec] = []
    seen: set[str] = set()

    # 1. Pin essential core tools unconditionally, reserving room for explicit query-matched boosts
    q_lower = str(query or "").lower()
    wants_calc = bool(re.search(r"\b(calc|calculate|compound|interest|math|python|formula|equation|compute|percent|percentage|emi|roi|stddev|variance|prime|factorial|regex|json|date)\b", q_lower))
    wants_folder_nav = has_workspace and bool(re.search(
        r"(?:(?<![A-Za-z0-9_])[A-Za-z]:(?:[\\/]|(?=\s|$|[\"'.,;)]))|(?<![A-Za-z0-9_])[A-Za-z][\\/][^\s]+|\b[A-Za-z]\s+drive\b|\b(?:desktop|downloads|documents|folder|folders|dir|directory|mkdir|create folder|new folder)\b)",
        q_lower,
    ))
    wants_mkdir = bool(re.search(
        r"\b(?:mkdir|create\s+(?:a\s+)?(?:new\s+)?(?:folder|dir|directory)|new\s+folder|make\s+(?:a\s+)?(?:new\s+)?(?:folder|dir|directory)|(?:folder|dir|directory)\s+(?:create|banao|bana|banani|banana))\b",
        q_lower,
    ))

    for pname in core_pinned_names:
        if len(selected) >= effective_cap:
            break
        pspec = eligible_by_name.get(pname)
        if pspec is not None and pspec.name not in seen:
            selected.append(pspec)
            seen.add(pspec.name)

    if wants_calc and len(selected) < effective_cap:
        py_spec = eligible_by_name.get("run_python")
        if py_spec is not None and py_spec.name not in seen:
            selected.append(py_spec)
            seen.add(py_spec.name)

    if wants_folder_nav:
        folder_tools = ("list_directory", "search_files", "create_directory") if wants_mkdir else ("list_directory", "search_files")
        for folder_tool in folder_tools:
            fspec = eligible_by_name.get(folder_tool)
            if fspec is not None and fspec.name not in seen and len(selected) < effective_cap:
                selected.append(fspec)
                seen.add(fspec.name)

    if re.search(r"\b(laptop|system|ram|disk|cpu|memory|storage|specs|drive)\b", q_lower):
        sys_spec = eligible_by_name.get("get_system_info")
        if sys_spec is not None and sys_spec.name not in seen and len(selected) < effective_cap:
            selected.append(sys_spec)
            seen.add(sys_spec.name)
    if has_workspace and re.search(r"\b(pdf|xlsx|xls|excel|parquet|workbook|sheet|document)\b|\.pdf\b|\.xlsx?\b|\.parquet\b", q_lower):
        doc_spec = eligible_by_name.get("read_document")
        if doc_spec is not None and doc_spec.name not in seen and len(selected) < effective_cap:
            selected.append(doc_spec)
            seen.add(doc_spec.name)
    for kw_pattern, boost_tools in (
        (r"\b(join|merge|combine|compare)\b", ("join_datasets", "list_datasets")),
        (r"\b(export|save\s+csv|save\s+xlsx|save\s+parquet|save\s+json)\b", ("export_dataset",)),
        (r"\b(pivot|crosstab|cross-tab|matrix)\b", ("pivot_table",)),
        (r"\b(histogram|box|boxplot|heatmap|pie)\b", ("generate_chart",)),
        (r"\b(predict|predictions?|score|scoring|inference)\b", ("predict_with_model",)),
    ):
        if re.search(kw_pattern, q_lower):
            for bt_name in boost_tools:
                bspec = eligible_by_name.get(bt_name)
                if bspec is not None and bspec.name not in seen and len(selected) < effective_cap:
                    selected.append(bspec)
                    seen.add(bspec.name)

    for pname in secondary_pinned_names:
        if len(selected) >= effective_cap:
            break
        if pname == "run_python" and has_dataset and effective_cap < 8 and not wants_calc:
            continue
        pspec = eligible_by_name.get(pname)
        if pspec is not None and pspec.name not in seen:
            selected.append(pspec)
            seen.add(pspec.name)

    if effective_cap >= 15:
        for pname in (
            "list_directory",
            "search_files",
            "get_file_metadata",
            "get_system_info",
            "aggregate_or_group",
        ):
            if len(selected) >= effective_cap:
                break
            pspec = eligible_by_name.get(pname)
            if pspec is not None and pspec.name not in seen:
                selected.append(pspec)
                seen.add(pspec.name)

    core_priority: List[CopilotToolSpec] = [s for s in eligible if s.is_core and s.name not in seen]
    if has_workspace:
        for ws_core in ("list_directory", "create_file", "apply_file_patch"):
            ws_spec = eligible_by_name.get(ws_core)
            if ws_spec is not None and ws_spec not in core_priority and ws_spec.name not in seen:
                core_priority.append(ws_spec)

    # 2. Score eligible tools via TF-IDF + capability registry bridge
    docs = [f"{s.name} {s.category} {s.description} {' '.join(s.args_model.model_fields.keys())}" for s in eligible]
    ranked_specs: List[CopilotToolSpec] = []
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")
        mat = vec.fit_transform(docs + [str(query or "")])
        scores = (mat[:-1] @ mat[-1].T).toarray().ravel().tolist()
        ranked_pairs = sorted(zip(scores, eligible), key=lambda item: (-item[0], item[1].name))
        ranked_specs = [spec for score, spec in ranked_pairs if score > 0]
    except Exception:
        ranked_specs = []

    try:
        from modules.capability_registry import capability_registry
        cap_specs = capability_registry.select_planner_tools(query=query, limit=6, has_dataset=has_dataset)
        bridge_map = {
            "train_model": "train_automl",
            "forecast_series": "forecast_timeseries",
            "group_data": "aggregate_or_group",
            "filter_data": "filter_and_sort",
            "clean_data": "clean_nulls",
            "diagnose_missingness": "diagnose_missingness",
            "survival_analysis": "run_statistical_analysis",
            "ab_experiment": "run_statistical_analysis",
            "simpson_paradox_check": "run_statistical_analysis",
            "sessionize_events": "run_statistical_analysis",
            "statistical_test": "run_statistical_analysis",
            "correlate_data": "run_statistical_analysis",
            "detect_anomalies": "run_statistical_analysis",
            "cluster_data": "run_statistical_analysis",
            "pca_analysis": "run_statistical_analysis",
        }
        bridged: List[CopilotToolSpec] = []
        for c in cap_specs:
            mapped = bridge_map.get(c.name)
            if mapped and mapped in eligible_by_name:
                mspec = eligible_by_name[mapped]
                if mspec not in bridged:
                    bridged.append(mspec)
        ranked_specs = bridged + [s for s in ranked_specs if s not in bridged]
    except Exception:
        pass

    # 3. Fill remaining slots up to effective_cap with TF-IDF matches (+ required dependencies)
    for spec in ranked_specs:
        if len(selected) >= effective_cap:
            break
        if spec.name not in seen:
            selected.append(spec)
            seen.add(spec.name)
            for dep_name in _TOOL_DEPENDENCIES.get(spec.name, []):
                dep_spec = eligible_by_name.get(dep_name)
                if dep_spec is not None and dep_name not in seen and len(selected) < effective_cap:
                    selected.append(dep_spec)
                    seen.add(dep_name)

    # 4. Fill any unused slots up to effective_cap with remaining core_priority and eligible tools
    for spec in core_priority + eligible:
        if len(selected) >= effective_cap:
            break
        if spec.name not in seen:
            selected.append(spec)
            seen.add(spec.name)

    # 5. Append mid-run discovered tools (and their dependencies) without truncation
    extra_names: List[str] = list(extra_tools or [])
    for e_name in list(extra_names):
        extra_names.extend(_TOOL_DEPENDENCIES.get(e_name, []))
    for dep_name in extra_names:
        dep_spec = eligible_by_name.get(dep_name)
        if dep_spec is not None and dep_name not in seen:
            selected.append(dep_spec)
            seen.add(dep_name)
    return selected


def validate_and_execute_copilot_tool(
    name: str,
    raw_arguments: Any,
    context: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Strictly validate tool name & Pydantic arguments, enforce domain/dataset checks,
    and execute the DataPilot tool handler.
    Returns (llm_observation_dict, ui_artifacts_dict).
    """
    spec = get_copilot_tool_spec(name)
    if spec is None:
        msg = f"Unknown tool '{name}'. Use only declared tools."
        trace_event(
            "tool.rejected",
            level=logging.WARNING,
            tool=name,
            code="UNKNOWN_TOOL",
            origin=resolve_origin(target=validate_and_execute_copilot_tool),
            msg=msg,
        )
        return {
            "ok": False,
            "error_code": "UNKNOWN_TOOL",
            "error": msg,
        }, {}

    if not isinstance(raw_arguments, dict):
        msg = f"Arguments for '{name}' must be a JSON object, got {type(raw_arguments).__name__}."
        trace_event(
            "tool.rejected",
            level=logging.WARNING,
            tool=name,
            code="INVALID_ARGUMENTS",
            origin=resolve_origin(target=spec.handler),
            msg=msg,
        )
        return {
            "ok": False,
            "error_code": "INVALID_ARGUMENTS",
            "error": msg,
        }, {}

    try:
        validated = spec.args_model.model_validate(raw_arguments)
    except Exception as exc:
        msg = f"Invalid arguments for '{name}': {exc}"
        trace_event(
            "tool.rejected",
            level=logging.WARNING,
            tool=name,
            code="SCHEMA_VALIDATION_ERROR",
            origin=resolve_origin(exc, spec.handler),
            msg=msg,
        )
        return {
            "ok": False,
            "error_code": "SCHEMA_VALIDATION_ERROR",
            "error": msg,
        }, {}

    args_dict = validated.model_dump(mode="python")
    target = format_target(spec.handler)
    trace_event("tool.handler", level=logging.DEBUG, tool=name, target=target, args=sanitize_for_trace(args_dict))
    try:
        result, artifacts = spec.handler(args_dict, context)
        if isinstance(result, dict) and not result.get("ok"):
            if result.get("error_code") == "COLUMN_NOT_FOUND" and "available_columns" not in result:
                _, ctx_df, _ = _get_active_context_df(context)
                if isinstance(ctx_df, pd.DataFrame) and len(ctx_df.columns) > 0:
                    arg_tokens: List[str] = []
                    for val in args_dict.values():
                        if isinstance(val, str):
                            arg_tokens.append(val)
                        elif isinstance(val, list):
                            arg_tokens.extend(str(item) for item in val if isinstance(item, str))
                    similar_cols = _extract_column_suggestions(
                        ctx_df,
                        err_msg=str(result.get("error") or ""),
                        raw_tokens=arg_tokens,
                    )
                    result["available_columns"] = list(ctx_df.columns)
                    if similar_cols:
                        result["similar_columns"] = similar_cols
                        result["hint"] = (
                            f"Verify column names against available_columns (closest matches: {similar_cols}). "
                            "Use double quotes for columns with spaces."
                        )
            trace_event(
                "tool.handler_error",
                level=logging.WARNING,
                tool=name,
                target=target,
                code=result.get("error_code"),
                origin=result.get("origin") or resolve_origin(target=spec.handler),
                msg=result.get("error"),
            )
        return result, artifacts
    except Exception as exc:
        err_origin = resolve_origin(exc, spec.handler)
        logger.error(
            "Copilot tool '%s' raised unhandled error (%s) at %s: %s",
            name,
            type(exc).__name__,
            err_origin or "unknown",
            sanitize_for_trace(str(exc), max_len=240),
        )
        trace_event(
            "tool.exception",
            level=logging.ERROR,
            tool=name,
            target=target,
            exc=type(exc).__name__,
            origin=err_origin,
            msg=str(exc),
        )
        return {
            "ok": False,
            "error_code": "TOOL_EXECUTION_ERROR",
            "error": f"Execution failed for '{name}': {exc}",
        }, {}


class CopilotToolCatalog:
    """Object-oriented view over COPILOT_TOOL_CATALOG supporting CopilotToolContext callers."""

    def get(self, name: str) -> Optional[CopilotToolSpec]:
        return get_copilot_tool_spec(name)

    def list_specs(self) -> List[CopilotToolSpec]:
        return list(COPILOT_TOOL_CATALOG.values())

    def list_core_specs(
        self,
        has_dataset: bool = False,
        has_workspace: bool = True,
    ) -> List[CopilotToolSpec]:
        """Return essential core tool specs; specialized tools load dynamically via discover_tools."""
        return get_core_copilot_tools(
            has_dataset=has_dataset,
            has_workspace=has_workspace,
        )

    def list_active_specs(
        self,
        has_dataset: bool = False,
        has_workspace: bool = True,
    ) -> List[CopilotToolSpec]:
        """Return all active tool specs for the current dataset/workspace without keyword or TF-IDF filtering."""
        return get_active_copilot_tools(
            has_dataset=has_dataset,
            has_workspace=has_workspace,
        )

    def is_mutating(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> bool:
        return is_mutating_tool_call(tool_name, arguments)

    def get_ollama_tools(
        self,
        has_dataset: bool,
        has_workspace: bool = True,
        query: str = "",
        max_tools: Optional[int] = None,
        include_all: bool = False,
    ) -> List[Dict[str, Any]]:
        if include_all or max_tools is None:
            specs = self.list_active_specs(
                has_dataset=has_dataset,
                has_workspace=has_workspace,
            )
        else:
            specs = select_copilot_tools(
                query=query,
                has_dataset=has_dataset,
                has_workspace=has_workspace,
                max_tools=max_tools,
            )
        return build_ollama_tool_schemas(specs, compact=len(specs) > 16)

    def execute(self, tool_name: str, arguments: Optional[Dict[str, Any]], ctx: CopilotToolContext) -> Dict[str, Any]:
        clean_args = arguments or {}
        spec = get_copilot_tool_spec(tool_name)
        source_native_tools = {"profile_dataset", "aggregate_or_group", "filter_and_sort"}
        if (
            ctx.dataset_storage_mode == "source_backed"
            and spec is not None
            and spec.requires_dataset
            and tool_name not in source_native_tools
        ):
            msg = (
                f"Tool '{tool_name}' requires an in-memory DataFrame for this source-backed dataset. "
                "Use preview/profile/filter/aggregate, select fewer columns, or explicitly approve a safe materialization budget."
            )
            trace_event(
                "tool.rejected",
                level=logging.WARNING,
                tool=tool_name,
                code="MATERIALIZATION_APPROVAL_REQUIRED",
                origin=resolve_origin(target=spec.handler),
                msg=msg,
            )
            return {
                "ok": False,
                "error_code": "MATERIALIZATION_APPROVAL_REQUIRED",
                "error": msg,
            }
        if ctx.mode == "plan" and self.is_mutating(tool_name, clean_args):
            msg = f"Tool '{tool_name}' modifies state or runs modeling and is gated in Plan mode."
            trace_event(
                "tool.rejected",
                level=logging.WARNING,
                tool=tool_name,
                code="PLAN_MODE_MUTATION_BLOCKED",
                origin=resolve_origin(target=spec.handler if spec else None),
                msg=msg,
            )
            return {
                "ok": False,
                "gated_in_plan": True,
                "requires_approval": True,
                "tool": tool_name,
                "arguments": clean_args,
                "error": msg,
            }

        exec_ctx: Dict[str, Any] = {
            "task_id": ctx.task_id or ctx.session_id or "copilot",
            "df": ctx.df,
            "dataset_id": ctx.dataset_id,
            "dataset_name": ctx.dataset_name or "active_dataset",
            "workspace_path": ctx.workspace_root,
            "source_authorization": ctx.source_authorization,
            "act_approved": ctx.mode == "act",
        }
        obs, artifacts = validate_and_execute_copilot_tool(tool_name, clean_args, exec_ctx)

        # Sync mutated state back onto CopilotToolContext
        if isinstance(exec_ctx.get("df"), pd.DataFrame):
            if exec_ctx["df"] is not ctx.df:
                ctx.df = exec_ctx["df"]
                if exec_ctx.get("dataset_id"):
                    ctx.mutated_dataset_id = exec_ctx["dataset_id"]
        if exec_ctx.get("dataset_id") and exec_ctx["dataset_id"] != ctx.dataset_id:
            ctx.dataset_id = exec_ctx["dataset_id"]
            ctx.mutated_dataset_id = exec_ctx["dataset_id"]
        if exec_ctx.get("dataset_name"):
            ctx.dataset_name = exec_ctx["dataset_name"]
        if ctx.dataset_id:
            from backend.core.dataset_registry import dataset_registry
            handle = dataset_registry.get_handle(ctx.dataset_id)
            if handle is not None:
                ctx.dataset_storage_mode = handle.storage_mode

        if artifacts:
            safe_art = {k: v for k, v in artifacts.items() if k != "updated_df" and v is not None}
            if safe_art and tool_name != "profile_dataset":
                ctx.artifacts.append(safe_art)
            return {
                "ok": bool(obs.get("ok")),
                "observation": obs,
                "error": obs.get("error"),
                "error_code": obs.get("error_code"),
                "artifact": safe_art if safe_art else None,
                "artifacts": artifacts,
            }
        return {
            "ok": bool(obs.get("ok")),
            "observation": obs,
            "error": obs.get("error"),
            "error_code": obs.get("error_code"),
        }


copilot_tool_catalog = CopilotToolCatalog()
