"""
DataPilot OS — Deterministic Typed Operators: Filter, slice and event-window operators.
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

class FilterSliceOperator(BaseTypedOperator):
    """Vectorized typed filtering with in-memory preservation of all matching rows."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        res_df = df.copy()
        row_in = len(df)
        filters_applied = []
        warnings = []

        for cond in intent.conditions:
            col = cond.column
            if col not in res_df.columns:
                return OperatorOutput(
                    status="FAILED",
                    error_code="COLUMN_NOT_FOUND",
                    error_message=f"Requested filter column '{col}' not found in dataset.",
                    manifest=ExecutionManifest(
                        operator="filter_slice",
                        columns_used=[col],
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=row_in,
                        row_count_out=0,
                        warnings=[f"Column '{col}' missing."]
                    )
                )

            op = cond.operator
            val = cond.value
            series = res_df[col]

            # Coerce value for numeric/binary columns
            if pd.api.types.is_numeric_dtype(series) and isinstance(val, str):
                val_clean = val.strip().lower()
                if val_clean in ("true", "yes", "failure", "failed", "positive", "1"):
                    val = 1
                elif val_clean in ("false", "no", "normal", "negative", "0"):
                    val = 0
                else:
                    v_num = pd.to_numeric(val, errors="coerce")
                    if pd.notna(v_num):
                        val = v_num

            # Apply filter
            if op == FilterOperator.EQ:
                res_df = res_df[res_df[col] == val]
            elif op == FilterOperator.NEQ:
                res_df = res_df[res_df[col] != val]
            elif op == FilterOperator.GT:
                res_df = res_df[res_df[col] > float(val)]
            elif op == FilterOperator.GTE:
                res_df = res_df[res_df[col] >= float(val)]
            elif op == FilterOperator.LT:
                res_df = res_df[res_df[col] < float(val)]
            elif op == FilterOperator.LTE:
                res_df = res_df[res_df[col] <= float(val)]
            elif op == FilterOperator.IN and isinstance(val, list):
                res_df = res_df[res_df[col].isin(val)]
            elif op == FilterOperator.NOT_IN and isinstance(val, list):
                res_df = res_df[~res_df[col].isin(val)]
            elif op == FilterOperator.CONTAINS:
                res_df = res_df[res_df[col].astype(str).str.contains(str(val), case=False, na=False, regex=False)]
            elif op in (FilterOperator.IS_NULL, FilterOperator.MISSING):
                res_df = res_df[res_df[col].isnull()]
            elif op == FilterOperator.IS_NOT_NULL:
                res_df = res_df[res_df[col].notnull()]

            filters_applied.append({"column": col, "operator": op.value if hasattr(op, "value") else str(op), "value": val})

        # Sorting is a typed FILTER_SLICE capability.  Apply it after any
        # filter conditions and before presentation truncation; otherwise a
        # request such as "top 10" could incorrectly return the first 10 rows
        # of the original dataset.  The column and direction originate from
        # the validated SortArgs contract, never from raw query parsing.
        tool_args = intent.arguments or {}
        sort_column = tool_args.get("column") or tool_args.get("sort_by")
        sort_direction = tool_args.get("order") or tool_args.get("direction")
        requested_limit = tool_args.get("limit")
        if sort_column:
            if sort_column not in res_df.columns:
                return OperatorOutput(
                    status="FAILED",
                    error_code="COLUMN_NOT_FOUND",
                    error_message=f"Requested sort column '{sort_column}' not found in dataset.",
                    manifest=ExecutionManifest(
                        operator="filter_slice", columns_used=[sort_column], statistics_computed=[],
                        chart_type="none", row_count_in=row_in, row_count_out=0,
                    ),
                )
            descending = str(sort_direction).lower() == "desc"
            res_df = res_df.sort_values(by=sort_column, ascending=not descending, kind="mergesort")
            if requested_limit is not None:
                if not isinstance(requested_limit, int) or isinstance(requested_limit, bool) or requested_limit <= 0:
                    return OperatorOutput(
                        status="FAILED", error_code="INVALID_LIMIT",
                        error_message="Sort limit must be a positive integer.",
                        manifest=ExecutionManifest(operator="filter_slice", columns_used=[sort_column], statistics_computed=[], chart_type="none", row_count_in=row_in, row_count_out=0),
                    )
                res_df = res_df.head(requested_limit)
            filters_applied.append({"column": sort_column, "operator": "sort", "value": "desc" if descending else "asc"})

        manifest = ExecutionManifest(
            operator="filter_slice",
            columns_used=[f["column"] for f in filters_applied],
            filters_applied=filters_applied,
            statistics_computed=["row_count"],
            chart_type="none",
            row_count_in=row_in,
            row_count_out=len(res_df),
            warnings=warnings
        )

        if sort_column:
            limit_note = f", limited to {requested_limit:,} rows" if requested_limit is not None else ""
            finding = f"Sorted {len(res_df):,} row(s) by `{sort_column}` in {'descending' if descending else 'ascending'} order{limit_note}."
        else:
            finding = f"Filtered dataset from {row_in:,} rows to {len(res_df):,} matching rows based on {len(filters_applied)} condition(s)."
        
        # Build reproducible Python code
        code_lines = ["# DataPilot DS Engine: Deterministic Filter & Slice", "import pandas as pd", "res_df = df.copy()"]
        filter_code_ops = {
            FilterOperator.EQ.value: "==", FilterOperator.NEQ.value: "!=",
            FilterOperator.GT.value: ">", FilterOperator.GTE.value: ">=",
            FilterOperator.LT.value: "<", FilterOperator.LTE.value: "<=",
        }
        for f in filters_applied:
            if f["operator"] in filter_code_ops:
                value = f['value']
                if f['operator'] in {'gt', 'gte', 'lt', 'lte'}:
                    value = float(value)
                elif isinstance(value, np.generic):
                    value = value.item()
                code_lines.append(f"res_df = res_df[res_df[{f['column']!r}] {filter_code_ops[f['operator']]} {value!r}]")
            elif f["operator"] == "in":
                code_lines.append(f"res_df = res_df[res_df[{f['column']!r}].isin({f['value']!r})]")
            elif f["operator"] == "not_in":
                code_lines.append(f"res_df = res_df[~res_df[{f['column']!r}].isin({f['value']!r})]")
            elif f["operator"] == "contains":
                code_lines.append(f"res_df = res_df[res_df[{f['column']!r}].astype(str).str.contains({str(f['value'])!r}, case=False, na=False, regex=False)]")
            elif f["operator"] in {"is_null", "missing"}:
                code_lines.append(f"res_df = res_df[res_df[{f['column']!r}].isna()]")
            elif f["operator"] == "is_not_null":
                code_lines.append(f"res_df = res_df[res_df[{f['column']!r}].notna()]")
        if sort_column:
            code_lines.append(f"res_df = res_df.sort_values(by={sort_column!r}, ascending={not descending}, kind='mergesort')")
            if requested_limit is not None:
                code_lines.append(f"res_df = res_df.head({requested_limit})")
        code_lines.append("result_df = res_df\nprint(f'Filtered rows: {len(result_df)}')")

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": res_df.head(50).to_dict(orient="records"), "columns": list(res_df.columns), "row_count": len(res_df)},
            dataframe=res_df,  # Complete in-memory DataFrame
            manifest=manifest,
            written_finding=finding,
            reproducible_code="\n".join(code_lines)
        )


class EventWindowAnalysisOperator(BaseTypedOperator):
    """
    Event-Window & Pre-Event Pattern Analysis (e.g. Pre-Failure Variance Spikes).
    Strictly validates time ordering, multi-entity isolation, and factual scientific findings.
    Zero auto-selection fallbacks & Zero factual hallucinations.
    """

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        tc = intent.time_context
        if not tc:
            return OperatorOutput(
                status="FAILED",
                error_code="NO_ORDERING_COLUMN",
                error_message="Event window analysis requires an explicit temporal or sequence-order column.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    warnings=["Missing temporal or sequence-order column."]
                )
            )

        time_col = tc.time_column
        sequence_col = tc.sequence_column
        event_col = tc.event_column
        entity_id_col = tc.entity_id

        # 1. Validate a single explicit ordering context. A sequence is not a
        # timestamp and therefore must never be coerced through to_datetime.
        if time_col and sequence_col:
            return OperatorOutput(
                status="FAILED",
                error_code="AMBIGUOUS_ORDERING_CONTEXT",
                error_message="Event window analysis accepts either time_column or sequence_column, not both.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis", columns_used=[], statistics_computed=[],
                    chart_type="none", row_count_in=len(df), row_count_out=0
                )
            )
        order_col = time_col or sequence_col
        if not order_col:
            return OperatorOutput(
                status="FAILED",
                error_code="NO_ORDERING_COLUMN",
                error_message="Event window analysis requires an explicit temporal or sequence-order column.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    warnings=["Missing temporal or sequence-order column."]
                )
            )
        if time_col and time_col not in df.columns:
            return OperatorOutput(
                status="FAILED",
                error_code="NO_TEMPORAL_COLUMN",
                error_message="Event window analysis requires an explicit datetime/temporal column.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis", columns_used=[], statistics_computed=[],
                    chart_type="none", row_count_in=len(df), row_count_out=0,
                    warnings=["Invalid datetime/temporal column."]
                )
            )
        if sequence_col and sequence_col not in df.columns:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_ORDERING_COLUMN",
                error_message="The supplied sequence-order column is not present in the dataset.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis", columns_used=[], statistics_computed=[],
                    chart_type="none", row_count_in=len(df), row_count_out=0
                )
            )

        work_df = df.copy()
        if time_col and not pd.api.types.is_datetime64_any_dtype(work_df[time_col]):
            parsed_time = pd.to_datetime(work_df[time_col], errors="coerce")
            if parsed_time.notnull().sum() == 0:
                return OperatorOutput(
                    status="FAILED",
                    error_code="NO_TEMPORAL_COLUMN",
                    error_message="Event window analysis requires an explicit datetime/temporal column.",
                    manifest=ExecutionManifest(
                        operator="event_window_analysis",
                        columns_used=[time_col],
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=len(df),
                        row_count_out=0,
                        warnings=["Invalid datetime/temporal column."]
                    )
                )
            work_df[time_col] = parsed_time
        if sequence_col:
            sequence = work_df[sequence_col]
            if sequence.isna().any() or not sequence.is_unique:
                return OperatorOutput(
                    status="FAILED",
                    error_code="INVALID_ORDERING_COLUMN",
                    error_message="Sequence-order column must contain unique, non-null values.",
                    manifest=ExecutionManifest(
                        operator="event_window_analysis", columns_used=[sequence_col], statistics_computed=[],
                        chart_type="none", row_count_in=len(df), row_count_out=0
                    )
                )

        work_df = work_df.sort_values(by=order_col).reset_index(drop=True)

        # 2. Validate pre_event_window: Must be explicitly present in intent.time_context
        if tc.pre_event_window is None:
            return OperatorOutput(
                status="FAILED",
                error_code="PRE_EVENT_WINDOW_REQUIRED",
                error_message="Event window analysis requires an explicit pre_event_window.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis",
                    columns_used=[order_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    warnings=["Missing pre_event_window."]
                )
            )

        try:
            window_size = int(tc.pre_event_window)
        except (ValueError, TypeError):
            return OperatorOutput(
                status="FAILED",
                error_code="PRE_EVENT_WINDOW_REQUIRED",
                error_message="Event window analysis requires an explicit pre_event_window.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis",
                    columns_used=[order_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    warnings=["Invalid pre_event_window."]
                )
            )

        # 3. Do not turn a grouping column into an entity key implicitly.
        # Multi-entity data must name its partition key in the ToolSpec arguments.
        if not entity_id_col:
            multi_entity_detected = False
            if profile:
                entity_candidates = set(profile.entity_id_candidates) | {
                    c for c, p in profile.columns.items() if getattr(p, "semantic_role", None) == "entity_id"
                }
                for cand in entity_candidates:
                    # A unique row identifier is not a panel/entity boundary:
                    # partitioning on it would leave every event with no
                    # historical observations. Require repeated entity values.
                    if cand in work_df.columns and cand != order_col and cand != event_col and 1 < work_df[cand].nunique() < len(work_df):
                        multi_entity_detected = True
                        break

            if multi_entity_detected:
                return OperatorOutput(
                    status="FAILED",
                    error_code="ENTITY_ID_REQUIRED",
                    error_message="Multi-entity dataset detected. Explicit entity_id (e.g. device_id/machine_id) is required to prevent cross-entity sequence contamination.",
                    manifest=ExecutionManifest(
                        operator="event_window_analysis",
                        columns_used=[],
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=len(df),
                        row_count_out=0,
                        warnings=["Multi-entity dataset missing explicit entity_id."]
                    )
                )

        if entity_id_col and entity_id_col in work_df.columns:
            work_df = work_df.sort_values(by=[entity_id_col, order_col]).reset_index(drop=True)
        else:
            work_df = work_df.sort_values(by=order_col).reset_index(drop=True)

        # Resolve only exact normalized aliases (for example spaces vs underscores).
        # Substring matching and profile-based event guessing are deliberately forbidden.
        def _resolve_col(c_name: Optional[str]) -> Optional[str]:
            if not c_name:
                return None
            if c_name in df.columns:
                return c_name
            c_norm = re.sub(r'[^a-zA-Z0-9]', '', str(c_name).lower())
            matches = [
                col for col in df.columns
                if re.sub(r'[^a-zA-Z0-9]', '', str(col).lower()) == c_norm
            ]
            return matches[0] if len(matches) == 1 else None

        # 4. Validate and resolve event_column presence
        pred_raw = tc.event_predicate
        if not event_col and isinstance(pred_raw, dict):
            event_col = pred_raw.get("column")
        if event_col:
            res_ev = _resolve_col(event_col)
            if res_ev:
                event_col = res_ev

        if not event_col or event_col not in df.columns:
            return OperatorOutput(
                status="FAILED",
                error_code="EVENT_COLUMN_REQUIRED",
                error_message="Event window analysis requires an explicit event_column.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis",
                    columns_used=[event_col] if event_col else [],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    warnings=["Missing explicit event_column."]
                )
            )

        # 5. Validate subject columns: Must be numeric
        if not intent.subjects:
            return OperatorOutput(
                status="FAILED",
                error_code="SUBJECT_COLUMNS_REQUIRED",
                error_message="Event-window analysis requires explicit subject metric columns to analyze.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis",
                    columns_used=[event_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        # Resolve subject column names
        resolved_subjects = []
        for s in intent.subjects:
            res_s = _resolve_col(s)
            if res_s:
                resolved_subjects.append(res_s)
            elif s in df.columns:
                resolved_subjects.append(s)
            else:
                resolved_subjects.append(s)
        intent.subjects = resolved_subjects

        missing_subjects = [c for c in intent.subjects if c not in df.columns]
        if missing_subjects:
            return OperatorOutput(
                status="FAILED",
                error_code="COLUMN_NOT_FOUND",
                error_message=f"Requested subject column(s) {missing_subjects} not found in dataset.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis",
                    columns_used=[event_col] + [c for c in intent.subjects if c in df.columns],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    warnings=[f"Missing columns: {missing_subjects}"]
                )
            )

        subjects = [c for c in intent.subjects if c in df.columns]
        for s in subjects:
            if not pd.api.types.is_numeric_dtype(df[s]):
                return OperatorOutput(
                    status="FAILED",
                    error_code="INVALID_COLUMN_TYPE",
                    error_message=f"Event window variance analysis requires numeric subject columns. '{s}' is non-numeric.",
                    manifest=ExecutionManifest(
                        operator="event_window_analysis",
                        columns_used=[event_col, s],
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=len(df),
                        row_count_out=0
                    )
                )

        # 6. Evaluate a typed, explicit event predicate.
        target_cond = None
        if intent.conditions:
            for cond in intent.conditions:
                if cond.column == event_col:
                    target_cond = cond
                    break

        pred_raw = tc.event_predicate if tc else None

        if target_cond is None and pred_raw is None:
            return OperatorOutput(
                status="FAILED",
                error_code="EVENT_PREDICATE_REQUIRED",
                error_message="Event window analysis requires an explicit event predicate.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis",
                    columns_used=[c for c in [event_col, order_col] if c and c in df.columns],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    sorted_by=order_col,
                    partitioned_by=entity_id_col
                )
            )

        # Extract operator and target value
        op_type = None
        val = None

        if target_cond is not None:
            op_type = getattr(target_cond, "operator", None)
            val = getattr(target_cond, "value", None)
        elif isinstance(pred_raw, dict):
            op_type = pred_raw.get("operator") or pred_raw.get("condition") or pred_raw.get("op")
            val = pred_raw.get("value")
        if op_type is None:
            return OperatorOutput(
                status="FAILED",
                error_code="EVENT_PREDICATE_REQUIRED",
                error_message="Event window analysis requires an explicit predicate operator.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis", columns_used=[event_col, order_col],
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                    sorted_by=order_col, partitioned_by=entity_id_col
                )
            )

        op_str = op_type.value if hasattr(op_type, "value") else str(op_type).strip().lower()
        series = work_df[event_col]

        # Dtype normalization
        if pd.api.types.is_numeric_dtype(series) and isinstance(val, str):
            v_num = pd.to_numeric(val, errors="coerce")
            if pd.notna(v_num):
                val = v_num
        elif pd.api.types.is_bool_dtype(series) and isinstance(val, str):
            if val.strip().lower() in ("true", "1", "yes"):
                val = True
            elif val.strip().lower() in ("false", "0", "no"):
                val = False

        if op_str in ("==", "eq", "equals", "="):
            is_event = series == val
            predicate_code_expr = f"df['{event_col}'] == {repr(val)}"
            predicate_applied_str = f"{event_col} == {val}"
        elif op_str in ("!=", "ne", "not_equals"):
            is_event = series != val
            predicate_code_expr = f"df['{event_col}'] != {repr(val)}"
            predicate_applied_str = f"{event_col} != {val}"
        elif op_str in (">", "gt"):
            if val is None:
                return _event_predicate_value_required(df, event_col, order_col, entity_id_col)
            num_val = float(val)
            is_event = series > num_val
            predicate_code_expr = f"df['{event_col}'] > {num_val}"
            predicate_applied_str = f"{event_col} > {num_val}"
        elif op_str in (">=", "gte", "ge"):
            if val is None:
                return _event_predicate_value_required(df, event_col, order_col, entity_id_col)
            num_val = float(val)
            is_event = series >= num_val
            predicate_code_expr = f"df['{event_col}'] >= {num_val}"
            predicate_applied_str = f"{event_col} >= {num_val}"
        elif op_str in ("<", "lt"):
            if val is None:
                return _event_predicate_value_required(df, event_col, order_col, entity_id_col)
            num_val = float(val)
            is_event = series < num_val
            predicate_code_expr = f"df['{event_col}'] < {num_val}"
            predicate_applied_str = f"{event_col} < {num_val}"
        elif op_str in ("<=", "lte", "le"):
            if val is None:
                return _event_predicate_value_required(df, event_col, order_col, entity_id_col)
            num_val = float(val)
            is_event = series <= num_val
            predicate_code_expr = f"df['{event_col}'] <= {num_val}"
            predicate_applied_str = f"{event_col} <= {num_val}"
        elif op_str == "in" or (isinstance(val, list) and op_str in ("==", "in")):
            val_list = val if isinstance(val, list) else [val]
            is_event = series.isin(val_list)
            predicate_code_expr = f"df['{event_col}'].isin({repr(val_list)})"
            predicate_applied_str = f"{event_col} in {val_list}"
        elif op_str == "contains":
            if val is None:
                return _event_predicate_value_required(df, event_col, order_col, entity_id_col)
            is_event = series.astype(str).str.contains(str(val), case=False, na=False, regex=False)
            predicate_code_expr = f"df['{event_col}'].astype(str).str.contains({repr(str(val))}, case=False, na=False, regex=False)"
            predicate_applied_str = f"{event_col} contains {val}"
        elif op_str in ("is_null", "isnull"):
            is_event = series.isna()
            predicate_code_expr = f"df['{event_col}'].isna()"
            predicate_applied_str = f"{event_col} is null"
        elif op_str in ("not_null", "notnull"):
            is_event = series.notna()
            predicate_code_expr = f"df['{event_col}'].notna()"
            predicate_applied_str = f"{event_col} not null"
        else:
            return OperatorOutput(
                status="FAILED",
                error_code="INVALID_OPERATOR",
                error_message=f"Unsupported event predicate operator: '{op_str}'.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis", columns_used=[event_col, order_col],
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                    sorted_by=order_col, partitioned_by=entity_id_col
                )
            )

        applied_predicate = {
            "column": event_col,
            "operator": op_str,
            "value": val,
        }
        event_scope = (intent.arguments or {}).get("event_scope")
        if event_scope not in {"event_rows", "event_onsets"}:
            return OperatorOutput(
                status="FAILED", error_code="EVENT_SCOPE_REQUIRED",
                error_message="Event-window analysis requires event_scope='event_rows' or 'event_onsets'.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis", columns_used=[event_col, order_col],
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                    predicate_applied=predicate_applied_str, sorted_by=order_col, partitioned_by=entity_id_col,
                ),
            )
        if event_scope == "event_onsets":
            if entity_id_col and entity_id_col in work_df.columns:
                previous = is_event.groupby(work_df[entity_id_col], sort=False).shift(fill_value=False)
            else:
                previous = is_event.shift(fill_value=False)
            is_event = is_event & ~previous.astype(bool)
            predicate_applied_str += " (false-to-true onsets only)"
        applied_predicate["event_scope"] = event_scope
        event_row_count = int(is_event.sum())
        if event_row_count == 0:
            return OperatorOutput(
                status="FAILED",
                error_code="NO_EVENT_ROWS_FOUND",
                error_message=f"No event occurrences matched predicate for column '{event_col}'.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis",
                    columns_used=[event_col],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    event_row_count=0,
                    filters_applied=[applied_predicate],
                    predicate_applied=predicate_applied_str,
                    sorted_by=order_col,
                    partitioned_by=entity_id_col
                )
            )

        # 7. Validate lookback window: If pre-event lookback rows < 2
        event_indices = set(work_df.index[is_event].tolist())
        pre_event_indices = set()

        if entity_id_col and entity_id_col in work_df.columns:
            for entity, group in work_df.groupby(entity_id_col):
                group_indices = group.index.tolist()
                group_event_locs = [i for i, idx in enumerate(group_indices) if idx in event_indices]
                for loc in group_event_locs:
                    start_loc = max(0, loc - window_size)
                    for l in range(start_loc, loc):
                        pre_event_indices.add(group_indices[l])
        else:
            work_indices = work_df.index.tolist()
            work_event_locs = [i for i, idx in enumerate(work_indices) if idx in event_indices]
            for loc in work_event_locs:
                start_loc = max(0, loc - window_size)
                for l in range(start_loc, loc):
                    pre_event_indices.add(work_indices[l])

        pre_event_indices -= event_indices
        pre_event_row_count = len(pre_event_indices)

        if pre_event_row_count < 2:
            return OperatorOutput(
                status="FAILED",
                error_code="INSUFFICIENT_PRE_EVENT_DATA",
                error_message="Insufficient pre-event historical data points for variance analysis.",
                manifest=ExecutionManifest(
                    operator="event_window_analysis",
                    columns_used=[event_col] + subjects,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    event_row_count=event_row_count,
                    pre_event_row_count=pre_event_row_count,
                    filters_applied=[applied_predicate],
                    predicate_applied=predicate_applied_str,
                    sorted_by=order_col,
                    partitioned_by=entity_id_col
                )
            )

        regime_series = pd.Series("Normal Operation", index=work_df.index)
        regime_series.loc[list(pre_event_indices)] = f"Pre-Event Window (t-{window_size}..t)"
        regime_series.loc[list(event_indices)] = "Event Active"

        work_df["_regime"] = regime_series

        # Compute comparative statistics across regimes
        stats_rows = []
        regimes = ["Normal Operation", f"Pre-Event Window (t-{window_size}..t)", "Event Active"]

        for s in subjects:
            norm_series = work_df.loc[work_df["_regime"] == "Normal Operation", s].dropna()
            pre_series = work_df.loc[work_df["_regime"] == f"Pre-Event Window (t-{window_size}..t)", s].dropna()

            var_norm = float(norm_series.var(ddof=1)) if len(norm_series) > 1 else 0.0
            var_pre = float(pre_series.var(ddof=1)) if len(pre_series) > 1 else 0.0

            spike_ratio = round(var_pre / max(var_norm, 1e-6), 2)

            for reg in regimes:
                sub_df = work_df.loc[work_df["_regime"] == reg, s].dropna()
                if sub_df.empty:
                    continue
                q25 = float(sub_df.quantile(0.25))
                q50 = float(sub_df.quantile(0.50))
                q75 = float(sub_df.quantile(0.75))
                stats_rows.append({
                    "metric": s,
                    "regime": reg,
                    "count": len(sub_df),
                    "mean": round(float(sub_df.mean()), 3),
                    "std": round(float(sub_df.std()), 3),
                    "variance": round(float(sub_df.var(ddof=1)), 4),
                    "p25": round(q25, 3),
                    "median": round(q50, 3),
                    "p75": round(q75, 3),
                    "iqr": round(q75 - q25, 3),
                    "variance_spike_ratio": spike_ratio if reg.startswith("Pre-Event") else 1.0
                })

        summary_df = pd.DataFrame(stats_rows)

        # Plot comparative multi-panel Box Plots
        fig, axes = plt.subplots(1, len(subjects), figsize=(max(11, 4 * len(subjects)), 5.5), squeeze=False)
        colors = {"Normal Operation": "#3b82f6", f"Pre-Event Window (t-{window_size}..t)": "#f59e0b", "Event Active": "#ef4444"}

        for i, s in enumerate(subjects):
            ax = axes[0, i]
            data_to_plot = [work_df.loc[work_df["_regime"] == reg, s].dropna() for reg in regimes if not work_df.loc[work_df["_regime"] == reg, s].dropna().empty]
            labels = [reg for reg in regimes if not work_df.loc[work_df["_regime"] == reg, s].dropna().empty]
            
            bplot = ax.boxplot(
                data_to_plot,
                patch_artist=True,
                medianprops=dict(color="black", linewidth=2),
                flierprops=dict(marker="o", markerfacecolor="red", markersize=4)
            )
            for patch, label in zip(bplot["boxes"], labels):
                patch.set_facecolor(colors.get(label, "#6366f1"))
                patch.set_alpha(0.7)

            ax.set_title(f"{s}\n(Pre-Event Pattern)")
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels([l.replace(" (t-", "\n(t-") for l in labels], rotation=20, ha="right", fontsize=8)
            ax.grid(True, alpha=0.3, linestyle="--")

        plt.suptitle(f"Event-Window Analysis: Pre-Event Pattern vs Normal Baseline (Event: '{event_col}', Window={window_size})", fontsize=11, fontweight="bold")
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close()
        buf.seek(0)
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        # Interactive Plotly Spec
        plotly_traces = []
        for s in subjects:
            for reg in regimes:
                y_data = work_df.loc[work_df["_regime"] == reg, s].dropna().tolist()[:1000]
                plotly_traces.append({
                    "type": "box",
                    "name": f"{s} ({reg})",
                    "y": y_data,
                    "boxpoints": "outliers"
                })

        plotly_spec = {
            "data": plotly_traces,
            "layout": {
                "title": f"Pre-Event Pattern & Variance Analysis (Event: '{event_col}', Window={window_size})",
                "yaxis": {"title": "Value"},
                "boxmode": "group"
            }
        }

        finding_lines = [
            f"**Event-Window Analysis Findings (Event: `{event_col}`, Pre-Event Window = {window_size} units):**"
        ]
        for s in subjects:
            pre_row = summary_df[(summary_df["metric"] == s) & (summary_df["regime"].str.startswith("Pre-Event"))]
            norm_row = summary_df[(summary_df["metric"] == s) & (summary_df["regime"] == "Normal Operation")]
            if not pre_row.empty and not norm_row.empty:
                v_pre = pre_row["variance"].values[0]
                v_norm = norm_row["variance"].values[0]
                ratio = pre_row["variance_spike_ratio"].values[0]
                if ratio >= 1.5:
                    finding_lines.append(
                        f"• **`{s}`**: Normal variance = `{v_norm:.4f}`, Pre-Event variance = `{v_pre:.4f}` (**Variance Spike Ratio: {ratio:.2f}x**). Significant pre-event volatility increase observed before event `{event_col}`."
                    )
                else:
                    finding_lines.append(
                        f"• **`{s}`**: Normal variance = `{v_norm:.4f}`, Pre-Event variance = `{v_pre:.4f}` (**Variance Spike Ratio: {ratio:.2f}x**). No material pre-event variance increase observed (pre-event volatility remains comparable to normal operating baseline)."
                    )

        finding_text = "\n".join(finding_lines)

        cols_used = []
        for c in [event_col, order_col, entity_id_col] + subjects:
            if c and c in df.columns and c not in cols_used:
                cols_used.append(c)

        manifest = ExecutionManifest(
            operator="event_window_analysis",
            columns_used=cols_used,
            statistics_computed=["pre_event_variance", "normal_variance", "variance_spike_ratio", "quantiles", "iqr"],
            chart_type="box",
            row_count_in=len(df),
            row_count_out=len(summary_df),
            filters_applied=[applied_predicate],
            assumptions=[f"Event predicate '{predicate_applied_str}'; pre-event lookback window set to {window_size} sequence units."],
            event_row_count=event_row_count,
            pre_event_row_count=pre_event_row_count,
            predicate_applied=predicate_applied_str,
            sorted_by=order_col,
            partitioned_by=entity_id_col
        )

        if time_col:
            sort_code = f"df['{order_col}'] = pd.to_datetime(df['{order_col}'])\n"
        else:
            sort_code = ""
        if entity_id_col:
            sort_code += f"df = df.sort_values(by=['{entity_id_col}', '{order_col}']).reset_index(drop=True)\n"
            window_code = (
                f"for _, group in df.groupby('{entity_id_col}'):\n"
                "    group_indices = group.index.tolist()\n"
                "    group_event_locs = [i for i, idx in enumerate(group_indices) if is_event.loc[idx]]\n"
                "    for loc in group_event_locs:\n"
                "        start_loc = max(0, loc - window_size)\n"
                "        for l in range(start_loc, loc):\n"
                "            pre_idx.add(group_indices[l])\n"
            )
        else:
            sort_code += f"df = df.sort_values(by=['{order_col}']).reset_index(drop=True)\n"
            window_code = (
                "work_indices = df.index.tolist()\n"
                "work_event_locs = [i for i, idx in enumerate(work_indices) if is_event.loc[idx]]\n"
                "for loc in work_event_locs:\n"
                "    start_loc = max(0, loc - window_size)\n"
                "    for l in range(start_loc, loc):\n"
                "        pre_idx.add(work_indices[l])\n"
            )

        summary_code = (
            "stats_rows = []\n"
            f"regimes = ['Normal Operation', f'Pre-Event Window (t-{{window_size}}..t)', 'Event Active']\n"
            "for s in subjects:\n"
            "    norm_series = df.loc[df['_regime'] == 'Normal Operation', s].dropna()\n"
            f"    pre_series = df.loc[df['_regime'] == f'Pre-Event Window (t-{{window_size}}..t)', s].dropna()\n"
            "    var_norm = float(norm_series.var(ddof=1)) if len(norm_series) > 1 else 0.0\n"
            "    var_pre = float(pre_series.var(ddof=1)) if len(pre_series) > 1 else 0.0\n"
            "    spike_ratio = round(var_pre / max(var_norm, 1e-6), 2)\n"
            "    for reg in regimes:\n"
            "        sub_df = df.loc[df['_regime'] == reg, s].dropna()\n"
            "        if sub_df.empty:\n"
            "            continue\n"
            "        q25 = float(sub_df.quantile(0.25))\n"
            "        q50 = float(sub_df.quantile(0.50))\n"
            "        q75 = float(sub_df.quantile(0.75))\n"
            "        stats_rows.append({\n"
            "            'metric': s,\n"
            "            'regime': reg,\n"
            "            'count': len(sub_df),\n"
            "            'mean': round(float(sub_df.mean()), 3),\n"
            "            'std': round(float(sub_df.std()), 3),\n"
            "            'variance': round(float(sub_df.var(ddof=1)), 4),\n"
            "            'p25': round(q25, 3),\n"
            "            'median': round(q50, 3),\n"
            "            'p75': round(q75, 3),\n"
            "            'iqr': round(q75 - q25, 3),\n"
            "            'variance_spike_ratio': spike_ratio if reg.startswith('Pre-Event') else 1.0\n"
            "        })\n"
            "summary_df = pd.DataFrame(stats_rows)\n"
            "print(summary_df)\n"
        )

        code = (
            f"# DataPilot DS Engine: Event-Window Pre-Event Variance Analysis\n"
            f"import pandas as pd, numpy as np\n"
            f"import matplotlib.pyplot as plt\n"
            f"event_col = '{event_col}'\n"
            f"order_col = '{order_col}'\n"
            f"{f'entity_col = {repr(entity_id_col)}' if entity_id_col else ''}\n"
            f"window_size = {window_size}\n"
            f"event_scope = {repr(event_scope)}\n"
            f"subjects = {repr(subjects)}\n"
            f"\n"
            f"{sort_code}"
            f"is_event = {predicate_code_expr}\n"
            f"if event_scope == 'event_onsets':\n"
            f"    previous = is_event.groupby(df[entity_col], sort=False).shift(fill_value=False) if {bool(entity_id_col)!r} else is_event.shift(fill_value=False)\n"
            f"    is_event = is_event & ~previous.astype(bool)\n"
            f"event_idx = set(df.index[is_event].tolist())\n"
            f"pre_idx = set()\n"
            f"\n"
            f"{window_code}"
            f"pre_idx -= event_idx\n"
            f"df['_regime'] = 'Normal Operation'\n"
            f"df.loc[list(pre_idx), '_regime'] = f'Pre-Event Window (t-{{window_size}}..t)'\n"
            f"df.loc[list(event_idx), '_regime'] = 'Event Active'\n"
            f"\n"
            f"{summary_code}"
            f"fig, axes = plt.subplots(1, len(subjects), figsize=(max(11, 4 * len(subjects)), 5.5), squeeze=False)\n"
            f"colors = {{'Normal Operation': '#3b82f6', f'Pre-Event Window (t-{{window_size}}..t)': '#f59e0b', 'Event Active': '#ef4444'}}\n"
            f"for i, subject in enumerate(subjects):\n"
            f"    labels = [reg for reg in regimes if not df.loc[df['_regime'] == reg, subject].dropna().empty]\n"
            f"    values = [df.loc[df['_regime'] == reg, subject].dropna() for reg in labels]\n"
            f"    boxes = axes[0, i].boxplot(values, patch_artist=True, medianprops={{'color': 'black', 'linewidth': 2}})\n"
            f"    for patch, label in zip(boxes['boxes'], labels):\n"
            f"        patch.set_facecolor(colors[label])\n"
            f"        patch.set_alpha(0.7)\n"
            f"    axes[0, i].set_title(f'{{subject}} (Pre-Event Pattern)')\n"
            f"    axes[0, i].set_xticks(range(1, len(labels) + 1), labels, rotation=20, ha='right')\n"
            f"    axes[0, i].grid(True, alpha=0.3, linestyle='--')\n"
            f"plt.suptitle(f'Event-Window Analysis: {{event_col}} (window={{window_size}})')\n"
            f"plt.tight_layout()\n"
            f"plt.show()\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": summary_df.to_dict(orient="records"), "columns": list(summary_df.columns), "row_count": len(summary_df)},
            dataframe=summary_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=finding_text,
            reproducible_code=code
        )
