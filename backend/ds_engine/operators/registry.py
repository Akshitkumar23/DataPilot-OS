"""
DataPilot OS — Deterministic Typed Operators: Operator registry and industry tool registration.
Split from the original typed_operators module; behaviour is unchanged.
"""

import io
import re
import base64
import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field

from backend.core.execution_trace import format_target, resolve_origin, trace_event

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
from backend.ds_engine.operators.filters import (
    EventWindowAnalysisOperator, FilterSliceOperator,
)
from backend.ds_engine.operators.distribution import DistributionVarianceOperator
from backend.ds_engine.operators.aggregation import (
    CorrelationOperator, GroupAggregationOperator,
)
from backend.ds_engine.operators.anomaly import AnomalyDetectionOperator
from backend.ds_engine.operators.forecasting import TimeSeriesForecastOperator
from backend.ds_engine.operators.ml import ClusteringOperator, SupervisedMLOperator
from backend.ds_engine.operators.stats import (
    CategoricalOutcomeAssociationOperator, StatisticalTestOperator,
)
from backend.ds_engine.operators.dimred import (
    FeatureExplainabilityOperator, PCADimensionalityReductionOperator,
)
from backend.ds_engine.operators.autocorrelation import AutocorrelationOperator
from backend.ds_engine.operators.cleaning import (
    DataCleaningOperator, FeatureTransformationOperator,
)
from backend.ds_engine.operators.eda import (
    ClarificationOperator, GeneralEDAOperator,
)
from backend.ds_engine.operators.decomposition import TimeSeriesDecompositionOperator
from backend.ds_engine.operators.sql import GovernedSQLOperator

import sys as _sys

class TypedOperatorRegistry:
    """Authoritative Registry & Multi-Step Pipeline with Strict No-Fallback Guarantees."""

    _OPERATORS: Dict[TaskFamily, BaseTypedOperator] = {
        TaskFamily.FILTER_SLICE: FilterSliceOperator(),
        TaskFamily.EVENT_WINDOW_ANALYSIS: EventWindowAnalysisOperator(),
        TaskFamily.DISTRIBUTION_COMPARISON: DistributionVarianceOperator(),
        TaskFamily.GROUP_AGGREGATION: GroupAggregationOperator(),
        TaskFamily.CORRELATION_ANALYSIS: CorrelationOperator(),
        TaskFamily.ANOMALY_DETECTION: AnomalyDetectionOperator(),
        TaskFamily.TIME_SERIES_FORECAST: TimeSeriesForecastOperator(),
        TaskFamily.SUPERVISED_ML: SupervisedMLOperator(),
        TaskFamily.CLUSTERING: ClusteringOperator(),
        TaskFamily.CATEGORICAL_OUTCOME_ASSOCIATION: CategoricalOutcomeAssociationOperator(),
        TaskFamily.STATISTICAL_TEST: StatisticalTestOperator(),
        TaskFamily.DIMENSIONALITY_REDUCTION: PCADimensionalityReductionOperator(),
        TaskFamily.EXPLAINABILITY: FeatureExplainabilityOperator(),
        TaskFamily.DATA_CLEANING: DataCleaningOperator(),
        TaskFamily.FEATURE_ENGINEERING: FeatureTransformationOperator(),
        TaskFamily.GENERAL_EDA: GeneralEDAOperator(),
        TaskFamily.CLARIFICATION: ClarificationOperator(),
        TaskFamily.AUTOCORRELATION: AutocorrelationOperator(),
        TaskFamily.TIME_SERIES_DECOMPOSITION: TimeSeriesDecompositionOperator(),
        TaskFamily.SQL_QUERY: GovernedSQLOperator(),
    }

    _TOOL_OPERATORS: Dict[str, BaseTypedOperator] = {}

    _TOOL_TASK_FAMILY_DEFAULTS: Dict[str, TaskFamily] = {
        "survival_analysis": TaskFamily.STATISTICAL_TEST,
        "ab_experiment": TaskFamily.STATISTICAL_TEST,
        "simpson_paradox_check": TaskFamily.STATISTICAL_TEST,
        "sessionize_events": TaskFamily.EVENT_WINDOW_ANALYSIS,
        "diagnose_missingness": TaskFamily.DATA_CLEANING,
    }

    @classmethod
    def register_tool_operators(cls, operators: Dict[str, BaseTypedOperator]) -> None:
        for name, op in operators.items():
            cls._TOOL_OPERATORS[str(name).strip().lower()] = op

    @classmethod
    def list_tool_operators(cls) -> List[str]:
        return sorted(cls._TOOL_OPERATORS.keys())

    @classmethod
    def get_operator(cls, key: Union[str, TaskFamily]) -> Optional[BaseTypedOperator]:
        if isinstance(key, TaskFamily):
            return cls._OPERATORS.get(key)
        key_str = str(key).strip().lower()
        if key_str in cls._TOOL_OPERATORS:
            return cls._TOOL_OPERATORS[key_str]
        for fam in TaskFamily:
            if fam.value == key_str:
                return cls._OPERATORS.get(fam)
        return None

    @classmethod
    def execute_tool(
        cls,
        df: pd.DataFrame,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        intent: Optional[AnalysisIntentV2] = None,
        profile: Optional[DatasetProfile] = None,
    ) -> OperatorOutput:
        t0 = time.time()
        clean_name = str(tool_name or "").strip().lower()
        if clean_name not in cls._TOOL_OPERATORS:
            op_by_family = cls.get_operator(clean_name)
            if op_by_family is None:
                trace_event(
                    "operator.exec",
                    level=logging.WARNING,
                    operator=clean_name or "unknown",
                    status="FAILED",
                    code="UNSUPPORTED_OPERATION",
                    duration_ms=round((time.time() - t0) * 1000.0, 2),
                    origin=resolve_origin(target=cls.execute_tool),
                )
                return OperatorOutput(
                    status="FAILED",
                    error_code="UNSUPPORTED_OPERATION",
                    error_message=f"No deterministic typed operator registered for tool '{tool_name}'. Execution halted without silent fallback.",
                    manifest=ExecutionManifest(
                        operator=clean_name or "unknown",
                        columns_used=[],
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=len(df) if df is not None else 0,
                        row_count_out=0,
                        warnings=[f"Unsupported tool: {tool_name}"],
                    ),
                )
        if intent is None:
            merged_args = dict(arguments or {})
            merged_args["tool_name"] = clean_name
            fam = cls._TOOL_TASK_FAMILY_DEFAULTS.get(clean_name, TaskFamily.STATISTICAL_TEST)
            intent = AnalysisIntentV2(
                task_family=fam,
                operations=[clean_name],
                arguments=merged_args,
            )
        else:
            merged_args = dict(intent.arguments or {})
            if arguments:
                merged_args.update(arguments)
            merged_args["tool_name"] = clean_name
            intent = intent.model_copy(update={"arguments": merged_args, "operations": [clean_name]})
        return cls.execute_intent(df=df, intent=intent, profile=profile)

    @classmethod
    def execute_intent(
        cls,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        t0 = time.time()
        current_df = df

        # 1. Prerequisite Filtering: apply conditions for non-event tasks
        prereq_filter_out = None
        if intent.conditions and intent.task_family not in (TaskFamily.FILTER_SLICE, TaskFamily.EVENT_WINDOW_ANALYSIS, TaskFamily.ANOMALY_DETECTION, TaskFamily.CLUSTERING, TaskFamily.DIMENSIONALITY_REDUCTION, TaskFamily.EXPLAINABILITY, TaskFamily.DATA_CLEANING, TaskFamily.FEATURE_ENGINEERING, TaskFamily.TIME_SERIES_DECOMPOSITION, TaskFamily.SQL_QUERY):
            filter_op = FilterSliceOperator()
            try:
                prereq_filter_out = filter_op.execute(current_df, intent, profile)
            except Exception as exc:
                trace_event(
                    "operator.error",
                    level=logging.ERROR,
                    operator=format_target(filter_op.__class__),
                    duration_ms=round((time.time() - t0) * 1000.0, 2),
                    exc=type(exc).__name__,
                    origin=resolve_origin(exc, filter_op.__class__),
                    msg=str(exc),
                )
                raise
            if prereq_filter_out.status == "SUCCEEDED" and prereq_filter_out.dataframe is not None:
                current_df = prereq_filter_out.dataframe
            elif prereq_filter_out.status != "SUCCEEDED":
                trace_event(
                    "operator.exec",
                    level=logging.WARNING,
                    operator=format_target(filter_op.__class__),
                    status=getattr(prereq_filter_out, "status", "FAILED"),
                    code=getattr(prereq_filter_out, "error_code", None),
                    duration_ms=round((time.time() - t0) * 1000.0, 2),
                    origin=resolve_origin(target=filter_op.__class__),
                )
                return prereq_filter_out

        # 2. Primary Operator Execution (Strict fail-fast: NO hidden fallback)
        args = getattr(intent, "arguments", None) or {}
        tool_key = args.get("tool_name") or args.get("operator")
        operator: Optional[BaseTypedOperator] = None
        if isinstance(tool_key, str) and tool_key.strip().lower() in cls._TOOL_OPERATORS:
            operator = cls._TOOL_OPERATORS[tool_key.strip().lower()]
        elif getattr(intent, "operations", None):
            for op_name in intent.operations:
                norm_op = str(op_name).strip().lower()
                if norm_op in cls._TOOL_OPERATORS:
                    operator = cls._TOOL_OPERATORS[norm_op]
                    break

        primary_family = intent.task_family
        if operator is None:
            operator = cls._OPERATORS.get(primary_family)

        if not operator:
            op_label = str(primary_family.value if hasattr(primary_family, "value") else str(primary_family))
            trace_event(
                "operator.exec",
                level=logging.WARNING,
                operator=op_label,
                status="FAILED",
                code="UNSUPPORTED_OPERATION",
                duration_ms=round((time.time() - t0) * 1000.0, 2),
                origin=resolve_origin(target=cls.execute_intent),
            )
            return OperatorOutput(
                status="FAILED",
                error_code="UNSUPPORTED_OPERATION",
                error_message=f"No deterministic typed operator registered for TaskFamily '{primary_family}'. Execution halted without silent fallback.",
                manifest=ExecutionManifest(
                    operator=op_label,
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    warnings=[f"Unsupported TaskFamily: {primary_family}"]
                )
            )

        op_target = format_target(operator.__class__)
        try:
            out = operator.execute(current_df, intent, profile)
        except Exception as exc:
            trace_event(
                "operator.error",
                level=logging.ERROR,
                operator=op_target,
                duration_ms=round((time.time() - t0) * 1000.0, 2),
                exc=type(exc).__name__,
                origin=resolve_origin(exc, operator.__class__),
                msg=str(exc),
            )
            raise
        status_val = getattr(out, "status", "UNKNOWN")
        trace_event(
            "operator.exec",
            level=(logging.INFO if status_val == "SUCCEEDED" else logging.WARNING),
            operator=op_target,
            status=status_val,
            code=getattr(out, "error_code", None),
            duration_ms=round((time.time() - t0) * 1000.0, 2),
            origin=(resolve_origin(target=operator.__class__) if status_val == "FAILED" else None),
        )
        if prereq_filter_out and prereq_filter_out.status == "SUCCEEDED":
            # The registry composes filtering and analysis into one operation.
            # Preserve both boundaries instead of reporting filtered rows as input.
            out.manifest.row_count_in = len(df)
            out.manifest.row_count_after_filter = len(current_df)
            for c in prereq_filter_out.manifest.columns_used:
                if c not in out.manifest.columns_used:
                    out.manifest.columns_used.append(c)
            out.manifest.filters_applied.extend(prereq_filter_out.manifest.filters_applied)

        if intent.conditions and not out.manifest.predicate_applied:
            out.manifest.predicate_applied = str(intent.conditions)

        return out


import sys as _sys


def _register_industry_ds_operators() -> None:
    from backend.ds_engine.industry_ds_operators import (
        SurvivalAnalysisOperator,
        ABExperimentOperator,
        SimpsonParadoxAndConfounderOperator,
        SessionizationOperator,
        MissingnessDiagnosticOperator,
    )
    TypedOperatorRegistry.register_tool_operators({
        SurvivalAnalysisOperator.tool_name: SurvivalAnalysisOperator(),
        ABExperimentOperator.tool_name: ABExperimentOperator(),
        SimpsonParadoxAndConfounderOperator.tool_name: SimpsonParadoxAndConfounderOperator(),
        SessionizationOperator.tool_name: SessionizationOperator(),
        MissingnessDiagnosticOperator.tool_name: MissingnessDiagnosticOperator(),
    })


if "backend.ds_engine.industry_ds_operators" not in _sys.modules:
    _register_industry_ds_operators()
