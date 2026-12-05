"""
DataPilot OS — Deterministic Typed Operators: General EDA and clarification operators.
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

class GeneralEDAOperator(BaseTypedOperator):
    """Full Dataset Profile and Exploratory Summary."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        prof = profile or DatasetProfiler.profile(df, "active_dataset")
        records = []
        for col_name, cp in prof.columns.items():
            stats_str = f"min={cp.stats.get('min')}, max={cp.stats.get('max')}, mean={round(cp.stats.get('mean', 0), 2)}" if cp.stats else ""
            records.append({
                "column": col_name,
                "dtype": cp.dtype,
                "semantic_role": cp.semantic_role,
                "null_count": cp.null_count,
                "null_percentage": f"{cp.null_percentage}%",
                "cardinality": cp.cardinality,
                "summary_stats": stats_str
            })

        res_table = pd.DataFrame(records)

        manifest = ExecutionManifest(
            operator="general_eda",
            columns_used=list(df.columns),
            statistics_computed=["null_counts", "cardinality", "descriptive_stats"],
            chart_type="none",
            row_count_in=len(df),
            row_count_out=len(res_table)
        )

        finding = f"Dataset overview: **{prof.row_count:,} rows** and **{prof.column_count} columns** (Hash: `{prof.dataset_hash[:8]}`). Profiling identified {len(prof.binary_flag_candidates)} binary flag(s) and {len(prof.continuous_numeric_candidates)} continuous numeric column(s)."

        code = (
            "# DataPilot DS Engine: Exploratory Dataset Summary\n"
            "print(f'Shape: {df.shape}')\n"
            "print(df.describe(include=\"all\"))\n"
            "result_df = df.describe(include=\"all\").reset_index()\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": res_table.to_dict(orient="records"), "columns": list(res_table.columns), "row_count": len(res_table)},
            dataframe=res_table,
            manifest=manifest,
            written_finding=finding,
            reproducible_code=code
        )


class ClarificationOperator(BaseTypedOperator):
    """Honest structured clarification when query lacks analytical clarity."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        reason = intent.prompt_summary or "The requested analysis is underspecified. Please specify candidate metrics or dimensions."
        manifest = ExecutionManifest(
            operator="clarification",
            columns_used=[],
            statistics_computed=[],
            chart_type="none",
            row_count_in=len(df),
            row_count_out=0,
            warnings=[reason]
        )
        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": [], "columns": [], "row_count": 0},
            dataframe=df,
            manifest=manifest,
            written_finding=f"**Clarification Needed:** {reason}",
            reproducible_code="# Clarification requested; no code executed."
        )
