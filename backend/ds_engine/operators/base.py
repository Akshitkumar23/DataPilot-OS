"""
DataPilot OS — Deterministic Typed Operators: Shared operator contracts and base class.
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

class OperatorOutput(BaseModel):
    model_config = dict(arbitrary_types_allowed=True)
    status: str = "SUCCEEDED"
    error_code: Optional[str] = None
    data: Dict[str, Any] = Field(default_factory=dict)
    dataframe: Optional[Any] = None  # Holds complete in-memory intermediate DataFrame
    manifest: ExecutionManifest
    plot_image_base64: Optional[str] = None
    plotly_spec: Optional[Dict[str, Any]] = None
    written_finding: str = ""
    reproducible_code: str = ""
    error_message: Optional[str] = None


def _event_predicate_value_required(
    df: pd.DataFrame, event_col: str, order_col: str, entity_id_col: Optional[str]
) -> OperatorOutput:
    """Return the shared strict error for comparison predicates without a value."""
    return OperatorOutput(
        status="FAILED",
        error_code="EVENT_PREDICATE_REQUIRED",
        error_message="Event comparison predicates require an explicit value.",
        manifest=ExecutionManifest(
            operator="event_window_analysis",
            columns_used=[event_col, order_col],
            statistics_computed=[],
            chart_type="none",
            row_count_in=len(df),
            row_count_out=0,
            sorted_by=order_col,
            partitioned_by=entity_id_col,
        ),
    )


class BaseTypedOperator:
    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        raise NotImplementedError
