"""
DataPilot OS — Deterministic Typed Operators: Distribution comparison operator.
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

class DistributionVarianceOperator(BaseTypedOperator):
    """Comprehensive Box Plot, Quantile, Variance, and Outlier Analysis."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None
    ) -> OperatorOutput:
        if not intent.subjects:
            return OperatorOutput(
                status="FAILED",
                error_code="SUBJECT_COLUMNS_REQUIRED",
                error_message="Distribution analysis requires explicit numerical subject columns.",
                manifest=ExecutionManifest(
                    operator="distribution_comparison",
                    columns_used=[],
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
                error_message=f"Requested subject column(s) {missing} not found in dataset.",
                manifest=ExecutionManifest(
                    operator="distribution_comparison",
                    columns_used=[c for c in intent.subjects if c in df.columns],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0
                )
            )

        subjects = [c for c in intent.subjects if c in df.columns]

        non_numeric = [c for c in subjects if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric:
            return OperatorOutput(
                status="FAILED",
                error_code="NUMERIC_SUBJECT_REQUIRED",
                error_message=(
                    "Distribution and variance analysis requires numeric subject column(s); "
                    f"{non_numeric} are not numeric in the active dataset."
                ),
                manifest=ExecutionManifest(
                    operator="distribution_comparison",
                    columns_used=subjects,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                ),
            )

        # Compute 5-number summary + IQR + Variance + Std
        desc = df[subjects].describe().T
        desc["IQR"] = desc["75%"] - desc["25%"]
        desc["variance"] = desc["std"] ** 2

        outlier_counts = {}
        for c in subjects:
            q25 = desc.loc[c, "25%"]
            q75 = desc.loc[c, "75%"]
            iqr = desc.loc[c, "IQR"]
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr
            outliers = df[(df[c] < lower_bound) | (df[c] > upper_bound)][c]
            outlier_counts[c] = len(outliers)

        desc["outlier_count"] = [outlier_counts[c] for c in subjects]
        # A zero is a substantive operational observation for many metrics
        # (demand, volume, balance, duration, etc.).  Report its actual count
        # and rate rather than inferring whether it is "expected" or causal.
        desc["zero_count"] = [int(df[c].eq(0).sum()) for c in subjects]
        desc["zero_rate_percent"] = [
            round((int(df[c].eq(0).sum()) / int(df[c].notna().sum()) * 100), 4)
            if int(df[c].notna().sum()) else 0.0
            for c in subjects
        ]
        res_df = desc.reset_index().rename(columns={"index": "column"})

        # Generate Box Plot Matplotlib Image
        plt.figure(figsize=(10, 5.5))
        data_arrays = [df[c].dropna() for c in subjects]
        plt.boxplot(
            data_arrays,
            patch_artist=True,
            boxprops=dict(facecolor="#6366f1", color="#4338ca", alpha=0.7),
            medianprops=dict(color="#ef4444", linewidth=2),
            flierprops=dict(marker="o", markerfacecolor="#f59e0b", markersize=5)
        )
        plt.xticks(range(1, len(subjects) + 1), subjects, rotation=30, ha="right")
        plt.title("Box Plot Distribution & Variance Analysis: " + ", ".join(subjects))
        plt.ylabel("Value")
        plt.grid(True, alpha=0.3, linestyle="--")
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        plt.close()
        buf.seek(0)
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        plotly_spec = {
            "data": [
                {"type": "box", "name": c, "y": df[c].dropna().tolist()[:1000], "boxpoints": "outliers"}
                for c in subjects
            ],
            "layout": {
                "title": f"Distribution & Variance Analysis ({', '.join(subjects)})",
                "yaxis": {"title": "Value"},
                "boxmode": "group"
            }
        }

        findings = []
        for c in subjects:
            med = round(desc.loc[c, "50%"], 2)
            iqr = round(desc.loc[c, "IQR"], 2)
            outs = outlier_counts[c]
            zero_count = int(desc.loc[c, "zero_count"])
            zero_rate = round(float(desc.loc[c, "zero_rate_percent"]), 2)
            findings.append(
                f"• **{c}**: Median = {med}, IQR = {iqr}, Outliers = {outs:,} rows; "
                f"observed zeros = {zero_count:,} ({zero_rate}%)."
            )
        finding_text = f"**Distribution & Variance Analysis:**\n" + "\n".join(findings)

        manifest = ExecutionManifest(
            operator="distribution_comparison",
            columns_used=subjects,
            statistics_computed=["mean", "std", "min", "25%", "50%", "75%", "max", "IQR", "variance", "outlier_count", "zero_count", "zero_rate_percent"],
            chart_type="box",
            row_count_in=len(df),
            row_count_out=len(res_df),
            assumptions=["IQR 1.5x standard Tukey outlier boundaries applied."]
        )

        code = (
            "# DataPilot DS Engine: Box Plot & Variance Outlier Analysis\n"
            "import matplotlib.pyplot as plt\n"
            f"subjects = {repr(subjects)}\n"
            "desc = df[subjects].describe().T\n"
            "desc['IQR'] = desc['75%'] - desc['25%']\n"
            "desc['variance'] = desc['std'] ** 2\n"
            "desc['zero_count'] = [int(df[c].eq(0).sum()) for c in subjects]\n"
            "desc['zero_rate_percent'] = [round((df[c].eq(0).sum() / df[c].notna().sum() * 100), 4) if df[c].notna().sum() else 0.0 for c in subjects]\n"
            "result_df = desc.reset_index()\n"
            "plt.figure(figsize=(10, 5.5))\n"
            "plt.boxplot([df[c].dropna() for c in subjects], patch_artist=True)\n"
            "plt.xticks(range(1, len(subjects) + 1), subjects, rotation=30, ha='right')\n"
            "plt.show()\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": res_df.to_dict(orient="records"), "columns": list(res_df.columns), "row_count": len(res_df)},
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=finding_text,
            reproducible_code=code
        )
