"""
DataPilot OS — Industry Data Science Workflow Operators.
Domain-agnostic, column-agnostic, zero-hardcoding deterministic operators for:
1. SurvivalAnalysisOperator (tool_name = "survival_analysis")
2. ABExperimentOperator (tool_name = "ab_experiment")
3. SimpsonParadoxAndConfounderOperator (tool_name = "simpson_paradox_check")
4. SessionizationOperator (tool_name = "sessionize_events")
5. MissingnessDiagnosticOperator (tool_name = "diagnose_missingness")

Strictly follows the BaseTypedOperator, OperatorOutput, ExecutionManifest,
and zero-silent-fallback contracts.
"""

from __future__ import annotations

import base64
import io
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _MATPLOTLIB_AVAILABLE = True
except ImportError:
    plt = None  # type: ignore[assignment]
    _MATPLOTLIB_AVAILABLE = False

from backend.ds_engine.dataset_profiler import DatasetProfile
from backend.ds_engine.intent_schema import AnalysisIntentV2, ExecutionManifest
from backend.ds_engine.operators.base import BaseTypedOperator, OperatorOutput
from backend.ds_engine.operators.stats import StatisticalTestOperator

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# SHARED HELPERS (Interval Merging, UTC Normalization, Plotting)
# ══════════════════════════════════════════════════════════════════════════════

def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """
    Merge overlapping or contiguous closed-open intervals [start, end].
    Filters invalid/empty intervals (end <= start or non-finite bounds).
    """
    valid: List[Tuple[float, float]] = []
    for item in intervals:
        if len(item) != 2:
            continue
        start, end = float(item[0]), float(item[1])
        if not (math.isfinite(start) and math.isfinite(end)):
            continue
        if end > start:
            valid.append((start, end))
    if not valid:
        return []

    valid.sort(key=lambda pair: (pair[0], pair[1]))
    merged: List[Tuple[float, float]] = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def merged_interval_coverage(intervals: Sequence[Tuple[float, float]]) -> float:
    """Return total unique non-overlapping length covered by intervals."""
    return float(sum(end - start for start, end in merge_intervals(intervals)))


def _fig_to_base64() -> Optional[str]:
    if not _MATPLOTLIB_AVAILABLE or plt is None:
        return None
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _fail_output(
    operator_name: str,
    code: str,
    message: str,
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    warnings: Optional[List[str]] = None,
) -> OperatorOutput:
    return OperatorOutput(
        status="FAILED",
        error_code=code,
        error_message=message,
        manifest=ExecutionManifest(
            operator=operator_name,
            columns_used=columns or [],
            statistics_computed=[],
            chart_type="none",
            row_count_in=len(df),
            row_count_out=0,
            warnings=warnings or [],
        ),
    )


def _requested_chart_type(intent: AnalysisIntentV2, default_chart: str) -> str:
    args = intent.arguments or {}
    if "chart_type" in args and args["chart_type"] is not None:
        return str(args["chart_type"]).strip().lower()
    if intent.visualization and intent.visualization.type not in (None, "", "none"):
        return str(intent.visualization.type).strip().lower()
    return default_chart


def _normalize_binary_series(series: pd.Series) -> Tuple[Optional[pd.Series], Optional[str]]:
    """
    Strictly validate a binary 0/1 or boolean series without guessing strings.
    Returns (float_series_of_0_1_and_NaN, error_message_if_invalid).
    """
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float), None

    non_null = series.dropna()
    if non_null.empty:
        return pd.Series(np.nan, index=series.index, dtype=float), None

    # Accept booleans inside object columns if every non-null value is bool or exact 0/1
    if pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
        converted = []
        for val in non_null:
            if isinstance(val, bool):
                converted.append(1.0 if val else 0.0)
            elif isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
                fval = float(val)
                if fval in (0.0, 1.0) and math.isfinite(fval):
                    converted.append(fval)
                else:
                    return None, f"Event/binary column contains non-binary value {val!r}; expected only 0/1 or boolean."
            else:
                return None, f"Event/binary column contains non-binary value {val!r}; expected only 0/1 or boolean."
        out = pd.Series(np.nan, index=series.index, dtype=float)
        out.loc[non_null.index] = converted
        return out, None

    if not pd.api.types.is_numeric_dtype(series):
        return None, f"Event/binary column has unsupported dtype '{series.dtype}'; expected 0/1 or boolean."

    vals = pd.to_numeric(non_null, errors="coerce")
    if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=float)).all():
        return None, "Event/binary column contains non-finite values."
    unique_vals = set(vals.unique().tolist())
    if not unique_vals.issubset({0, 1, 0.0, 1.0}):
        bad = sorted(unique_vals - {0, 1, 0.0, 1.0})
        return None, f"Event/binary column must contain only 0/1 or boolean values; found {bad[:5]}."
    return pd.to_numeric(series, errors="coerce").astype(float), None


def _validate_positive_finite_numeric(series: pd.Series, col_name: str) -> Tuple[Optional[pd.Series], Optional[str]]:
    """
    Validate numeric column contains only strictly positive (> 0) finite numbers (excluding missing NaNs).
    Rejects non-numeric strings rather than silently coercing them to NaN.
    """
    non_null = series.dropna()
    if non_null.empty:
        return pd.Series(np.nan, index=series.index, dtype=float), None

    if pd.api.types.is_bool_dtype(series):
        return None, f"Duration column '{col_name}' cannot be boolean."

    parsed = pd.to_numeric(non_null, errors="coerce")
    if parsed.isna().any():
        bad_examples = non_null[parsed.isna()].head(3).tolist()
        return None, f"Duration column '{col_name}' contains non-numeric values: {bad_examples}."

    arr = parsed.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        return None, f"Duration column '{col_name}' contains infinite (Inf/-Inf) values."
    if np.any(arr <= 0.0):
        bad_vals = arr[arr <= 0.0][:5].tolist()
        return None, f"Duration column '{col_name}' must contain strictly positive (> 0) finite durations; found {bad_vals}."

    out = pd.Series(np.nan, index=series.index, dtype=float)
    out.loc[non_null.index] = arr
    return out, None


def _to_utc_series(series: pd.Series) -> Tuple[pd.Series, Optional[str]]:
    """Normalize datetime, string, or Unix-epoch series into UTC timezone-aware timestamps."""
    warning: Optional[str] = None
    if pd.api.types.is_datetime64_any_dtype(series):
        if getattr(series.dt, "tz", None) is None:
            return series.dt.tz_localize("UTC"), None
        return series.dt.tz_convert("UTC"), None

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        non_null = pd.to_numeric(series, errors="coerce").dropna()
        if non_null.empty:
            return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]"), None
        med = float(non_null.median())
        if abs(med) >= 1e12:
            return pd.to_datetime(series, unit="ms", utc=True, errors="coerce"), "Numeric timestamps interpreted as epoch milliseconds (UTC)."
        if abs(med) >= 1e8:
            return pd.to_datetime(series, unit="s", utc=True, errors="coerce"), "Numeric timestamps interpreted as epoch seconds (UTC)."
        warning = "Numeric timestamps treated as relative seconds from Unix epoch (UTC)."
        return pd.to_datetime(series, unit="s", utc=True, errors="coerce"), warning

    try:
        parsed = pd.to_datetime(series, utc=True, format="mixed", errors="coerce")
    except TypeError:
        parsed = pd.to_datetime(series, utc=True, errors="coerce")
    return parsed, warning


# ══════════════════════════════════════════════════════════════════════════════
# 1. SURVIVAL ANALYSIS OPERATOR (Kaplan-Meier + Greenwood CI + Hazard + Log-Rank)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_kaplan_meier_curve(
    durations: np.ndarray,
    events: np.ndarray,
    alpha: float = 0.05,
    group_label: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Exact product-limit Kaplan-Meier estimator with Greenwood standard errors,
    normal-approximation 95% confidence intervals, median survival, and RMST.
    """
    n_total = int(len(durations))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    unique_times = np.sort(np.unique(durations))
    surv = 1.0
    greenwood_sum = 0.0

    rows: List[Dict[str, Any]] = [{
        **({"group": group_label} if group_label is not None else {}),
        "time": 0.0,
        "n_at_risk": n_total,
        "n_events": 0,
        "n_censored": 0,
        "survival_prob": 1.0,
        "greenwood_se": 0.0,
        "ci_lower": 1.0,
        "ci_upper": 1.0,
    }]

    median_survival: Optional[float] = None
    rmst = 0.0
    prev_time = 0.0
    prev_surv = 1.0

    for t in unique_times:
        t_f = float(t)
        rmst += prev_surv * (t_f - prev_time)

        at_risk_mask = durations >= t
        at_t_mask = durations == t
        n_risk = int(np.sum(at_risk_mask))
        d_j = int(np.sum(at_t_mask & (events == 1)))
        c_j = int(np.sum(at_t_mask & (events == 0)))

        if d_j > 0 and n_risk > 0:
            surv *= (1.0 - d_j / n_risk)
            if n_risk > d_j:
                greenwood_sum += d_j / (n_risk * (n_risk - d_j))
            se = surv * math.sqrt(greenwood_sum) if surv > 0.0 else 0.0
        else:
            se = surv * math.sqrt(greenwood_sum) if (surv > 0.0 and greenwood_sum > 0.0) else 0.0

        ci_lower = max(0.0, min(1.0, surv - z_crit * se))
        ci_upper = max(0.0, min(1.0, surv + z_crit * se))

        if median_survival is None and surv <= 0.5:
            median_survival = round(t_f, 6)

        rows.append({
            **({"group": group_label} if group_label is not None else {}),
            "time": round(t_f, 6),
            "n_at_risk": n_risk,
            "n_events": d_j,
            "n_censored": c_j,
            "survival_prob": round(float(surv), 6),
            "greenwood_se": round(float(se), 6),
            "ci_lower": round(float(ci_lower), 6),
            "ci_upper": round(float(ci_upper), 6),
        })
        prev_time = t_f
        prev_surv = surv

    n_events_total = int(np.sum(events == 1))
    summary = {
        **({"group": group_label} if group_label is not None else {}),
        "n_subjects": n_total,
        "n_events": n_events_total,
        "n_censored": int(n_total - n_events_total),
        "censoring_rate": round(float((n_total - n_events_total) / n_total), 6) if n_total > 0 else 0.0,
        "median_survival_time": median_survival,
        "min_survival_prob": round(float(surv), 6),
        "restricted_mean_survival_time": round(float(rmst), 6),
        "max_observed_time": round(float(unique_times[-1]), 6),
    }
    return rows, summary


def _compute_hazard_table(
    durations: np.ndarray,
    events: np.ndarray,
    n_bins: int = 5,
) -> List[Dict[str, Any]]:
    """Compute interval hazard rates across quantile/uniform time bins."""
    max_t = float(np.max(durations))
    n_unique = int(len(np.unique(durations)))
    effective_bins = max(1, min(int(n_bins), n_unique))

    if effective_bins == 1:
        edges = np.array([0.0, max_t], dtype=float)
    else:
        q_edges = np.unique(np.quantile(durations, np.linspace(0.0, 1.0, effective_bins + 1)))
        if q_edges[0] > 0.0:
            q_edges = np.insert(q_edges, 0, 0.0)
        if len(q_edges) < 2:
            edges = np.linspace(0.0, max_t, effective_bins + 1)
        else:
            edges = q_edges

    hazard_rows: List[Dict[str, Any]] = []
    for idx in range(len(edges) - 1):
        a = float(edges[idx])
        b = float(edges[idx + 1])
        if b <= a:
            continue
        if idx == 0:
            in_bin = (durations >= a) & (durations <= b)
            at_risk_start = int(len(durations))
        else:
            in_bin = (durations > a) & (durations <= b)
            at_risk_start = int(np.sum(durations > a))

        bin_events = int(np.sum(in_bin & (events == 1)))
        bin_censored = int(np.sum(in_bin & (events == 0)))
        person_time = float(np.sum(np.maximum(0.0, np.minimum(durations, b) - a)))
        hazard_rate = float(bin_events / person_time) if person_time > 0.0 else 0.0
        event_prob = float(bin_events / at_risk_start) if at_risk_start > 0 else 0.0

        hazard_rows.append({
            "bin_index": idx + 1,
            "interval_start": round(a, 6),
            "interval_end": round(b, 6),
            "at_risk_start": at_risk_start,
            "events": bin_events,
            "censored": bin_censored,
            "person_time": round(person_time, 6),
            "hazard_rate": round(hazard_rate, 6),
            "interval_event_prob": round(event_prob, 6),
        })
    return hazard_rows


def _compute_log_rank_test(
    durations: np.ndarray,
    events: np.ndarray,
    groups: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Exact K-group Mantel-Haenszel / Peto-Pike Log-Rank test.
    Uses hypergeometric variance-covariance across all pooled distinct event times.
    """
    unique_groups = sorted({str(g) for g in groups}, key=str)
    group_strs = np.asarray([str(g) for g in groups])
    k = len(unique_groups)
    event_times = np.sort(np.unique(durations[events == 1]))

    observed = np.zeros(k, dtype=float)
    expected = np.zeros(k, dtype=float)
    cov = np.zeros((k, k), dtype=float)

    for t in event_times:
        at_risk = durations >= t
        at_event = (durations == t) & (events == 1)

        n_j_vec = np.array([np.sum(at_risk & (group_strs == g)) for g in unique_groups], dtype=float)
        d_j_vec = np.array([np.sum(at_event & (group_strs == g)) for g in unique_groups], dtype=float)

        n_j = float(np.sum(n_j_vec))
        d_j = float(np.sum(d_j_vec))
        if n_j <= 0.0 or d_j <= 0.0:
            continue

        observed += d_j_vec
        expected += n_j_vec * (d_j / n_j)

        if n_j > 1.0:
            factor = (d_j * (n_j - d_j)) / ((n_j ** 2) * (n_j - 1.0))
            cov += factor * (np.diag(n_j_vec) * n_j - np.outer(n_j_vec, n_j_vec))

    if len(event_times) == 0:
        stat = 0.0
        dof = k - 1
        p_val = 1.0
    else:
        diff = (observed - expected)[:-1]
        cov_sub = cov[:-1, :-1]
        dof = k - 1
        if k == 2:
            var_scalar = float(cov_sub[0, 0])
            stat = float((diff[0] ** 2) / var_scalar) if var_scalar > 0.0 else 0.0
        else:
            if np.allclose(cov_sub, 0.0):
                stat = 0.0
            else:
                stat = float(diff.T @ np.linalg.pinv(cov_sub) @ diff)
                stat = max(0.0, stat)
        p_val = float(stats.chi2.sf(stat, df=dof)) if stat > 0.0 else 1.0

    group_stats = {}
    for idx, g in enumerate(unique_groups):
        n_g = int(np.sum(group_strs == g))
        group_stats[g] = {
            "n_subjects": n_g,
            "observed_events": int(observed[idx]),
            "expected_events": round(float(expected[idx]), 4),
        }

    return {
        "test_name": "Log-Rank (Mantel-Haenszel) Test",
        "statistic": round(float(stat), 6),
        "degrees_of_freedom": int(dof),
        "p_value": round(float(p_val), 8),
        "alpha": alpha,
        "is_significant": bool(p_val < alpha),
        "group_stats": group_stats,
    }


class SurvivalAnalysisOperator(BaseTypedOperator):
    """
    Kaplan-Meier survival curve, Greenwood SE / 95% CI, hazard bins,
    and optional multi-group Log-Rank hypothesis test.
    """

    tool_name = "survival_analysis"

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None,
    ) -> OperatorOutput:
        if df is None or df.empty:
            return _fail_output("survival_analysis", "EMPTY_DATASET", "Dataset is empty; survival analysis requires observations.", df if df is not None else pd.DataFrame())

        args = intent.arguments or {}
        tc = intent.time_context

        duration_col = (
            args.get("duration_col")
            or args.get("time_col")
            or args.get("time_column")
            or intent.time_column
            or (tc.time_column if tc else None)
        )
        event_col = (
            args.get("event_col")
            or args.get("status_col")
            or args.get("event_column")
            or intent.target_column
            or (tc.event_column if tc else None)
        )
        group_col = (
            args.get("group_col")
            or args.get("group_column")
            or args.get("strata_col")
            or (intent.grouping[0] if intent.grouping else None)
        )

        alpha = args.get("alpha", 0.05)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
            return _fail_output("survival_analysis", "INVALID_ALPHA", "alpha must be strictly between 0 and 1.", df)
        alpha = float(alpha)

        n_hazard_bins = args.get("n_hazard_bins", args.get("hazard_bins", 5))
        if isinstance(n_hazard_bins, bool) or not isinstance(n_hazard_bins, int) or n_hazard_bins < 1:
            return _fail_output("survival_analysis", "INVALID_ARGUMENTS", "n_hazard_bins must be a positive integer.", df)

        if not duration_col:
            return _fail_output("survival_analysis", "DURATION_COLUMN_REQUIRED", "Survival analysis requires an explicit positive duration column (duration_col).", df)
        if not event_col:
            return _fail_output("survival_analysis", "EVENT_COLUMN_REQUIRED", "Survival analysis requires an explicit binary event/censoring column (event_col).", df)

        requested_cols = [duration_col, event_col] + ([group_col] if group_col else [])
        missing_cols = [c for c in requested_cols if c not in df.columns]
        if missing_cols:
            return _fail_output("survival_analysis", "COLUMN_NOT_FOUND", f"Column(s) {missing_cols} not found in dataset.", df, columns=requested_cols)

        dur_series, dur_err = _validate_positive_finite_numeric(df[duration_col], duration_col)
        if dur_err is not None or dur_series is None:
            return _fail_output("survival_analysis", "INVALID_DURATION_VALUES", dur_err or "Invalid duration values.", df, columns=requested_cols)

        ev_series, ev_err = _normalize_binary_series(df[event_col])
        if ev_err is not None or ev_series is None:
            return _fail_output("survival_analysis", "INVALID_EVENT_COLUMN", ev_err or "Invalid event column.", df, columns=requested_cols)

        work = pd.DataFrame({duration_col: dur_series, event_col: ev_series}, index=df.index)
        if group_col:
            work[group_col] = df[group_col]

        valid = work.dropna().copy()
        dropped_rows = len(work) - len(valid)
        if len(valid) < 2:
            return _fail_output("survival_analysis", "INSUFFICIENT_DATA", "Survival analysis requires at least 2 complete valid observations.", df, columns=requested_cols)

        warnings: List[str] = []
        if dropped_rows > 0:
            warnings.append(f"Excluded {dropped_rows} row(s) with missing values in {requested_cols}.")

        durations_all = valid[duration_col].to_numpy(dtype=float)
        events_all = valid[event_col].to_numpy(dtype=float).astype(int)

        if int(np.sum(events_all == 1)) == 0:
            warnings.append("Zero events observed (100% right-censored); survival remains 1.0 and median survival is undefined.")

        hazard_table = _compute_hazard_table(durations_all, events_all, n_bins=n_hazard_bins)
        curve_rows: List[Dict[str, Any]] = []
        group_summaries: Dict[str, Any] = {}
        overall_summary: Optional[Dict[str, Any]] = None
        log_rank_res: Optional[Dict[str, Any]] = None

        if group_col:
            groups_series = valid[group_col].astype(str)
            unique_groups = sorted(groups_series.unique().tolist(), key=str)
            if len(unique_groups) < 2:
                return _fail_output("survival_analysis", "INSUFFICIENT_GROUPS", f"Group comparison requires at least 2 distinct groups in '{group_col}'; found {unique_groups}.", df, columns=requested_cols)

            for g in unique_groups:
                mask = (groups_series == g).to_numpy()
                g_rows, g_summary = _compute_kaplan_meier_curve(durations_all[mask], events_all[mask], alpha=alpha, group_label=g)
                curve_rows.extend(g_rows)
                group_summaries[g] = g_summary

            log_rank_res = _compute_log_rank_test(durations_all, events_all, groups_series.to_numpy(), alpha=alpha)
            _, overall_summary = _compute_kaplan_meier_curve(durations_all, events_all, alpha=alpha)
        else:
            curve_rows, overall_summary = _compute_kaplan_meier_curve(durations_all, events_all, alpha=alpha)

        res_df = pd.DataFrame(curve_rows)
        chart_req = _requested_chart_type(intent, "line")
        img_b64: Optional[str] = None
        plotly_spec: Optional[Dict[str, Any]] = None
        final_chart_type = "none"

        if chart_req != "none":
            final_chart_type = "line"
            plotly_traces: List[Dict[str, Any]] = []
            if _MATPLOTLIB_AVAILABLE and plt is not None:
                plt.figure(figsize=(9, 5))

            if group_col:
                palette = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#06b6d4"]
                for idx, g in enumerate(sorted(group_summaries.keys(), key=str)):
                    sub = res_df[res_df["group"] == g]
                    color = palette[idx % len(palette)]
                    x_vals = sub["time"].tolist()
                    y_vals = sub["survival_prob"].tolist()
                    lo_vals = sub["ci_lower"].tolist()
                    hi_vals = sub["ci_upper"].tolist()

                    plotly_traces.append({
                        "type": "scatter",
                        "mode": "lines",
                        "name": f"{g} (KM)",
                        "x": x_vals,
                        "y": y_vals,
                        "line": {"shape": "hv", "color": color, "width": 2.2},
                    })
                    plotly_traces.append({
                        "type": "scatter",
                        "mode": "lines",
                        "name": f"{g} 95% CI Lower",
                        "x": x_vals,
                        "y": lo_vals,
                        "line": {"shape": "hv", "color": color, "width": 1, "dash": "dot"},
                        "showlegend": False,
                    })
                    plotly_traces.append({
                        "type": "scatter",
                        "mode": "lines",
                        "name": f"{g} 95% CI Upper",
                        "x": x_vals,
                        "y": hi_vals,
                        "line": {"shape": "hv", "color": color, "width": 1, "dash": "dot"},
                        "fill": "tonexty",
                        "fillcolor": "rgba(99, 102, 241, 0.08)",
                        "showlegend": False,
                    })
                    if _MATPLOTLIB_AVAILABLE and plt is not None:
                        plt.step(x_vals, y_vals, where="post", label=f"{g} (n={group_summaries[g]['n_subjects']})", color=color, linewidth=2)
                        plt.fill_between(x_vals, lo_vals, hi_vals, step="post", color=color, alpha=0.14)
            else:
                x_vals = res_df["time"].tolist()
                y_vals = res_df["survival_prob"].tolist()
                lo_vals = res_df["ci_lower"].tolist()
                hi_vals = res_df["ci_upper"].tolist()
                plotly_traces.extend([
                    {"type": "scatter", "mode": "lines", "name": "KM Survival", "x": x_vals, "y": y_vals, "line": {"shape": "hv", "color": "#3b82f6", "width": 2.4}},
                    {"type": "scatter", "mode": "lines", "name": "95% CI Lower", "x": x_vals, "y": lo_vals, "line": {"shape": "hv", "color": "#93c5fd", "width": 1, "dash": "dot"}, "showlegend": False},
                    {"type": "scatter", "mode": "lines", "name": "95% CI Upper", "x": x_vals, "y": hi_vals, "line": {"shape": "hv", "color": "#93c5fd", "width": 1, "dash": "dot"}, "fill": "tonexty", "fillcolor": "rgba(59, 130, 246, 0.14)"},
                ])
                if _MATPLOTLIB_AVAILABLE and plt is not None:
                    plt.step(x_vals, y_vals, where="post", label="Kaplan-Meier Survival", color="#3b82f6", linewidth=2.2)
                    plt.fill_between(x_vals, lo_vals, hi_vals, step="post", color="#3b82f6", alpha=0.18, label="95% Greenwood CI")

            title_suffix = f" by {group_col}" if group_col else ""
            if _MATPLOTLIB_AVAILABLE and plt is not None:
                plt.title(f"Kaplan-Meier Survival Curve: {duration_col}{title_suffix}")
                plt.xlabel(duration_col)
                plt.ylabel("Survival Probability S(t)")
                plt.ylim(-0.02, 1.05)
                plt.grid(True, alpha=0.3)
                plt.legend(loc="best")
                plt.tight_layout()
                img_b64 = _fig_to_base64()

            plotly_spec = {
                "data": plotly_traces,
                "layout": {
                    "title": f"Kaplan-Meier Survival Curve: {duration_col}{title_suffix}",
                    "xaxis": {"title": duration_col},
                    "yaxis": {"title": "Survival Probability S(t)", "range": [0, 1.05]},
                },
            }

        cols_used = list(dict.fromkeys(requested_cols + [c for c in (intent.subjects or []) if c in df.columns]))
        stats_computed = ["kaplan_meier_survival", "greenwood_se", "confidence_interval_95", "median_survival_time", "hazard_table"]
        if log_rank_res is not None:
            stats_computed.extend(["log_rank_chi2", "log_rank_p_value"])

        finding_parts = [
            f"Kaplan-Meier survival analysis on `{duration_col}` (event=`{event_col}`, n={overall_summary['n_subjects']:,}, "
            f"events={overall_summary['n_events']:,}, censored={overall_summary['n_censored']:,}): "
            f"median survival={overall_summary['median_survival_time']}, min S(t)={overall_summary['min_survival_prob']:.4f}."
        ]
        if log_rank_res is not None:
            sig_label = "statistically significant difference" if log_rank_res["is_significant"] else "no statistically significant difference"
            finding_parts.append(
                f"Log-Rank comparison across `{group_col}`: chi2={log_rank_res['statistic']:.4f} "
                f"(df={log_rank_res['degrees_of_freedom']}, p={log_rank_res['p_value']:.6g}) — {sig_label}."
            )

        repro_code = (
            "# DataPilot DS Engine: Kaplan-Meier Survival Analysis & Log-Rank Test\n"
            "import numpy as np\nimport pandas as pd\nfrom scipy import stats\n\n"
            f"duration_col = {duration_col!r}\n"
            f"event_col = {event_col!r}\n"
            f"group_col = {group_col!r}\n"
            "work = df[[duration_col, event_col] + ([group_col] if group_col else [])].dropna().copy()\n"
            "work[duration_col] = pd.to_numeric(work[duration_col])\n"
            "work[event_col] = work[event_col].astype(int)\n"
            "assert (work[duration_col] > 0).all(), 'Durations must be positive'\n"
            "times = np.sort(work[duration_col].unique())\n"
            "surv, rows = 1.0, []\n"
            "for t in times:\n"
            "    n_risk = int((work[duration_col] >= t).sum())\n"
            "    d_j = int(((work[duration_col] == t) & (work[event_col] == 1)).sum())\n"
            "    if d_j > 0:\n"
            "        surv *= (1.0 - d_j / n_risk)\n"
            "    rows.append({'time': float(t), 'n_at_risk': n_risk, 'n_events': d_j, 'survival_prob': surv})\n"
            "result_df = pd.DataFrame(rows)\nprint(result_df.head())\n"
        )

        manifest = ExecutionManifest(
            operator="survival_analysis",
            columns_used=cols_used,
            statistics_computed=stats_computed,
            chart_type=final_chart_type,
            row_count_in=len(df),
            row_count_out=len(res_df),
            sorted_by=duration_col,
            partitioned_by=group_col,
            assumptions=[
                "Right-censoring assumed non-informative conditional on observed covariates/groups.",
                f"Greenwood normal approximation 95% CI (alpha={alpha:g}).",
            ],
            warnings=warnings,
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={
                "records": res_df.to_dict(orient="records"),
                "columns": list(res_df.columns),
                "row_count": len(res_df),
                "overall_summary": overall_summary,
                "group_summaries": group_summaries if group_col else None,
                "hazard_table": hazard_table,
                "log_rank_test": log_rank_res,
                "alpha": alpha,
            },
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=" ".join(finding_parts),
            reproducible_code=repro_code,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 2. A/B EXPERIMENT OPERATOR (SRM + ITT Effect + Guardrails + DEFF Power)
# ══════════════════════════════════════════════════════════════════════════════

def _two_sample_effect_test(
    c_vals: np.ndarray,
    t_vals: np.ndarray,
    alpha: float,
    is_binary: bool,
) -> Dict[str, Any]:
    """Compute exact two-proportion z-test (if binary) or Welch t-test + 95% CI."""
    n_c, n_t = int(len(c_vals)), int(len(t_vals))
    mean_c, mean_t = float(np.mean(c_vals)), float(np.mean(t_vals))
    diff = mean_t - mean_c
    rel_lift = float(diff / mean_c) if abs(mean_c) > 1e-12 else None

    if is_binary:
        k_c = float(np.sum(c_vals))
        k_t = float(np.sum(t_vals))
        p_pool = (k_c + k_t) / max(n_c + n_t, 1)
        se_pool = math.sqrt(max(0.0, p_pool * (1.0 - p_pool) * (1.0 / n_c + 1.0 / n_t)))
        se_unpool = math.sqrt(max(0.0, (mean_c * (1.0 - mean_c)) / n_c + (mean_t * (1.0 - mean_t)) / n_t))
        z_stat = (diff / se_pool) if se_pool > 0.0 else 0.0
        p_val = float(2.0 * stats.norm.sf(abs(z_stat))) if se_pool > 0.0 else 1.0
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        ci_lower = diff - z_crit * se_unpool
        ci_upper = diff + z_crit * se_unpool
        test_used = "two_proportion_z_test"
        stat_val = z_stat
        dof: Optional[float] = None
    else:
        v_c = float(np.var(c_vals, ddof=1)) if n_c > 1 else 0.0
        v_t = float(np.var(t_vals, ddof=1)) if n_t > 1 else 0.0
        se_unpool = math.sqrt(max(0.0, v_c / n_c + v_t / n_t))
        if se_unpool == 0.0:
            stat_val = 0.0 if abs(diff) <= 1e-12 else math.copysign(float("inf"), diff)
            p_val = 1.0 if abs(diff) <= 1e-12 else 0.0
            dof = float(n_c + n_t - 2)
            ci_lower, ci_upper = diff, diff
        else:
            res = stats.ttest_ind(t_vals, c_vals, equal_var=False)
            stat_val = float(res.statistic)
            p_val = float(res.pvalue)
            dof = float(getattr(res, "df", n_c + n_t - 2))
            t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(dof, 1.0)))
            ci_lower = diff - t_crit * se_unpool
            ci_upper = diff + t_crit * se_unpool
        test_used = "welch_ttest"

    return {
        "test_used": test_used,
        "n_control": n_c,
        "n_treatment": n_t,
        "control_mean": round(mean_c, 6),
        "treatment_mean": round(mean_t, 6),
        "absolute_lift": round(diff, 6),
        "relative_lift": round(rel_lift, 6) if rel_lift is not None else None,
        "se": round(se_unpool, 6),
        "ci_lower": round(float(ci_lower), 6),
        "ci_upper": round(float(ci_upper), 6),
        "statistic": round(float(stat_val), 6) if math.isfinite(stat_val) else None,
        "degrees_of_freedom": round(dof, 4) if dof is not None and math.isfinite(dof) else None,
        "p_value": round(float(p_val), 8),
        "is_significant": bool(p_val < alpha),
    }


class ABExperimentOperator(BaseTypedOperator):
    """
    A/B Experimentation operator supporting:
    - action="analyze": SRM chi-square gate, ITT user/cluster aggregation, lift + CI, guardrails, rollout verdict.
    - action="power_sample_size": Exact per-arm sample size calculation with optional cluster DEFF.
    """

    tool_name = "ab_experiment"

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None,
    ) -> OperatorOutput:
        args = intent.arguments or {}
        action = str(args.get("action", "analyze")).strip().lower()
        if action not in {"analyze", "power_sample_size"}:
            return _fail_output("ab_experiment", "INVALID_ACTION", f"Unsupported ab_experiment action '{action}'. Use 'analyze' or 'power_sample_size'.", df if df is not None else pd.DataFrame())

        if action == "power_sample_size":
            return self._execute_power_sample_size(df if df is not None else pd.DataFrame(), args)

        if df is None or df.empty:
            return _fail_output("ab_experiment", "EMPTY_DATASET", "Dataset is empty; A/B experiment analysis requires observations.", df if df is not None else pd.DataFrame())

        variant_col = (
            args.get("variant_col")
            or args.get("treatment_col")
            or args.get("group_col")
            or (intent.grouping[0] if intent.grouping else None)
        )
        outcome_col = (
            args.get("outcome_col")
            or args.get("metric_col")
            or intent.target_column
            or (intent.subjects[0] if intent.subjects else None)
        )
        user_col = args.get("user_col") or args.get("cluster_col") or args.get("entity_col")
        guardrail_cols = args.get("guardrail_cols") or []
        if isinstance(guardrail_cols, str):
            guardrail_cols = [guardrail_cols]
        guardrail_cols = list(dict.fromkeys(guardrail_cols))
        guardrail_directions = args.get("guardrail_directions") or {}

        alpha = args.get("alpha", 0.05)
        srm_alpha = args.get("srm_alpha", 0.001)
        expected_ratio = args.get("expected_ratio", 0.5)
        mde = args.get("mde")

        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
            return _fail_output("ab_experiment", "INVALID_ALPHA", "alpha must be strictly between 0 and 1.", df)
        if isinstance(srm_alpha, bool) or not isinstance(srm_alpha, (int, float)) or not (0.0 < float(srm_alpha) < 1.0):
            return _fail_output("ab_experiment", "INVALID_ALPHA", "srm_alpha must be strictly between 0 and 1.", df)
        alpha = float(alpha)
        srm_alpha = float(srm_alpha)

        if not variant_col:
            return _fail_output("ab_experiment", "VARIANT_COLUMN_REQUIRED", "A/B analysis requires an explicit variant_col.", df)
        if not outcome_col:
            return _fail_output("ab_experiment", "OUTCOME_COLUMN_REQUIRED", "A/B analysis requires an explicit outcome_col.", df)

        req_cols = list(dict.fromkeys([variant_col, outcome_col] + ([user_col] if user_col else []) + guardrail_cols))
        missing = [c for c in req_cols if c not in df.columns]
        if missing:
            return _fail_output("ab_experiment", "COLUMN_NOT_FOUND", f"Column(s) {missing} not found in dataset.", df, columns=req_cols)

        if not (pd.api.types.is_numeric_dtype(df[outcome_col]) or pd.api.types.is_bool_dtype(df[outcome_col])):
            return _fail_output("ab_experiment", "INVALID_COLUMN_TYPE", f"Outcome column '{outcome_col}' must be numeric or boolean.", df, columns=req_cols)
        for gc in guardrail_cols:
            if not (pd.api.types.is_numeric_dtype(df[gc]) or pd.api.types.is_bool_dtype(df[gc])):
                return _fail_output("ab_experiment", "INVALID_COLUMN_TYPE", f"Guardrail column '{gc}' must be numeric or boolean.", df, columns=req_cols)

        work = df[req_cols].dropna(subset=[variant_col, outcome_col] + ([user_col] if user_col else [])).copy()
        work[outcome_col] = pd.to_numeric(work[outcome_col].astype(float) if pd.api.types.is_bool_dtype(work[outcome_col]) else work[outcome_col], errors="coerce")
        for gc in guardrail_cols:
            work[gc] = pd.to_numeric(work[gc].astype(float) if pd.api.types.is_bool_dtype(work[gc]) else work[gc], errors="coerce")
        work = work.dropna(subset=[outcome_col])
        if work.empty:
            return _fail_output("ab_experiment", "INSUFFICIENT_DATA", "No valid observations remain after removing missing variant/outcome rows.", df, columns=req_cols)

        warnings: List[str] = []
        work["_variant_str"] = work[variant_col].astype(str)

        # Optional user/cluster-level ITT aggregation
        unit_name = "rows"
        contaminated_units = 0
        if user_col:
            unit_name = f"unique_{user_col}"
            var_per_user = work.groupby(user_col, sort=False)["_variant_str"].nunique()
            contaminated_units = int((var_per_user > 1).sum())
            if contaminated_units > 0:
                warnings.append(
                    f"Detected {contaminated_units} unit(s) in '{user_col}' exposed to multiple variants; "
                    "retaining first assigned variant under Intention-to-Treat (ITT)."
                )
            agg_spec: Dict[str, Any] = {"_variant_str": "first", outcome_col: "mean"}
            for gc in guardrail_cols:
                agg_spec[gc] = "mean"
            unit_df = work.groupby(user_col, sort=False, as_index=False).agg(agg_spec)
        else:
            unit_df = work

        arm_counts = unit_df["_variant_str"].value_counts().to_dict()
        variants = sorted(arm_counts.keys(), key=str)
        if len(variants) < 2:
            return _fail_output("ab_experiment", "INSUFFICIENT_VARIANTS", f"A/B analysis requires at least 2 variants in '{variant_col}'; found {variants}.", df, columns=req_cols)

        # Resolve control vs treatment ordering deterministically
        control_arg = args.get("control_value")
        treatment_arg = args.get("treatment_value")
        if control_arg is not None and str(control_arg) in arm_counts:
            control_label = str(control_arg)
        else:
            priority = {"control": 0, "ctrl": 0, "baseline": 0, "a": 0, "0": 0, "false": 0}
            control_label = sorted(variants, key=lambda v: (priority.get(v.strip().lower(), 1), v))[0]

        if treatment_arg is not None and str(treatment_arg) in arm_counts and str(treatment_arg) != control_label:
            treatment_label = str(treatment_arg)
        else:
            other_arms = [v for v in variants if v != control_label]
            treatment_label = other_arms[0]

        if len(variants) > 2:
            warnings.append(f"Detected {len(variants)} variants ({variants}); primary lift compares '{treatment_label}' vs '{control_label}'.")

        # Expected proportions for SRM
        total_units = int(sum(arm_counts.values()))
        if isinstance(expected_ratio, dict):
            ratio_map = {str(k): float(v) for k, v in expected_ratio.items()}
            if set(ratio_map.keys()) != set(variants) or any(v <= 0 for v in ratio_map.values()) or not math.isclose(sum(ratio_map.values()), 1.0, rel_tol=1e-4, abs_tol=1e-4):
                return _fail_output("ab_experiment", "INVALID_EXPECTED_RATIO", "expected_ratio dict keys must match variants and sum to 1.0.", df, columns=req_cols)
            expected_counts = [total_units * ratio_map[v] for v in variants]
        elif isinstance(expected_ratio, (list, tuple)):
            if len(expected_ratio) != len(variants) or any(float(v) <= 0 for v in expected_ratio) or not math.isclose(sum(float(v) for v in expected_ratio), 1.0, rel_tol=1e-4, abs_tol=1e-4):
                return _fail_output("ab_experiment", "INVALID_EXPECTED_RATIO", "expected_ratio list length must match variants and sum to 1.0.", df, columns=req_cols)
            expected_counts = [total_units * float(r) for r in expected_ratio]
        elif isinstance(expected_ratio, (int, float)) and not isinstance(expected_ratio, bool):
            r = float(expected_ratio)
            if not (0.0 < r < 1.0):
                return _fail_output("ab_experiment", "INVALID_EXPECTED_RATIO", "expected_ratio float must be strictly between 0 and 1.", df, columns=req_cols)
            if len(variants) != 2:
                return _fail_output("ab_experiment", "INVALID_EXPECTED_RATIO", "Scalar expected_ratio applies only to 2-arm experiments; pass a dict for >2 arms.", df, columns=req_cols)
            expected_counts = [total_units * (1.0 - r if v == control_label else r) for v in variants]
        else:
            return _fail_output("ab_experiment", "INVALID_EXPECTED_RATIO", "Invalid expected_ratio format.", df, columns=req_cols)

        observed_counts = [int(arm_counts[v]) for v in variants]
        srm_stat, srm_p = stats.chisquare(f_obs=observed_counts, f_exp=expected_counts)
        srm_failed = bool(float(srm_p) < srm_alpha)
        srm_check = {
            "chi2_statistic": round(float(srm_stat), 6),
            "p_value": round(float(srm_p), 8),
            "srm_threshold": srm_alpha,
            "srm_failed": srm_failed,
            "unit": unit_name,
            "observed_counts": {v: int(arm_counts[v]) for v in variants},
            "expected_counts": {v: round(float(exp), 2) for v, exp in zip(variants, expected_counts)},
        }

        c_series = unit_df.loc[unit_df["_variant_str"] == control_label, outcome_col].dropna().to_numpy(dtype=float)
        t_series = unit_df.loc[unit_df["_variant_str"] == treatment_label, outcome_col].dropna().to_numpy(dtype=float)
        if len(c_series) < 2 or len(t_series) < 2:
            return _fail_output("ab_experiment", "INSUFFICIENT_DATA", "Each experiment arm requires at least 2 valid observations.", df, columns=req_cols)

        combined_vals = np.concatenate([c_series, t_series])
        is_binary = bool(set(np.unique(combined_vals).tolist()).issubset({0.0, 1.0}))
        primary_effect = _two_sample_effect_test(c_series, t_series, alpha=alpha, is_binary=is_binary)
        primary_effect["control_variant"] = control_label
        primary_effect["treatment_variant"] = treatment_label

        # Guardrail evaluations + Benjamini-Hochberg FDR
        guardrail_results: List[Dict[str, Any]] = []
        raw_gc_pvals: List[float] = []
        for gc in guardrail_cols:
            gc_c = unit_df.loc[unit_df["_variant_str"] == control_label, gc].dropna().to_numpy(dtype=float)
            gc_t = unit_df.loc[unit_df["_variant_str"] == treatment_label, gc].dropna().to_numpy(dtype=float)
            if len(gc_c) < 2 or len(gc_t) < 2:
                guardrail_results.append({"metric": gc, "status": "INSUFFICIENT_DATA", "degraded": False})
                continue
            gc_bin = bool(set(np.unique(np.concatenate([gc_c, gc_t])).tolist()).issubset({0.0, 1.0}))
            gc_eff = _two_sample_effect_test(gc_c, gc_t, alpha=alpha, is_binary=gc_bin)
            gc_eff["metric"] = gc
            gc_eff["direction_rule"] = str(guardrail_directions.get(gc, "two_sided")).lower()
            guardrail_results.append(gc_eff)
            raw_gc_pvals.append(float(gc_eff["p_value"]))

        if raw_gc_pvals:
            adj_gc = StatisticalTestOperator.adjust_multiple_comparisons(raw_gc_pvals, method="fdr_bh", alpha=alpha)
            valid_idx = 0
            for item in guardrail_results:
                if "p_value" not in item:
                    continue
                p_adj = float(adj_gc["adjusted_p_values"][valid_idx])
                item["p_adjusted"] = p_adj
                item["is_significant_fdr"] = bool(adj_gc["reject_null"][valid_idx])
                rule = item["direction_rule"]
                lift = float(item["absolute_lift"])
                sig = item["is_significant_fdr"] if len(raw_gc_pvals) > 1 else bool(item["p_value"] < alpha)
                if rule == "lower_is_better":
                    item["degraded"] = bool(sig and lift > 0.0)
                elif rule == "higher_is_better":
                    item["degraded"] = bool(sig and lift < 0.0)
                else:
                    item["degraded"] = bool(sig)
                valid_idx += 1

        any_guardrail_degraded = any(bool(g.get("degraded", False)) for g in guardrail_results)

        # Decision Engine
        if srm_failed:
            decision = "SRM_INVALID"
            warnings.append(
                f"CRITICAL: Sample Ratio Mismatch detected (chi2={srm_check['chi2_statistic']}, p={srm_check['p_value']:.4e} < {srm_alpha}). "
                "Traffic split violates experimental design; treatment inference is invalid."
            )
        elif any_guardrail_degraded:
            decision = "GUARDRAIL_DEGRADED"
        elif primary_effect["is_significant"]:
            if mde is not None and abs(float(primary_effect["absolute_lift"])) < float(mde):
                decision = "NO_EFFECT"
            else:
                decision = "GRADUAL_ROLLOUT"
        else:
            if mde is not None:
                mde_f = float(mde)
                if abs(float(primary_effect["ci_lower"])) >= mde_f or abs(float(primary_effect["ci_upper"])) >= mde_f:
                    decision = "INCONCLUSIVE"
                else:
                    decision = "NO_EFFECT"
            else:
                if min(len(c_series), len(t_series)) < 30 or float(primary_effect["p_value"]) < 0.20:
                    decision = "INCONCLUSIVE"
                else:
                    decision = "NO_EFFECT"

        arm_rows = []
        for v in variants:
            vals = unit_df.loc[unit_df["_variant_str"] == v, outcome_col].dropna().to_numpy(dtype=float)
            n_v = len(vals)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if n_v > 1 else 0.0
            se_v = std_v / math.sqrt(n_v) if n_v > 0 else 0.0
            t_crit_v = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(n_v - 1, 1)))
            arm_rows.append({
                "variant": v,
                "role": "control" if v == control_label else ("treatment" if v == treatment_label else "variant"),
                "n_units": int(n_v),
                "expected_units": round(float(srm_check["expected_counts"][v]), 2),
                "outcome_mean": round(mean_v, 6),
                "outcome_std": round(std_v, 6),
                "ci_lower": round(mean_v - t_crit_v * se_v, 6),
                "ci_upper": round(mean_v + t_crit_v * se_v, 6),
                "srm_failed": srm_failed,
                "decision": decision,
            })
        res_df = pd.DataFrame(arm_rows)

        chart_req = _requested_chart_type(intent, "bar")
        img_b64: Optional[str] = None
        plotly_spec: Optional[Dict[str, Any]] = None
        final_chart_type = "none"
        if chart_req != "none":
            final_chart_type = "bar"
            labels = res_df["variant"].tolist()
            means = res_df["outcome_mean"].tolist()
            err_hi = [max(0.0, round(float(hi - m), 6)) for m, hi in zip(means, res_df["ci_upper"].tolist())]
            if _MATPLOTLIB_AVAILABLE and plt is not None:
                plt.figure(figsize=(7.5, 4.5))
                colors = ["#64748b" if r == "control" else "#3b82f6" for r in res_df["role"].tolist()]
                plt.bar(labels, means, yerr=err_hi, capsize=6, color=colors, alpha=0.85, edgecolor="#1e293b")
                plt.title(f"A/B Experiment ({outcome_col} by {variant_col}) — Decision: {decision}")
                plt.ylabel(f"Mean {outcome_col}")
                plt.grid(True, axis="y", alpha=0.3)
                plt.tight_layout()
                img_b64 = _fig_to_base64()

            plotly_spec = {
                "data": [{
                    "type": "bar",
                    "x": labels,
                    "y": means,
                    "error_y": {"type": "data", "array": err_hi, "visible": True},
                    "name": outcome_col,
                }],
                "layout": {
                    "title": f"A/B Experiment ({outcome_col} by {variant_col}) — {decision}",
                    "xaxis": {"title": variant_col},
                    "yaxis": {"title": outcome_col},
                },
            }

        cols_used = list(dict.fromkeys(req_cols + [c for c in (intent.subjects or []) if c in df.columns]))
        finding = (
            f"A/B Experiment analysis (`{outcome_col}` by `{variant_col}`, decision=**{decision}**): "
            f"SRM chi2={srm_check['chi2_statistic']:.4f} (p={srm_check['p_value']:.4e}, srm_failed={srm_failed}). "
            f"Treatment '{treatment_label}' vs Control '{control_label}': "
            f"lift={primary_effect['absolute_lift']:+.6g} (95% CI [{primary_effect['ci_lower']:.6g}, {primary_effect['ci_upper']:.6g}], "
            f"p={primary_effect['p_value']:.6g}, test={primary_effect['test_used']})."
        )
        repro_code = (
            "# DataPilot DS Engine: A/B Experiment SRM + Treatment Effect Analysis\n"
            "from scipy import stats\nimport pandas as pd\n\n"
            f"variant_col = {variant_col!r}\noutcome_col = {outcome_col!r}\n"
            f"control_label = {control_label!r}\ntreatment_label = {treatment_label!r}\n"
            "counts = df[variant_col].astype(str).value_counts()\n"
            f"srm_res = stats.chisquare([counts[control_label], counts[treatment_label]])\n"
            "c_vals = df[df[variant_col].astype(str) == control_label][outcome_col].dropna()\n"
            "t_vals = df[df[variant_col].astype(str) == treatment_label][outcome_col].dropna()\n"
            "tt = stats.ttest_ind(t_vals, c_vals, equal_var=False)\n"
            "print(f'SRM p={srm_res.pvalue:.4e}, Lift={t_vals.mean()-c_vals.mean():.6f}, p={tt.pvalue:.4e}')\n"
        )

        manifest = ExecutionManifest(
            operator="ab_experiment",
            columns_used=cols_used,
            statistics_computed=["srm_chi2", "srm_p_value", "absolute_lift", "confidence_interval_95", "p_value"],
            chart_type=final_chart_type,
            row_count_in=len(df),
            row_count_out=len(res_df),
            partitioned_by=user_col,
            assumptions=[
                f"SRM gate threshold p < {srm_alpha:g}",
                f"Unit of analysis: {unit_name}",
                f"Primary hypothesis test: {primary_effect['test_used']} (alpha={alpha:g})",
            ],
            warnings=warnings,
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={
                "action": "analyze",
                "records": res_df.to_dict(orient="records"),
                "columns": list(res_df.columns),
                "row_count": len(res_df),
                "decision": decision,
                "srm_failed": srm_failed,
                "srm_check": srm_check,
                "primary_effect": primary_effect,
                "guardrails": guardrail_results,
                "contaminated_units": contaminated_units,
            },
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=finding,
            reproducible_code=repro_code,
        )

    def _execute_power_sample_size(self, df: pd.DataFrame, args: Dict[str, Any]) -> OperatorOutput:
        baseline = args.get("baseline")
        if baseline is None:
            baseline = args.get("baseline_rate", args.get("baseline_mean"))
        delta = args.get("delta")
        if delta is None:
            delta = args.get("mde", args.get("minimum_detectable_effect"))
        alpha = args.get("alpha", 0.05)
        power = args.get("power", 0.80)
        std = args.get("std", args.get("baseline_std"))
        metric_type = args.get("metric_type")
        cluster_size = args.get("cluster_size", args.get("m", 1))
        icc = args.get("icc", args.get("rho", 0.0))

        if baseline is None or isinstance(baseline, bool) or not isinstance(baseline, (int, float)) or not math.isfinite(float(baseline)):
            return _fail_output("ab_experiment", "INVALID_BASELINE", "power_sample_size requires a finite numeric baseline rate or mean.", df)
        baseline = float(baseline)

        if delta is None or isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(float(delta)) or float(delta) <= 0.0:
            return _fail_output("ab_experiment", "INVALID_MDE", "power_sample_size requires a strictly positive finite MDE (delta > 0).", df)
        delta = float(delta)

        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
            return _fail_output("ab_experiment", "INVALID_ALPHA", "alpha must be strictly between 0 and 1.", df)
        if isinstance(power, bool) or not isinstance(power, (int, float)) or not (0.0 < float(power) < 1.0):
            return _fail_output("ab_experiment", "INVALID_POWER", "power must be strictly between 0 and 1.", df)
        alpha, power = float(alpha), float(power)

        if isinstance(cluster_size, bool) or not isinstance(cluster_size, (int, float)) or float(cluster_size) < 1.0:
            return _fail_output("ab_experiment", "INVALID_DEFF_PARAMS", "cluster_size (m) must be >= 1.", df)
        if isinstance(icc, bool) or not isinstance(icc, (int, float)) or not (0.0 <= float(icc) <= 1.0):
            return _fail_output("ab_experiment", "INVALID_DEFF_PARAMS", "icc (rho) must be in [0, 1].", df)
        m = float(cluster_size)
        rho = float(icc)

        if metric_type is None:
            metric_type = "continuous" if std is not None else "proportion"
        metric_type = str(metric_type).strip().lower()
        if metric_type not in {"proportion", "continuous"}:
            return _fail_output("ab_experiment", "INVALID_ARGUMENTS", "metric_type must be 'proportion' or 'continuous'.", df)

        z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
        z_beta = float(stats.norm.ppf(power))

        if metric_type == "proportion":
            if not (0.0 < baseline < 1.0):
                return _fail_output("ab_experiment", "INVALID_BASELINE", "Proportion baseline rate must be strictly between 0 and 1.", df)
            p2 = baseline + delta
            if p2 >= 1.0:
                p2 = baseline - delta
            if not (0.0 < p2 < 1.0):
                return _fail_output("ab_experiment", "INVALID_MDE", "Baseline +/- delta must lie strictly inside (0, 1).", df)
            p_bar = 0.5 * (baseline + p2)
            num = (z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_beta * math.sqrt(baseline * (1.0 - baseline) + p2 * (1.0 - p2))) ** 2
            n_unadj = int(math.ceil(num / (delta ** 2)))
        else:
            if std is None or isinstance(std, bool) or not isinstance(std, (int, float)) or not math.isfinite(float(std)) or float(std) <= 0.0:
                return _fail_output("ab_experiment", "INVALID_ARGUMENTS", "Continuous power calculation requires strictly positive std.", df)
            std = float(std)
            n_unadj = int(math.ceil((2.0 * (std ** 2) * ((z_alpha + z_beta) ** 2)) / (delta ** 2)))

        deff = 1.0 + (m - 1.0) * rho
        n_adj = int(math.ceil(n_unadj * deff))
        clusters_per_arm = int(math.ceil(n_adj / m)) if m > 1.0 else n_adj
        total_n = int(2 * n_adj)

        rec = {
            "metric_type": metric_type,
            "baseline": baseline,
            "mde_delta": delta,
            "alpha": alpha,
            "power": power,
            "cluster_size_m": m,
            "icc_rho": rho,
            "deff": round(deff, 6),
            "sample_size_per_arm_unadjusted": n_unadj,
            "sample_size_per_arm": n_adj,
            "clusters_per_arm": clusters_per_arm,
            "total_sample_size": total_n,
        }
        res_df = pd.DataFrame([rec])
        finding = (
            f"Power analysis ({metric_type}, baseline={baseline:g}, MDE={delta:g}, alpha={alpha:g}, power={power:g}): "
            f"requires **{n_adj:,} observations per arm** (**{total_n:,} total**; unadjusted={n_unadj:,}, DEFF={deff:.4f})."
        )
        repro_code = (
            "# DataPilot DS Engine: A/B Experiment Power & Sample Size (with optional Cluster DEFF)\n"
            "import math\nfrom scipy import stats\n\n"
            f"baseline = {baseline!r}\ndelta = {delta!r}\nalpha = {alpha!r}\npower = {power!r}\n"
            f"m = {m!r}\nrho = {rho!r}\n"
            "z_a = stats.norm.ppf(1.0 - alpha / 2.0)\nz_b = stats.norm.ppf(power)\n"
            "deff = 1.0 + (m - 1.0) * rho\n"
            + (
                "p2 = baseline + delta if baseline + delta < 1.0 else baseline - delta\n"
                "p_bar = 0.5 * (baseline + p2)\n"
                "n_unadj = math.ceil((z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(baseline * (1 - baseline) + p2 * (1 - p2))) ** 2 / (delta ** 2))\n"
                if metric_type == "proportion"
                else f"std = {std!r}\nn_unadj = math.ceil(2 * (std ** 2) * ((z_a + z_b) ** 2) / (delta ** 2))\n"
            )
            + "n_per_arm = math.ceil(n_unadj * deff)\nprint('Required per arm:', n_per_arm, 'Total:', 2 * n_per_arm)\n"
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={
                "action": "power_sample_size",
                "records": [rec],
                "columns": list(res_df.columns),
                "row_count": 1,
                **rec,
            },
            dataframe=res_df,
            manifest=ExecutionManifest(
                operator="ab_experiment",
                columns_used=[],
                statistics_computed=["sample_size_per_arm", "deff", "total_sample_size"],
                chart_type="none",
                row_count_in=len(df),
                row_count_out=1,
                assumptions=[f"Two-sided test alpha={alpha:g}, power={power:g}", f"Cluster DEFF = 1 + (m - 1)*rho = {deff:.4f}"],
            ),
            written_finding=finding,
            reproducible_code=repro_code,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 3. SIMPSON'S PARADOX & CONFOUNDER STRATIFICATION OPERATOR
# ══════════════════════════════════════════════════════════════════════════════

class SimpsonParadoxAndConfounderOperator(BaseTypedOperator):
    """
    Stratifies a bivariate correlation (col_x vs col_y) or group difference
    (metric_col across group_col) over candidate confounder columns, detects
    Simpson's Paradox sign reversals, enforces minimum stratum sizes, and
    applies Benjamini-Hochberg FDR adjustment across strata.
    """

    tool_name = "simpson_paradox_check"

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None,
    ) -> OperatorOutput:
        if df is None or df.empty:
            return _fail_output("simpson_paradox_check", "EMPTY_DATASET", "Dataset is empty.", df if df is not None else pd.DataFrame())

        args = intent.arguments or {}
        metric_col = args.get("metric_col") or args.get("outcome_col") or intent.target_column
        group_col = args.get("group_col") or args.get("treatment_col") or (intent.grouping[0] if intent.grouping else None)

        col_x = args.get("col_x")
        col_y = args.get("col_y")
        raw_cols = args.get("columns") or intent.subjects or []
        if (not col_x or not col_y) and isinstance(raw_cols, list) and len(raw_cols) == 2 and not (metric_col and group_col):
            col_x, col_y = raw_cols[0], raw_cols[1]

        raw_confounders = args.get("confounder_cols") or args.get("strata_cols") or args.get("stratify_by") or []
        confounder_cols = [raw_confounders] if isinstance(raw_confounders, str) else list(raw_confounders)
        confounder_cols = list(dict.fromkeys(confounder_cols))

        if not confounder_cols:
            return _fail_output("simpson_paradox_check", "CONFOUNDER_COLUMNS_REQUIRED", "Simpson's paradox check requires explicit confounder_cols.", df)

        if metric_col and group_col:
            mode = "group_effect"
            primary_cols = [metric_col, group_col]
        elif col_x and col_y:
            mode = "correlation"
            primary_cols = [col_x, col_y]
        else:
            return _fail_output(
                "simpson_paradox_check",
                "ANALYSIS_SPEC_REQUIRED",
                "Provide either (metric_col + group_col) or (col_x + col_y) for Simpson's paradox stratification.",
                df,
            )

        all_cols = list(dict.fromkeys(primary_cols + confounder_cols))
        missing = [c for c in all_cols if c not in df.columns]
        if missing:
            return _fail_output("simpson_paradox_check", "COLUMN_NOT_FOUND", f"Column(s) {missing} not found in dataset.", df, columns=all_cols)

        alpha = args.get("alpha", 0.05)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
            return _fail_output("simpson_paradox_check", "INVALID_ALPHA", "alpha must be strictly between 0 and 1.", df, columns=all_cols)
        alpha = float(alpha)

        min_stratum_size = int(args.get("min_stratum_size", 5))
        if min_stratum_size < 3:
            min_stratum_size = 3
        fdr_method = str(args.get("fdr_method", "fdr_bh")).strip().lower()
        if fdr_method not in {"fdr_bh", "bonferroni", "holm"}:
            return _fail_output("simpson_paradox_check", "INVALID_ARGUMENTS", f"Unsupported fdr_method '{fdr_method}'.", df, columns=all_cols)

        corr_method = str(args.get("method", "pearson")).strip().lower()
        if corr_method not in {"pearson", "spearman"}:
            return _fail_output("simpson_paradox_check", "INVALID_ARGUMENTS", "Correlation method must be 'pearson' or 'spearman'.", df, columns=all_cols)

        work = df[all_cols].copy()
        warnings: List[str] = []

        if mode == "group_effect":
            if pd.api.types.is_bool_dtype(work[metric_col]):
                work[metric_col] = work[metric_col].astype(float)
            elif not pd.api.types.is_numeric_dtype(work[metric_col]):
                return _fail_output("simpson_paradox_check", "INVALID_COLUMN_TYPE", f"metric_col '{metric_col}' must be numeric or boolean.", df, columns=all_cols)

            work = work.dropna(subset=[metric_col, group_col]).copy()
            work["_group_str"] = work[group_col].astype(str)
            unique_groups = sorted(work["_group_str"].unique().tolist(), key=str)
            if len(unique_groups) < 2:
                return _fail_output("simpson_paradox_check", "INSUFFICIENT_GROUPS", f"group_col '{group_col}' requires at least 2 groups.", df, columns=all_cols)

            ctrl_arg = args.get("control_group") or args.get("reference_group")
            trt_arg = args.get("treatment_group") or args.get("comparison_group")
            if ctrl_arg is not None and str(ctrl_arg) in unique_groups:
                ref_group = str(ctrl_arg)
            else:
                priority = {"control": 0, "ctrl": 0, "baseline": 0, "a": 0, "0": 0, "false": 0}
                ref_group = sorted(unique_groups, key=lambda g: (priority.get(g.strip().lower(), 1), g))[0]

            if trt_arg is not None and str(trt_arg) in unique_groups and str(trt_arg) != ref_group:
                cmp_group = str(trt_arg)
            else:
                cmp_group = [g for g in unique_groups if g != ref_group][0]

            if len(unique_groups) > 2:
                work = work[work["_group_str"].isin([ref_group, cmp_group])].copy()
                warnings.append(f"Restricted comparison to '{cmp_group}' vs '{ref_group}' out of {len(unique_groups)} levels.")

            def _eval_slice(sub_df: pd.DataFrame) -> Tuple[Optional[float], Optional[float], str]:
                g0 = sub_df.loc[sub_df["_group_str"] == ref_group, metric_col].to_numpy(dtype=float)
                g1 = sub_df.loc[sub_df["_group_str"] == cmp_group, metric_col].to_numpy(dtype=float)
                if len(g0) < 2 or len(g1) < 2:
                    return None, None, "insufficient_arm_size"
                eff = float(np.mean(g1) - np.mean(g0))
                if np.var(g0, ddof=1) == 0.0 and np.var(g1, ddof=1) == 0.0:
                    pval = 1.0 if abs(eff) <= 1e-12 else 0.0
                else:
                    _, pval_raw = stats.ttest_ind(g1, g0, equal_var=False)
                    pval = float(pval_raw) if math.isfinite(float(pval_raw)) else 1.0
                return eff, pval, "ok"

            effect_label = f"mean_diff({cmp_group} - {ref_group})"
        else:
            for col in (col_x, col_y):
                if not pd.api.types.is_numeric_dtype(work[col]) or pd.api.types.is_bool_dtype(work[col]):
                    return _fail_output("simpson_paradox_check", "INVALID_COLUMN_TYPE", f"Correlation column '{col}' must be numeric.", df, columns=all_cols)
            work = work.dropna(subset=[col_x, col_y]).copy()
            if len(work) < 3:
                return _fail_output("simpson_paradox_check", "INSUFFICIENT_DATA", "Need at least 3 valid numeric pairs.", df, columns=all_cols)

            def _eval_slice(sub_df: pd.DataFrame) -> Tuple[Optional[float], Optional[float], str]:
                if len(sub_df) < 3:
                    return None, None, "insufficient_pairs"
                x_arr = sub_df[col_x].to_numpy(dtype=float)
                y_arr = sub_df[col_y].to_numpy(dtype=float)
                if np.std(x_arr) == 0.0 or np.std(y_arr) == 0.0:
                    return None, None, "zero_variance"
                res = stats.pearsonr(x_arr, y_arr) if corr_method == "pearson" else stats.spearmanr(x_arr, y_arr)
                return float(res.statistic), float(res.pvalue), "ok"

            effect_label = f"{corr_method}_r({col_x}, {col_y})"

        agg_effect, agg_p, agg_status = _eval_slice(work)
        if agg_effect is None or agg_p is None:
            return _fail_output("simpson_paradox_check", "INSUFFICIENT_DATA", f"Aggregate effect undefined ({agg_status}).", df, columns=all_cols)

        def _direction(val: float) -> str:
            if val > 1e-9:
                return "positive"
            if val < -1e-9:
                return "negative"
            return "zero"

        agg_direction = _direction(agg_effect)

        stratum_records: List[Dict[str, Any]] = []
        valid_p_indices: List[int] = []
        valid_p_values: List[float] = []

        for conf in confounder_cols:
            if conf in primary_cols:
                continue
            conf_series = work[conf].dropna()
            if conf_series.empty:
                warnings.append(f"Confounder '{conf}' has no non-null values.")
                continue

            if pd.api.types.is_numeric_dtype(conf_series) and not pd.api.types.is_bool_dtype(conf_series) and conf_series.nunique() > 12:
                try:
                    strata_labels = pd.qcut(work[conf], q=4, duplicates="drop").astype(str)
                    warnings.append(f"Continuous confounder '{conf}' discretized into quartile strata for stratification.")
                except Exception:
                    strata_labels = work[conf].astype(str)
            else:
                strata_labels = work[conf].astype(str)

            work["_stratum_tmp"] = strata_labels
            for stratum_val in sorted(work.loc[work[conf].notna(), "_stratum_tmp"].unique().tolist(), key=str):
                sub = work[work["_stratum_tmp"] == stratum_val]
                n_s = int(len(sub))
                if n_s < min_stratum_size:
                    stratum_records.append({
                        "confounder": conf,
                        "stratum": stratum_val,
                        "n": n_s,
                        "effect": None,
                        "direction": "underpowered",
                        "p_value": None,
                        "p_adjusted": None,
                        "significant_fdr": False,
                        "reversed_vs_aggregate": False,
                        "underpowered": True,
                        "note": f"n={n_s} < min_stratum_size={min_stratum_size}",
                    })
                    continue

                eff_s, p_s, st_s = _eval_slice(sub)
                if eff_s is None or p_s is None:
                    stratum_records.append({
                        "confounder": conf,
                        "stratum": stratum_val,
                        "n": n_s,
                        "effect": None,
                        "direction": st_s,
                        "p_value": None,
                        "p_adjusted": None,
                        "significant_fdr": False,
                        "reversed_vs_aggregate": False,
                        "underpowered": True,
                        "note": st_s,
                    })
                    continue

                dir_s = _direction(eff_s)
                reversed_flag = (dir_s != "zero" and agg_direction != "zero" and dir_s != agg_direction)
                idx = len(stratum_records)
                stratum_records.append({
                    "confounder": conf,
                    "stratum": stratum_val,
                    "n": n_s,
                    "effect": round(float(eff_s), 6),
                    "direction": dir_s,
                    "p_value": round(float(p_s), 8),
                    "p_adjusted": None,
                    "significant_fdr": False,
                    "reversed_vs_aggregate": reversed_flag,
                    "underpowered": False,
                    "note": "sign_reversed" if reversed_flag else "consistent",
                })
                valid_p_indices.append(idx)
                valid_p_values.append(float(p_s))

        if not stratum_records:
            return _fail_output("simpson_paradox_check", "INSUFFICIENT_DATA", "No valid strata available across requested confounder columns.", df, columns=all_cols)

        fdr_summary: Optional[Dict[str, Any]] = None
        if valid_p_values:
            fdr_summary = StatisticalTestOperator.adjust_multiple_comparisons(valid_p_values, method=fdr_method, alpha=alpha)
            for pos, rec_idx in enumerate(valid_p_indices):
                stratum_records[rec_idx]["p_adjusted"] = fdr_summary["adjusted_p_values"][pos]
                stratum_records[rec_idx]["significant_fdr"] = bool(fdr_summary["reject_null"][pos])

        evaluated = [r for r in stratum_records if not r["underpowered"] and r["effect"] is not None]
        reversed_strata = [r for r in evaluated if r["reversed_vs_aggregate"]]
        simpson_detected = len(reversed_strata) > 0
        if not evaluated:
            reversal_type = "none"
        elif len(reversed_strata) == len(evaluated):
            reversal_type = "complete"
        elif len(reversed_strata) > 0:
            reversal_type = "partial"
        else:
            reversal_type = "none"

        # Weighted stratum-adjusted pooled effect (per first confounder with valid strata, or across evaluated strata)
        adjusted_effect: Optional[float] = None
        if evaluated:
            total_w = sum(r["n"] for r in evaluated)
            if total_w > 0:
                adjusted_effect = round(float(sum(r["effect"] * r["n"] for r in evaluated) / total_w), 6)

        res_df = pd.DataFrame(stratum_records)

        chart_req = _requested_chart_type(intent, "bar")
        img_b64: Optional[str] = None
        plotly_spec: Optional[Dict[str, Any]] = None
        final_chart_type = "none"
        if chart_req != "none" and evaluated:
            final_chart_type = "bar"
            labels = ["AGGREGATE"] + [f"{r['confounder']}={r['stratum']}" for r in evaluated]
            values = [round(float(agg_effect), 6)] + [float(r["effect"]) for r in evaluated]
            colors = ["#0f172a"] + ["#ef4444" if r["reversed_vs_aggregate"] else "#10b981" for r in evaluated]

            if _MATPLOTLIB_AVAILABLE and plt is not None:
                plt.figure(figsize=(9, max(4.0, 0.5 * len(labels) + 1.5)))
                y_pos = np.arange(len(labels))
                plt.barh(y_pos, values, color=colors, alpha=0.85, edgecolor="#1e293b")
                plt.axvline(0.0, color="#64748b", linestyle="--", linewidth=1)
                plt.yticks(y_pos, labels)
                plt.xlabel(effect_label)
                plt.title(f"Simpson's Paradox & Confounder Check ({'DETECTED' if simpson_detected else 'No Reversal'})")
                plt.tight_layout()
                img_b64 = _fig_to_base64()

            plotly_spec = {
                "data": [{
                    "type": "bar",
                    "orientation": "h",
                    "x": values,
                    "y": labels,
                    "marker": {"color": colors},
                    "name": effect_label,
                }],
                "layout": {
                    "title": f"Simpson's Paradox Check ({effect_label})",
                    "xaxis": {"title": effect_label, "zeroline": True},
                },
            }

        cols_used = list(dict.fromkeys(all_cols + [c for c in (intent.subjects or []) if c in df.columns]))
        verdict = f"SIMPSON'S PARADOX DETECTED ({reversal_type} reversal)" if simpson_detected else "NO SIGN REVERSAL DETECTED"
        finding = (
            f"{verdict} for {effect_label}: aggregate effect = `{agg_effect:.6g}` ({agg_direction}, p={agg_p:.4e}); "
            f"across {len(evaluated)} adequately powered strata, {len(reversed_strata)} exhibited sign reversal "
            f"(stratum-weighted adjusted effect = {adjusted_effect}). Multiple strata tested with {fdr_method.upper()} FDR."
        )
        repro_code = (
            "# DataPilot DS Engine: Simpson's Paradox & Confounder Stratification\n"
            "import pandas as pd\nfrom scipy import stats\n"
            "from statsmodels.stats.multitest import multipletests\n\n"
            f"confounder_cols = {confounder_cols!r}\n"
            f"min_stratum_size = {min_stratum_size!r}\n"
            "# Compute aggregate effect and compare against each stratum direction with FDR adjustment.\n"
        )

        manifest = ExecutionManifest(
            operator="simpson_paradox_check",
            columns_used=cols_used,
            statistics_computed=["aggregate_effect", "stratum_effects", f"p_adjusted_{fdr_method}", "simpson_paradox_flag"],
            chart_type=final_chart_type,
            row_count_in=len(df),
            row_count_out=len(res_df),
            assumptions=[
                f"Minimum stratum sample size = {min_stratum_size}",
                f"Multiple comparisons controlled via {fdr_method} at alpha={alpha:g}",
            ],
            warnings=warnings,
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={
                "records": res_df.to_dict(orient="records"),
                "columns": list(res_df.columns),
                "row_count": len(res_df),
                "analysis_mode": mode,
                "effect_label": effect_label,
                "aggregate_effect": round(float(agg_effect), 6),
                "aggregate_direction": agg_direction,
                "aggregate_p_value": round(float(agg_p), 8),
                "confounder_adjusted_effect": adjusted_effect,
                "simpson_paradox_detected": simpson_detected,
                "reversal_type": reversal_type,
                "reversed_strata_count": len(reversed_strata),
                "evaluated_strata_count": len(evaluated),
                "fdr_summary": fdr_summary,
            },
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=finding,
            reproducible_code=repro_code,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 4. GENERIC EVENT-STREAM SESSIONIZATION OPERATOR
# ══════════════════════════════════════════════════════════════════════════════

class SessionizationOperator(BaseTypedOperator):
    """
    Generic, domain-agnostic event-stream sessionizer.
    Normalizes timestamps to UTC, splits sessions by entity/item/timeout/terminal state,
    merges overlapping playhead intervals via merge_intervals() to avoid seek/replay
    double-counting, distinguishes completed vs early_exit vs unknown_exit, and
    reconciles every input event (input_events == accounted_events + orphan_events).
    """

    tool_name = "sessionize_events"

    _DEFAULT_START = {"start", "play", "open", "begin", "session_start", "load"}
    _DEFAULT_ACTIVE = {"heartbeat", "progress", "tick", "playing", "resume", "active", "watch", "step"}
    _DEFAULT_PAUSE = {"pause", "buffer", "stall", "wait"}
    _DEFAULT_SEEK = {"seek", "jump", "skip"}
    _DEFAULT_COMPLETE = {"complete", "completed", "finish", "finished", "end_complete", "success"}
    _DEFAULT_EXIT = {"exit", "stop", "close", "abort", "quit", "abandon", "drop", "early_exit", "end"}
    _DEFAULT_CRASH = {"crash", "error", "disconnect", "timeout", "drop_connection", "fatal"}

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None,
    ) -> OperatorOutput:
        if df is None or df.empty:
            return _fail_output("sessionize_events", "EMPTY_DATASET", "Dataset is empty; sessionization requires event rows.", df if df is not None else pd.DataFrame())

        args = intent.arguments or {}
        tc = intent.time_context

        entity_col = args.get("entity_col") or args.get("entity_id") or (tc.entity_id if tc else None)
        timestamp_col = args.get("timestamp_col") or args.get("time_col") or args.get("time_column") or intent.time_column or (tc.time_column if tc else None)
        event_col = args.get("event_col") or args.get("event_column") or (tc.event_column if tc else None)
        item_col = args.get("item_col") or args.get("content_col") or args.get("session_item_col")
        position_col = args.get("position_col") or args.get("playhead_col") or args.get("offset_col")
        interval_end_col = args.get("interval_end_col") or args.get("position_end_col")
        duration_col = args.get("duration_col") or args.get("total_duration_col")

        if not entity_col:
            return _fail_output("sessionize_events", "ENTITY_COLUMN_REQUIRED", "Sessionization requires an explicit entity_col.", df)
        if not timestamp_col:
            return _fail_output("sessionize_events", "NO_TEMPORAL_COLUMN", "Sessionization requires an explicit timestamp_col.", df)
        if not event_col:
            return _fail_output("sessionize_events", "EVENT_COLUMN_REQUIRED", "Sessionization requires an explicit event_col.", df)

        req_cols = [entity_col, timestamp_col, event_col] + [c for c in (item_col, position_col, interval_end_col, duration_col) if c]
        missing = [c for c in req_cols if c not in df.columns]
        if missing:
            return _fail_output("sessionize_events", "COLUMN_NOT_FOUND", f"Column(s) {missing} not found in dataset.", df, columns=req_cols)

        session_timeout_sec = args.get("session_timeout_sec", 1800.0)
        if isinstance(session_timeout_sec, bool) or not isinstance(session_timeout_sec, (int, float)) or float(session_timeout_sec) <= 0:
            return _fail_output("sessionize_events", "INVALID_ARGUMENTS", "session_timeout_sec must be strictly positive.", df, columns=req_cols)
        session_timeout_sec = float(session_timeout_sec)

        completion_threshold = float(args.get("completion_threshold", 0.90))
        if not (0.0 < completion_threshold <= 1.0):
            return _fail_output("sessionize_events", "INVALID_ARGUMENTS", "completion_threshold must be in (0, 1].", df, columns=req_cols)

        require_start_event = bool(args.get("require_start_event", False))

        for num_col in (position_col, interval_end_col, duration_col):
            if num_col and not pd.api.types.is_numeric_dtype(df[num_col]):
                return _fail_output("sessionize_events", "INVALID_COLUMN_TYPE", f"Column '{num_col}' must be numeric.", df, columns=req_cols)

        start_set = {s.strip().lower() for s in (args.get("start_events") or self._DEFAULT_START)}
        active_set = {s.strip().lower() for s in (args.get("active_events") or self._DEFAULT_ACTIVE)}
        pause_set = {s.strip().lower() for s in (args.get("pause_events") or self._DEFAULT_PAUSE)}
        seek_set = {s.strip().lower() for s in (args.get("seek_events") or self._DEFAULT_SEEK)}
        complete_set = {s.strip().lower() for s in (args.get("complete_events") or self._DEFAULT_COMPLETE)}
        exit_set = {s.strip().lower() for s in (args.get("exit_events") or self._DEFAULT_EXIT)}
        crash_set = {s.strip().lower() for s in (args.get("crash_events") or self._DEFAULT_CRASH)}

        def _classify_ev(raw_ev: Any) -> str:
            ev_s = str(raw_ev).strip().lower()
            if ev_s in complete_set:
                return "complete"
            if ev_s in crash_set:
                return "crash"
            if ev_s in exit_set:
                return "exit"
            if ev_s in seek_set:
                return "seek"
            if ev_s in pause_set:
                return "pause"
            if ev_s in start_set:
                return "start"
            if ev_s in active_set:
                return "active"
            return "active"

        work = df.copy()
        work["_orig_idx"] = np.arange(len(work))
        utc_ts, ts_warn = _to_utc_series(work[timestamp_col])
        work["_ts_utc"] = utc_ts

        warnings: List[str] = []
        if ts_warn:
            warnings.append(ts_warn)

        invalid_mask = work["_ts_utc"].isna() | work[entity_col].isna() | work[event_col].isna()
        if item_col:
            invalid_mask = invalid_mask | work[item_col].isna()

        orphan_invalid_rows = int(invalid_mask.sum())
        valid_df = work.loc[~invalid_mask].copy()
        if valid_df.empty:
            return _fail_output("sessionize_events", "NO_TEMPORAL_COLUMN", "No events have valid UTC timestamps, entities, and event labels.", df, columns=req_cols)

        sort_cols = [entity_col] + ([item_col] if item_col else []) + ["_ts_utc", "_orig_idx"]
        valid_df = valid_df.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)

        # Group events into raw session buckets
        session_buckets: List[List[Dict[str, Any]]] = []
        current_bucket: List[Dict[str, Any]] = []
        orphan_unstarted = 0
        invalid_transitions_total = 0

        for row in valid_df.to_dict(orient="records"):
            ev_kind = _classify_ev(row[event_col])
            row["_ev_kind"] = ev_kind

            if not current_bucket:
                if require_start_event and ev_kind != "start":
                    orphan_unstarted += 1
                    continue
                current_bucket.append(row)
                continue

            prev = current_bucket[-1]
            same_entity = str(row[entity_col]) == str(prev[entity_col])
            same_item = (str(row[item_col]) == str(prev[item_col])) if item_col else True
            gap_sec = (row["_ts_utc"] - prev["_ts_utc"]).total_seconds()
            prev_terminal = prev["_ev_kind"] in {"complete", "exit", "crash"}

            if (not same_entity) or (not same_item) or (gap_sec > session_timeout_sec) or (prev_terminal and ev_kind == "start"):
                session_buckets.append(current_bucket)
                if require_start_event and ev_kind != "start":
                    current_bucket = []
                    orphan_unstarted += 1
                else:
                    current_bucket = [row]
            else:
                if prev_terminal and ev_kind not in {"exit", "complete", "crash"}:
                    invalid_transitions_total += 1
                current_bucket.append(row)

        if current_bucket:
            session_buckets.append(current_bucket)

        session_records: List[Dict[str, Any]] = []
        accounted_events = 0

        for idx, bucket in enumerate(session_buckets, start=1):
            accounted_events += len(bucket)
            first_row = bucket[0]
            last_row = bucket[-1]
            t_start = first_row["_ts_utc"]
            t_end = last_row["_ts_utc"]
            wall_clock_sec = max(0.0, float((t_end - t_start).total_seconds()))

            raw_intervals: List[Tuple[float, float]] = []
            session_invalid_transitions = 0

            if position_col and interval_end_col:
                for ev in bucket:
                    p0, p1 = ev.get(position_col), ev.get(interval_end_col)
                    if pd.notna(p0) and pd.notna(p1) and float(p1) > float(p0):
                        raw_intervals.append((float(p0), float(p1)))
            elif position_col:
                for i in range(len(bucket) - 1):
                    cur_ev, nxt_ev = bucket[i], bucket[i + 1]
                    cur_kind, nxt_kind = cur_ev["_ev_kind"], nxt_ev["_ev_kind"]
                    if cur_kind in {"pause", "exit", "complete", "crash"}:
                        if nxt_kind == "active":
                            session_invalid_transitions += 1
                        continue
                    if nxt_kind == "seek":
                        continue
                    p0, p1 = cur_ev.get(position_col), nxt_ev.get(position_col)
                    if pd.notna(p0) and pd.notna(p1):
                        p0_f, p1_f = float(p0), float(p1)
                        if p1_f > p0_f:
                            raw_intervals.append((p0_f, p1_f))
            else:
                # Timestamp-based active coverage excluding paused/terminal gaps
                for i in range(len(bucket) - 1):
                    cur_ev, nxt_ev = bucket[i], bucket[i + 1]
                    if cur_ev["_ev_kind"] in {"pause", "exit", "complete", "crash"}:
                        continue
                    s_t = float(cur_ev["_ts_utc"].timestamp())
                    e_t = float(nxt_ev["_ts_utc"].timestamp())
                    if e_t > s_t:
                        raw_intervals.append((s_t, e_t))

            raw_sum_sec = float(sum(b - a for a, b in raw_intervals if b > a))
            merged = merge_intervals(raw_intervals)
            active_coverage_sec = float(sum(b - a for a, b in merged))

            total_item_duration: Optional[float] = None
            completion_ratio: Optional[float] = None
            if duration_col:
                d_vals = [float(ev[duration_col]) for ev in bucket if pd.notna(ev.get(duration_col)) and float(ev[duration_col]) > 0]
                if d_vals:
                    total_item_duration = float(max(d_vals))
                    completion_ratio = min(1.0, active_coverage_sec / total_item_duration)

            ev_kinds = [ev["_ev_kind"] for ev in bucket]
            has_complete = "complete" in ev_kinds
            has_crash = "crash" in ev_kinds
            has_exit = "exit" in ev_kinds

            if has_complete or (completion_ratio is not None and completion_ratio >= completion_threshold and not has_crash):
                outcome = "completed"
            elif has_crash or (not has_exit and not has_complete):
                outcome = "unknown_exit"
            else:
                outcome = "early_exit"

            rec: Dict[str, Any] = {
                "session_id": f"sess_{idx:05d}",
                entity_col: first_row[entity_col],
                **({item_col: first_row[item_col]} if item_col else {}),
                "start_time_utc": t_start.isoformat(),
                "end_time_utc": t_end.isoformat(),
                "event_count": len(bucket),
                "wall_clock_duration_sec": round(wall_clock_sec, 4),
                "raw_interval_sum_sec": round(raw_sum_sec, 4),
                "active_coverage_sec": round(active_coverage_sec, 4),
                "merged_interval_count": len(merged),
                **({"item_duration_sec": round(total_item_duration, 4), "completion_ratio": round(completion_ratio, 4)} if total_item_duration is not None and completion_ratio is not None else {}),
                "outcome": outcome,
                "invalid_transitions": session_invalid_transitions,
            }
            session_records.append(rec)

        res_df = pd.DataFrame(session_records)
        input_events = int(len(df))
        orphan_events = int(orphan_invalid_rows + orphan_unstarted)
        reconciled = (input_events == (accounted_events + orphan_events))

        if orphan_events > 0:
            warnings.append(f"Reconciled {orphan_events} orphan event(s) (invalid_rows={orphan_invalid_rows}, unstarted={orphan_unstarted}).")

        total_sessions = len(res_df)
        n_completed = int((res_df["outcome"] == "completed").sum()) if total_sessions else 0
        n_early = int((res_df["outcome"] == "early_exit").sum()) if total_sessions else 0
        n_unknown = int((res_df["outcome"] == "unknown_exit").sum()) if total_sessions else 0
        known_terminal = n_completed + n_early

        summary = {
            "total_sessions": total_sessions,
            "completed_count": n_completed,
            "early_exit_count": n_early,
            "unknown_exit_count": n_unknown,
            "early_exit_rate_known_exits": round(float(n_early / known_terminal), 6) if known_terminal > 0 else None,
            "completion_rate_known_exits": round(float(n_completed / known_terminal), 6) if known_terminal > 0 else None,
            "unknown_exit_rate": round(float(n_unknown / total_sessions), 6) if total_sessions > 0 else 0.0,
            "mean_wall_clock_duration_sec": round(float(res_df["wall_clock_duration_sec"].mean()), 4) if total_sessions else 0.0,
            "mean_active_coverage_sec": round(float(res_df["active_coverage_sec"].mean()), 4) if total_sessions else 0.0,
            "invalid_transitions_total": int(invalid_transitions_total + (res_df["invalid_transitions"].sum() if total_sessions else 0)),
        }
        reconciliation = {
            "input_events": input_events,
            "accounted_events": accounted_events,
            "orphan_events": orphan_events,
            "orphan_invalid_rows": orphan_invalid_rows,
            "orphan_unstarted": orphan_unstarted,
            "reconciled": reconciled,
        }

        chart_req = _requested_chart_type(intent, "bar")
        img_b64: Optional[str] = None
        plotly_spec: Optional[Dict[str, Any]] = None
        final_chart_type = "none"
        if chart_req != "none" and total_sessions > 0:
            final_chart_type = "bar"
            outcomes = ["completed", "early_exit", "unknown_exit"]
            counts = [n_completed, n_early, n_unknown]
            if _MATPLOTLIB_AVAILABLE and plt is not None:
                plt.figure(figsize=(7, 4))
                plt.bar(outcomes, counts, color=["#10b981", "#f59e0b", "#64748b"], edgecolor="#1e293b")
                plt.title(f"Session Outcomes ({entity_col}) — {total_sessions} Sessions")
                plt.ylabel("Session Count")
                plt.grid(True, axis="y", alpha=0.3)
                plt.tight_layout()
                img_b64 = _fig_to_base64()
            plotly_spec = {
                "data": [{"type": "bar", "x": outcomes, "y": counts, "name": "Session Outcomes"}],
                "layout": {"title": f"Session Outcomes ({entity_col})", "xaxis": {"title": "Outcome"}, "yaxis": {"title": "Sessions"}},
            }

        cols_used = list(dict.fromkeys(req_cols + [c for c in (intent.subjects or []) if c in df.columns]))
        finding = (
            f"Sessionized {input_events:,} UTC-normalized events across `{entity_col}` into **{total_sessions:,} session(s)** "
            f"(completed={n_completed}, early_exit={n_early}, unknown_exit={n_unknown}; "
            f"mean active coverage={summary['mean_active_coverage_sec']:.2f}s vs mean wall-clock={summary['mean_wall_clock_duration_sec']:.2f}s). "
            f"Reconciliation: {input_events} input == {accounted_events} accounted + {orphan_events} orphans."
        )
        repro_code = (
            "# DataPilot DS Engine: Generic UTC Event-Stream Sessionization & Interval Merging\n"
            "import pandas as pd\n\n"
            f"entity_col = {entity_col!r}\ntimestamp_col = {timestamp_col!r}\nevent_col = {event_col!r}\n"
            "work = df.copy()\n"
            "work['_ts_utc'] = pd.to_datetime(work[timestamp_col], utc=True, format='mixed', errors='coerce')\n"
            "work = work.dropna(subset=['_ts_utc', entity_col, event_col]).sort_values([entity_col, '_ts_utc'])\n"
            "print(f'Valid UTC events: {len(work)} / {len(df)}')\n"
        )

        manifest = ExecutionManifest(
            operator="sessionize_events",
            columns_used=cols_used,
            statistics_computed=["session_count", "active_coverage_sec", "wall_clock_duration_sec", "outcome_rates", "event_reconciliation"],
            chart_type=final_chart_type,
            row_count_in=len(df),
            row_count_out=len(res_df),
            sorted_by=timestamp_col,
            partitioned_by=entity_col,
            assumptions=[
                f"Inactivity timeout={session_timeout_sec:g}s",
                "Timestamps normalized to UTC; missing end/crash sessions classified as unknown_exit to prevent early-exit bias.",
            ],
            warnings=warnings,
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={
                "records": res_df.to_dict(orient="records"),
                "columns": list(res_df.columns),
                "row_count": len(res_df),
                "summary": summary,
                "reconciliation": reconciliation,
                "utc_normalized": True,
            },
            dataframe=res_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=finding,
            reproducible_code=repro_code,
        )


# ══════════════════════════════════════════════════════════════════════════════
# 5. MISSINGNESS MECHANISM DIAGNOSTIC & GROUP-STRATIFIED IMPUTATION OPERATOR
# ══════════════════════════════════════════════════════════════════════════════

class MissingnessDiagnosticOperator(BaseTypedOperator):
    """
    Diagnoses MCAR-consistent vs covariate-dependent MAR/informative missingness
    across numeric (Spearman) and categorical (Chi-square) covariates with BH-FDR
    correction, and optionally performs group-stratified imputation preserving
    binary '{col}_is_missing' indicators and row reconciliation.
    """

    tool_name = "diagnose_missingness"

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None,
    ) -> OperatorOutput:
        if df is None or df.empty:
            return _fail_output("diagnose_missingness", "EMPTY_DATASET", "Dataset is empty.", df if df is not None else pd.DataFrame())

        args = intent.arguments or {}
        raw_targets = args.get("columns") or args.get("target_cols") or args.get("column") or intent.subjects or []
        target_cols = [raw_targets] if isinstance(raw_targets, str) else list(raw_targets)
        target_cols = list(dict.fromkeys(target_cols))

        raw_covs = args.get("covariate_cols") or args.get("covariates")
        covariate_cols = ([raw_covs] if isinstance(raw_covs, str) else list(raw_covs)) if raw_covs is not None else None

        alpha = args.get("alpha", 0.05)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
            return _fail_output("diagnose_missingness", "INVALID_ALPHA", "alpha must be strictly between 0 and 1.", df)
        alpha = float(alpha)

        fdr_method = str(args.get("fdr_method", "fdr_bh")).strip().lower()
        if fdr_method not in {"fdr_bh", "bonferroni", "holm"}:
            return _fail_output("diagnose_missingness", "INVALID_ARGUMENTS", f"Unsupported fdr_method '{fdr_method}'.", df)

        action = str(args.get("action", "")).strip().lower()
        impute_method = args.get("impute_method")
        impute_flag = bool(args.get("impute", False)) or action in {"impute", "diagnose_and_impute"} or (impute_method is not None)
        group_by_col = args.get("group_by_col") or args.get("group_col") or args.get("stratify_by") or (intent.grouping[0] if intent.grouping else None)
        preserve_indicators = bool(args.get("preserve_indicators", args.get("add_indicators", True)))

        if impute_method is not None and str(impute_method).strip().lower() not in {"median", "mean", "mode"}:
            return _fail_output("diagnose_missingness", "INVALID_ARGUMENTS", f"Unsupported impute_method '{impute_method}'. Use median, mean, or mode.", df)

        check_cols = target_cols + (covariate_cols or []) + ([group_by_col] if group_by_col else [])
        missing_in_schema = [c for c in check_cols if c and c not in df.columns]
        if missing_in_schema:
            return _fail_output("diagnose_missingness", "COLUMN_NOT_FOUND", f"Column(s) {missing_in_schema} not found in dataset.", df, columns=check_cols)

        if impute_flag and not group_by_col:
            return _fail_output("diagnose_missingness", "GROUP_BY_REQUIRED", "Group-stratified imputation requires an explicit group_by_col.", df, columns=check_cols)

        if not target_cols:
            target_cols = [str(c) for c in df.columns if df[c].isna().any()]
            if not target_cols:
                target_cols = [str(c) for c in df.columns]

        cov_candidates = covariate_cols if covariate_cols is not None else [str(c) for c in df.columns]

        warnings: List[str] = []
        test_records: List[Dict[str, Any]] = []
        column_summaries: Dict[str, Dict[str, Any]] = {}
        n_rows = len(df)

        for tcol in target_cols:
            n_miss = int(df[tcol].isna().sum())
            miss_rate = round(float(n_miss / n_rows), 6) if n_rows > 0 else 0.0
            if n_miss == 0:
                column_summaries[tcol] = {"missing_count": 0, "missing_rate": 0.0, "mechanism": "NO_MISSINGNESS", "associated_covariates": []}
                continue
            if n_miss == n_rows:
                column_summaries[tcol] = {"missing_count": n_miss, "missing_rate": 1.0, "mechanism": "COMPLETELY_MISSING", "associated_covariates": []}
                continue

            miss_ind = df[tcol].isna().astype(int)
            column_summaries[tcol] = {"missing_count": n_miss, "missing_rate": miss_rate, "mechanism": "INDETERMINATE", "associated_covariates": []}

            for cov in cov_candidates:
                if cov == tcol:
                    continue
                valid = pd.DataFrame({"_m": miss_ind, "_cov": df[cov]}).dropna(subset=["_cov"])
                if len(valid) < 4 or valid["_m"].nunique() < 2 or valid["_cov"].nunique() < 2:
                    continue

                is_num = pd.api.types.is_numeric_dtype(df[cov]) and not pd.api.types.is_bool_dtype(df[cov])
                if is_num:
                    cov_arr = pd.to_numeric(valid["_cov"], errors="coerce")
                    valid_num = valid[cov_arr.notna()]
                    if len(valid_num) < 4 or valid_num["_m"].nunique() < 2 or cov_arr.loc[valid_num.index].nunique() < 2:
                        continue
                    res = stats.spearmanr(valid_num["_m"].to_numpy(dtype=float), cov_arr.loc[valid_num.index].to_numpy(dtype=float))
                    stat_val = float(res.statistic)
                    p_val = float(res.pvalue)
                    if not (math.isfinite(stat_val) and math.isfinite(p_val)):
                        continue
                    test_records.append({
                        "target_column": tcol,
                        "covariate": cov,
                        "test_type": "spearman",
                        "statistic": round(stat_val, 6),
                        "p_value": round(p_val, 8),
                        "p_adjusted": None,
                        "is_informative": False,
                        "missing_count": n_miss,
                        "missing_rate": miss_rate,
                    })
                else:
                    n_unique_cov = int(valid["_cov"].nunique())
                    if n_unique_cov > max(50, int(0.5 * len(valid))):
                        warnings.append(f"Skipped high-cardinality covariate '{cov}' ({n_unique_cov} levels) from chi-square missingness test.")
                        continue
                    ct = pd.crosstab(valid["_m"], valid["_cov"])
                    if ct.shape[0] < 2 or ct.shape[1] < 2:
                        continue
                    chi2_res = stats.chi2_contingency(ct)
                    p_val = float(chi2_res.pvalue)
                    denom = ct.to_numpy().sum() * min(ct.shape[0] - 1, ct.shape[1] - 1)
                    cramers_v = math.sqrt(float(chi2_res.statistic) / denom) if denom > 0 else 0.0
                    test_records.append({
                        "target_column": tcol,
                        "covariate": cov,
                        "test_type": "chi_square",
                        "statistic": round(cramers_v, 6),
                        "p_value": round(p_val, 8),
                        "p_adjusted": None,
                        "is_informative": False,
                        "missing_count": n_miss,
                        "missing_rate": miss_rate,
                    })

        fdr_summary: Optional[Dict[str, Any]] = None
        if test_records:
            fdr_summary = StatisticalTestOperator.adjust_multiple_comparisons(
                [float(r["p_value"]) for r in test_records],
                method=fdr_method,
                alpha=alpha,
            )
            for idx, rec in enumerate(test_records):
                rec["p_adjusted"] = fdr_summary["adjusted_p_values"][idx]
                rec["is_informative"] = bool(fdr_summary["reject_null"][idx])

            for tcol in target_cols:
                if column_summaries[tcol]["mechanism"] in {"NO_MISSINGNESS", "COMPLETELY_MISSING"}:
                    continue
                col_tests = [r for r in test_records if r["target_column"] == tcol]
                if not col_tests:
                    continue
                sig_covs = sorted(
                    [r for r in col_tests if r["is_informative"]],
                    key=lambda item: float(item["p_adjusted"]),
                )
                if sig_covs:
                    column_summaries[tcol]["mechanism"] = "MAR_INFORMATIVE"
                    column_summaries[tcol]["associated_covariates"] = [
                        {"covariate": r["covariate"], "test_type": r["test_type"], "p_adjusted": r["p_adjusted"]}
                        for r in sig_covs
                    ]
                else:
                    column_summaries[tcol]["mechanism"] = "MCAR_CONSISTENT"

        for rec in test_records:
            rec["diagnosed_mechanism"] = column_summaries[rec["target_column"]]["mechanism"]

        # Optional group-stratified imputation
        imputation_reconciliation: List[Dict[str, Any]] = []
        imputed_df: Optional[pd.DataFrame] = None
        indicator_columns: List[str] = []

        if impute_flag:
            imputed_df = df.copy(deep=True)
            for tcol in target_cols:
                init_missing = int(imputed_df[tcol].isna().sum())
                ind_col = f"{tcol}_is_missing"
                if preserve_indicators:
                    imputed_df[ind_col] = imputed_df[tcol].isna().astype(int)
                    indicator_columns.append(ind_col)

                if init_missing == 0:
                    imputation_reconciliation.append({
                        "column": tcol,
                        "group_by_col": group_by_col,
                        "method": "none_needed",
                        "initial_missing": 0,
                        "imputed_count": 0,
                        "remaining_missing": 0,
                        "indicator_column": ind_col if preserve_indicators else None,
                    })
                    continue

                is_num = pd.api.types.is_numeric_dtype(imputed_df[tcol]) and not pd.api.types.is_bool_dtype(imputed_df[tcol])
                col_method = str(impute_method).strip().lower() if impute_method else ("median" if is_num else "mode")

                if col_method in {"median", "mean"}:
                    if not is_num:
                        return _fail_output("diagnose_missingness", "NUMERIC_COLUMNS_REQUIRED", f"Imputation method '{col_method}' requires numeric column '{tcol}'.", df, columns=check_cols)
                    group_fill = imputed_df.groupby(group_by_col, dropna=False)[tcol].transform(col_method)
                    imputed_df[tcol] = imputed_df[tcol].fillna(group_fill)
                else:
                    def _group_mode(s: pd.Series) -> pd.Series:
                        modes = s.dropna().mode()
                        if modes.empty:
                            return s
                        return s.fillna(modes.iloc[0])
                    imputed_df[tcol] = imputed_df.groupby(group_by_col, dropna=False)[tcol].transform(_group_mode)

                rem_missing = int(imputed_df[tcol].isna().sum())
                if rem_missing > 0:
                    warnings.append(
                        f"Column '{tcol}' retains {rem_missing} null(s) in strata where '{group_by_col}' had zero observed values."
                    )

                imputation_reconciliation.append({
                    "column": tcol,
                    "group_by_col": group_by_col,
                    "method": f"group_stratified_{col_method}",
                    "initial_missing": init_missing,
                    "imputed_count": int(init_missing - rem_missing),
                    "remaining_missing": rem_missing,
                    "indicator_column": ind_col if preserve_indicators else None,
                    "indicator_ones_count": int(imputed_df[ind_col].sum()) if preserve_indicators else None,
                })

        summary_records = test_records if test_records else [
            {
                "target_column": col,
                "missing_count": info["missing_count"],
                "missing_rate": info["missing_rate"],
                "diagnosed_mechanism": info["mechanism"],
            }
            for col, info in column_summaries.items()
        ]
        summary_df = pd.DataFrame(summary_records)
        out_df = imputed_df if imputed_df is not None else summary_df

        mar_cols = [c for c, info in column_summaries.items() if info["mechanism"] == "MAR_INFORMATIVE"]
        mcar_cols = [c for c, info in column_summaries.items() if info["mechanism"] == "MCAR_CONSISTENT"]

        chart_req = _requested_chart_type(intent, "heatmap" if test_records else "none")
        img_b64: Optional[str] = None
        plotly_spec: Optional[Dict[str, Any]] = None
        final_chart_type = "none"
        if chart_req != "none" and test_records:
            final_chart_type = "heatmap"
            pivot = pd.DataFrame(test_records).pivot(index="target_column", columns="covariate", values="p_adjusted")
            z_vals = [[-math.log10(max(float(v), 1e-12)) if pd.notna(v) else 0.0 for v in row] for row in pivot.to_numpy()]
            if _MATPLOTLIB_AVAILABLE and plt is not None:
                plt.figure(figsize=(max(6.0, 0.9 * len(pivot.columns) + 2), max(3.5, 0.7 * len(pivot.index) + 1.5)))
                plt.imshow(z_vals, cmap="YlOrRd", aspect="auto")
                plt.colorbar(label="-log10(FDR-adjusted p-value)")
                plt.xticks(range(len(pivot.columns)), list(pivot.columns), rotation=35, ha="right")
                plt.yticks(range(len(pivot.index)), list(pivot.index))
                plt.title("Missingness Mechanism Diagnostics (-log10 FDR p-value)")
                plt.tight_layout()
                img_b64 = _fig_to_base64()
            plotly_spec = {
                "data": [{
                    "type": "heatmap",
                    "z": z_vals,
                    "x": list(pivot.columns),
                    "y": list(pivot.index),
                    "colorscale": "YlOrRd",
                }],
                "layout": {"title": "Missingness Covariate Dependence (-log10 FDR p-value)"},
            }

        cols_used = list(dict.fromkeys(
            target_cols
            + ([group_by_col] if group_by_col else [])
            + [c for c in (intent.subjects or []) if c in df.columns]
        ))
        finding_parts = [
            f"Missingness diagnostic across {len(target_cols)} column(s) ({len(test_records)} covariate tests with {fdr_method.upper()} FDR): "
            f"MAR/informative missingness flagged in {mar_cols or ['none']}; MCAR-consistent in {mcar_cols or ['none']}."
        ]
        if impute_flag:
            finding_parts.append(
                f"Applied group-stratified imputation grouped by `{group_by_col}` with indicator columns {indicator_columns}; "
                f"rows reconciled ({len(df)} in == {len(out_df)} out)."
            )

        repro_code = (
            "# DataPilot DS Engine: Missingness Mechanism Diagnosis & Group-Stratified Imputation\n"
            "import pandas as pd\nfrom scipy import stats\nfrom statsmodels.stats.multitest import multipletests\n\n"
            f"target_cols = {target_cols!r}\n"
            "for col in target_cols:\n"
            "    ind = df[col].isna().astype(int)\n"
            "    print(col, 'missing:', int(ind.sum()))\n"
        )

        manifest = ExecutionManifest(
            operator="diagnose_missingness",
            columns_used=cols_used,
            statistics_computed=["missingness_indicators", f"covariate_dependence_{fdr_method}"] + (["group_stratified_imputation", "row_reconciliation"] if impute_flag else []),
            chart_type=final_chart_type,
            row_count_in=len(df),
            row_count_out=len(out_df),
            partitioned_by=group_by_col,
            assumptions=[
                f"Covariate association tested against binary missingness indicators with {fdr_method} at alpha={alpha:g}.",
                "Absence of observed covariate dependence supports MCAR consistency, not proof against unobserved MNAR.",
            ],
            warnings=warnings,
        )

        return OperatorOutput(
            status="SUCCEEDED",
            data={
                "records": summary_records,
                "diagnostic_records": test_records,
                "columns": list(out_df.columns),
                "row_count": len(out_df),
                "column_summaries": column_summaries,
                "mar_columns": mar_cols,
                "mcar_columns": mcar_cols,
                "fdr_summary": fdr_summary,
                "imputed": impute_flag,
                "indicator_columns": indicator_columns,
                "reconciliation": {
                    "rows_in": len(df),
                    "rows_out": len(out_df),
                    "row_count_preserved": len(df) == len(out_df),
                    "columns": imputation_reconciliation,
                },
            },
            dataframe=out_df,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=" ".join(finding_parts),
            reproducible_code=repro_code,
        )


def _auto_register_with_registry() -> None:
    from backend.ds_engine.operators.registry import TypedOperatorRegistry
    TypedOperatorRegistry.register_tool_operators({
        SurvivalAnalysisOperator.tool_name: SurvivalAnalysisOperator(),
        ABExperimentOperator.tool_name: ABExperimentOperator(),
        SimpsonParadoxAndConfounderOperator.tool_name: SimpsonParadoxAndConfounderOperator(),
        SessionizationOperator.tool_name: SessionizationOperator(),
        MissingnessDiagnosticOperator.tool_name: MissingnessDiagnosticOperator(),
    })


_auto_register_with_registry()

