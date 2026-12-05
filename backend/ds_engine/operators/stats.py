"""
DataPilot OS — Deterministic Typed Operators: Statistical test and association operators.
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

class CategoricalOutcomeAssociationOperator(BaseTypedOperator):
    """Retrospective, descriptive numeric-versus-outcome association analysis.

    This deliberately does *not* train a classifier/regressor.  A numeric
    measurement such as spend, duration, pressure, score, or dosage can be
    compared across categorical outcome groups without falsely presenting the
    measurement as a prospective predictor.
    """

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None,
    ) -> OperatorOutput:
        args = intent.arguments or {}
        predictor = args.get("numeric_predictor")
        outcome = args.get("outcome_column")
        chart_type = args.get("chart_type")
        context = args.get("analysis_context")

        def fail(code: str, message: str, columns: Optional[List[str]] = None) -> OperatorOutput:
            return OperatorOutput(
                status="FAILED", error_code=code, error_message=message,
                manifest=ExecutionManifest(
                    operator="categorical_outcome_association", columns_used=columns or [],
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        if not isinstance(predictor, str) or not isinstance(outcome, str):
            return fail("ASSOCIATION_COLUMNS_REQUIRED", "Retrospective association requires explicit numeric_predictor and outcome_column.")
        if predictor == outcome:
            return fail("ASSOCIATION_COLUMNS_INVALID", "numeric_predictor and outcome_column must be different columns.", [predictor])
        missing = [column for column in (predictor, outcome) if column not in df.columns]
        if missing:
            return fail("COLUMN_NOT_FOUND", f"Association column(s) {missing} not found in dataset.", [predictor, outcome])
        if not pd.api.types.is_numeric_dtype(df[predictor]):
            return fail("NUMERIC_PREDICTOR_REQUIRED", f"Association predictor '{predictor}' must be numeric.", [predictor, outcome])
        if chart_type not in {"box", "none"}:
            return fail("INVALID_CHART_TYPE", "Association chart_type must be box or none.", [predictor, outcome])
        if context != "retrospective_association":
            return fail("INVALID_ANALYSIS_CONTEXT", "This operator supports retrospective_association only.", [predictor, outcome])

        working = df[[predictor, outcome]].copy()
        working[predictor] = pd.to_numeric(working[predictor], errors="coerce")
        working = working.dropna(subset=[predictor, outcome])
        groups = list(pd.unique(working[outcome]))
        if len(groups) < 2:
            return fail("INSUFFICIENT_OUTCOME_CLASSES", f"Outcome column '{outcome}' needs at least two non-null groups.", [predictor, outcome])
        if len(groups) > 20:
            return fail(
                "OUTCOME_CARDINALITY_UNSUITABLE",
                f"Outcome column '{outcome}' has {len(groups)} groups; choose a coarser categorical outcome before a box-plot association review.",
                [predictor, outcome],
            )

        summary = (
            working.groupby(outcome, dropna=False)[predictor]
            .agg(record_count="count", mean="mean", median="median", std="std", min="min", max="max")
            .reset_index()
        )
        for column in ("mean", "median", "std", "min", "max"):
            summary[column] = summary[column].round(6)

        grand_mean = float(working[predictor].mean())
        total_ss = float(((working[predictor] - grand_mean) ** 2).sum())
        between_ss = float(sum(
            int(row.record_count) * (float(row.mean) - grand_mean) ** 2
            for row in summary.itertuples(index=False)
        ))
        eta_squared = between_ss / total_ss if total_ss > 0 else float("nan")

        img_b64 = None
        plotly_spec = None
        if chart_type == "box":
            plt.figure(figsize=(max(7, min(14, len(groups) * 0.75)), 4.8))
            ordered_groups = summary[outcome].tolist()
            plot_data = [working.loc[working[outcome] == group, predictor].to_numpy() for group in ordered_groups]
            plt.boxplot(plot_data, tick_labels=[str(group) for group in ordered_groups], showmeans=True)
            plt.title(f"Retrospective distribution of {predictor} by {outcome}")
            plt.xlabel(outcome)
            plt.ylabel(predictor)
            plt.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100)
            plt.close()
            buf.seek(0)
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            plotly_spec = {
                "data": [{
                    "type": "box", "name": str(group),
                    "y": working.loc[working[outcome] == group, predictor].tolist(),
                } for group in ordered_groups],
                "layout": {"title": f"Retrospective distribution of {predictor} by {outcome}", "yaxis": {"title": predictor}},
            }

        eta_text = "undefined (the numeric measurement has no variation)" if not np.isfinite(eta_squared) else f"{eta_squared:.4f}"
        finding = (
            f"Retrospective association review of numeric `{predictor}` across `{outcome}` groups "
            f"({len(working):,} complete records; {len(summary)} groups). Descriptive between-group eta-squared: **{eta_text}**. "
            "This describes historical group separation only; it is not a causal conclusion or prospective targeting model."
        )
        manifest = ExecutionManifest(
            operator="categorical_outcome_association",
            columns_used=[predictor, outcome],
            statistics_computed=["record_count", "mean", "median", "std", "min", "max", "eta_squared"],
            chart_type=chart_type,
            row_count_in=len(df),
            row_count_out=len(summary),
            assumptions=[
                "Declared analysis_context=retrospective_association",
                "Descriptive group comparison only; no causal or prospective-prediction claim.",
            ],
        )
        code = (
            "# DataPilot DS Engine: retrospective numeric-versus-outcome association\n"
            "import pandas as pd\nimport matplotlib.pyplot as plt\n"
            f"numeric_predictor = {predictor!r}\noutcome_column = {outcome!r}\n"
            "work = df[[numeric_predictor, outcome_column]].copy()\n"
            "work[numeric_predictor] = pd.to_numeric(work[numeric_predictor], errors='coerce')\n"
            "work = work.dropna(subset=[numeric_predictor, outcome_column])\n"
            "result_df = work.groupby(outcome_column)[numeric_predictor].agg(record_count='count', mean='mean', median='median', std='std', min='min', max='max').reset_index()\n"
            f"if {chart_type!r} == 'box':\n"
            "    work.boxplot(column=numeric_predictor, by=outcome_column)\n"
            "    plt.suptitle(''); plt.title(f'Retrospective distribution of {numeric_predictor} by {outcome_column}'); plt.tight_layout(); plt.show()\n"
            "print(result_df)\n"
        )
        return OperatorOutput(
            status="SUCCEEDED",
            data={"records": summary.to_dict(orient="records"), "columns": list(summary.columns), "row_count": len(summary)},
            dataframe=summary,
            manifest=manifest,
            plot_image_base64=img_b64,
            plotly_spec=plotly_spec,
            written_finding=finding,
            reproducible_code=code,
        )


class StatisticalTestOperator(BaseTypedOperator):
    """Explicit, typed inferential tests with no dtype-based test selection."""

    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None,
    ) -> OperatorOutput:
        from scipy import stats

        def fail(code: str, message: str, columns: Optional[List[str]] = None) -> OperatorOutput:
            return OperatorOutput(
                status="FAILED",
                error_code=code,
                error_message=message,
                manifest=ExecutionManifest(
                    operator="statistical_test", columns_used=columns or [],
                    statistics_computed=[], chart_type="none", row_count_in=len(df), row_count_out=0,
                ),
            )

        args = intent.arguments or {}
        test_type = args.get("test_type")
        if test_type in {"stationarity", "stationarity_test", "adf", "kpss", "unit_root"}:
            time_col = args.get("time_column") or intent.time_column
            target_col = (
                args.get("target_column")
                or args.get("value_column")
                or intent.target_column
                or (intent.subjects[0] if intent.subjects else None)
            )
            raw_cols = args.get("columns")
            if (not time_col or not target_col) and isinstance(raw_cols, list) and len(raw_cols) == 2:
                col0, col1 = raw_cols
                if pd.api.types.is_datetime64_any_dtype(df[col0]) or "date" in str(col0).lower() or "time" in str(col0).lower():
                    time_col, target_col = col0, col1
                elif pd.api.types.is_datetime64_any_dtype(df[col1]) or "date" in str(col1).lower() or "time" in str(col1).lower():
                    time_col, target_col = col1, col0
                else:
                    time_col, target_col = col0, col1

            if not time_col or not target_col:
                return fail("STATIONARITY_COLUMNS_REQUIRED", "Stationarity testing requires both a temporal column (time_column) and a numeric target column (target_column).")
            if time_col not in df.columns:
                return fail("COLUMN_NOT_FOUND", f"Time column '{time_col}' not found in dataset.", [time_col])
            if target_col not in df.columns:
                return fail("COLUMN_NOT_FOUND", f"Target column '{target_col}' not found in dataset.", [target_col])

            from backend.ds_engine.timeseries_engine import timeseries_engine
            try:
                stat_res = timeseries_engine.run_stationarity_tests(df, time_column=time_col, target_column=target_col)
            except Exception as e:
                return fail("STATIONARITY_TEST_FAILED", str(e), [time_col, target_col])

            adf = stat_res["adf_test"]
            kpss_res = stat_res["kpss_test"]
            conclusion = stat_res["conclusion"]
            interpretation = stat_res["interpretation"]

            res_df = pd.DataFrame([
                {
                    "Test": "Augmented Dickey-Fuller (ADF)",
                    "Null Hypothesis": adf["null_hypothesis"],
                    "Test Statistic": round(adf["test_statistic"], 4),
                    "statistic": float(adf["test_statistic"]),
                    "p-value": round(adf["p_value"], 4),
                    "p_value": float(adf["p_value"]),
                    "Stationary (p < 0.05)": adf["is_stationary"],
                },
                {
                    "Test": "KPSS",
                    "Null Hypothesis": kpss_res["null_hypothesis"],
                    "Test Statistic": round(kpss_res["test_statistic"], 4),
                    "statistic": float(kpss_res["test_statistic"]),
                    "p-value": round(kpss_res["p_value"], 4),
                    "p_value": float(kpss_res["p_value"]),
                    "Stationary (p >= 0.05)": kpss_res["is_stationary"],
                }
            ])

            finding = (
                f"Stationarity analysis for `{target_col}` over `{time_col}`: **{conclusion}**. "
                f"{interpretation} ADF statistic={adf['test_statistic']:.4f} (p={adf['p_value']:.4f}), "
                f"KPSS statistic={kpss_res['test_statistic']:.4f} (p={kpss_res['p_value']:.4f})."
            )
            repro_code = (
                "# DataPilot DS Engine: Stationarity Unit-Root Testing (ADF & KPSS)\n"
                "from statsmodels.tsa.stattools import adfuller, kpss\n"
                "import pandas as pd\n\n"
                f"time_col = '{time_col}'\n"
                f"target_col = '{target_col}'\n"
                f"work_df = df[[time_col, target_col]].dropna().copy()\n"
                f"work_df[time_col] = pd.to_datetime(work_df[time_col], errors='coerce')\n"
                f"series = work_df.dropna().sort_values(by=time_col)[target_col].to_numpy(dtype=float)\n"
                "adf_stat, adf_p, _, _, adf_crit, _ = adfuller(series, autolag='AIC')\n"
                "kpss_stat, kpss_p, _, kpss_crit = kpss(series, regression='c', nlags='auto')\n"
                "print(f'ADF Test: statistic={adf_stat:.4f}, p_value={adf_p:.4f}')\n"
                "print(f'KPSS Test: statistic={kpss_stat:.4f}, p_value={kpss_p:.4f}')\n"
            )
            manifest = ExecutionManifest(
                operator="stationarity_test",
                columns_used=[time_col, target_col],
                statistics_computed=["adf_statistic", "adf_p_value", "kpss_statistic", "kpss_p_value"],
                chart_type="none",
                row_count_in=len(df),
                row_count_out=len(res_df),
                sorted_by=time_col,
                assumptions=[adf["null_hypothesis"], kpss_res["null_hypothesis"]],
            )
            return OperatorOutput(
                status="SUCCEEDED",
                data={
                    "records": res_df.to_dict(orient="records"),
                    "columns": list(res_df.columns),
                    "row_count": len(res_df),
                    "conclusion": conclusion,
                    "interpretation": interpretation,
                    "adf_test": adf,
                    "kpss_test": kpss_res,
                },
                dataframe=res_df,
                manifest=manifest,
                written_finding=finding,
                reproducible_code=repro_code,
            )

        import itertools

        columns = args.get("columns")
        raw_comparisons = args.get("comparisons")
        alpha = args.get("alpha")
        raw_correction = (
            args.get("correction_method")
            or args.get("multiple_comparison_method")
            or args.get("p_adjust")
        )
        correction_method = str(raw_correction).strip().lower() if raw_correction else "fdr_bh"
        supported_corrections = {"fdr_bh", "bonferroni", "holm", "fdr_by"}
        if correction_method not in supported_corrections:
            return fail(
                "INVALID_CORRECTION_METHOD",
                f"Multiple-comparison correction must be one of {sorted(supported_corrections)}; got '{correction_method}'.",
            )

        supported_tests = {
            "independent_ttest", "welch_ttest", "student_ttest",
            "paired_ttest", "mann_whitney_u", "wilcoxon_signed_rank",
            "one_way_anova", "kruskal_wallis",
            "chi_square_independence", "fisher_exact"
        }
        if test_type not in supported_tests:
            return fail(
                "TEST_TYPE_REQUIRED",
                f"Statistical testing requires an explicit test_type: {', '.join(sorted(supported_tests))}.",
            )

        comparison_pairs: List[List[str]] = []
        if isinstance(raw_comparisons, list) and len(raw_comparisons) > 0:
            all_cols_ordered: List[str] = []
            for pair in raw_comparisons:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(isinstance(c, str) and c for c in pair):
                    return fail("TEST_COLUMNS_REQUIRED", "Each comparison entry must be a 2-column pair.")
                if pair[0] == pair[1]:
                    return fail("TEST_COLUMNS_INVALID", "Statistical testing requires two distinct columns per comparison.", list(pair))
                comparison_pairs.append([pair[0], pair[1]])
                for c in pair:
                    if c not in all_cols_ordered:
                        all_cols_ordered.append(c)
            columns = all_cols_ordered
        else:
            if not isinstance(columns, list) or len(columns) < 2 or not all(isinstance(column, str) and column for column in columns):
                return fail("TEST_COLUMNS_REQUIRED", "Statistical testing requires at least two explicit column names.")
            if len(set(columns)) != len(columns):
                return fail("TEST_COLUMNS_INVALID", "Statistical testing requires distinct columns.", columns)

        missing = [column for column in columns if column not in df.columns]
        if missing:
            return fail("COLUMN_NOT_FOUND", f"Statistical-test column(s) {missing} not found in dataset.", columns)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < float(alpha) < 1:
            return fail("INVALID_ALPHA", "Statistical-test alpha must be a number strictly between 0 and 1.", columns)
        alpha = float(alpha)

        if not comparison_pairs:
            if len(columns) == 2:
                comparison_pairs = [list(columns)]
            elif test_type in {"one_way_anova", "kruskal_wallis"}:
                explicit_group = args.get("group_column")
                if explicit_group:
                    if explicit_group not in df.columns:
                        return fail("COLUMN_NOT_FOUND", f"Group column '{explicit_group}' not found in dataset.", columns)
                    comparison_pairs = [[c, explicit_group] for c in columns if c != explicit_group]
                else:
                    group_col_last = columns[-1]
                    comparison_pairs = [[c, group_col_last] for c in columns[:-1]]
            else:
                comparison_pairs = [[a, b] for a, b in itertools.combinations(columns, 2)]

        def _evaluate_pair(pair_cols: List[str]) -> Union[OperatorOutput, Dict[str, Any]]:
            p_warnings: List[str] = []
            p_assumptions: List[str] = [f"Test selected explicitly: {test_type}", f"Significance threshold alpha={alpha:g}"]
            effect_size = float("nan")
            effect_size_name = ""
            degrees_of_freedom: Optional[float] = None
            extra: Dict[str, Any] = {}
            left, right = pair_cols[0], pair_cols[1]

            if test_type in {"independent_ttest", "welch_ttest", "student_ttest"}:
                if not (pd.api.types.is_numeric_dtype(df[left]) and pd.api.types.is_numeric_dtype(df[right])):
                    return fail("INVALID_TEST_COLUMN_TYPES", f"{test_type} requires two numeric sample columns.", pair_cols)
                sample_left = pd.to_numeric(df[left], errors="coerce").dropna()
                sample_right = pd.to_numeric(df[right], errors="coerce").dropna()
                if len(sample_left) < 2 or len(sample_right) < 2:
                    return fail("INSUFFICIENT_DATA", f"{test_type} requires at least two valid values in each sample column.", pair_cols)

                cohort_design_provided = bool(args.get("cohort_column") or args.get("group_by") or args.get("group_column") or args.get("by"))
                paired_structure_detected = False
                paired_warning_msg = None
                if not cohort_design_provided and left in df.columns and right in df.columns:
                    paired_structure_detected = True
                    paired_warning_msg = (
                        f"UNVERIFIED_OBSERVATIONAL_INDEPENDENCE (PAIRED_STRUCTURE_DETECTED): Two value columns ('{left}', '{right}') "
                        f"share row alignment in the active DataFrame without an explicit cohort design. "
                        f"Physical row alignment does not prove statistical pairing, but independent t-tests assume observations are "
                        f"mutually independent across samples. If these measurements represent repeated measures or matched pairs on the "
                        f"same subjects, consider 'paired_ttest'. If they represent independent cohorts, specify an explicit cohort design."
                    )
                    p_warnings.append(paired_warning_msg)

                equal_var = (test_type == "student_ttest") or bool(args.get("equal_var", False))
                result = stats.ttest_ind(sample_left, sample_right, equal_var=equal_var, nan_policy="omit")
                statistic = float(result.statistic)
                p_value = float(result.pvalue)

                n1, n2 = len(sample_left), len(sample_right)
                m1, m2 = float(sample_left.mean()), float(sample_right.mean())
                v1, v2 = float(sample_left.var(ddof=1)), float(sample_right.var(ddof=1))

                mean_diff = m1 - m2
                pooled_sd = float(np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / max(n1 + n2 - 2, 1)))
                effect_size = float(mean_diff / pooled_sd) if pooled_sd > 0 else float("nan")
                effect_size_name = "cohens_d"
                degrees_of_freedom = float(getattr(result, "df", np.nan))

                se_diff = float(np.sqrt(v1 / n1 + v2 / n2)) if not equal_var else float(pooled_sd * np.sqrt(1 / n1 + 1 / n2))
                df_for_ci = degrees_of_freedom if np.isfinite(degrees_of_freedom) and degrees_of_freedom > 0 else (n1 + n2 - 2)
                t_crit = float(stats.t.ppf(1 - alpha / 2, df=df_for_ci))
                ci_lower = mean_diff - t_crit * se_diff
                ci_upper = mean_diff + t_crit * se_diff

                test_label = "Student" if equal_var else "Welch"
                test_name = f"{test_label} independent t-test ({left} vs {right})"
                extra = {
                    "sample_size_left": n1,
                    "sample_size_right": n2,
                    "mean_left": round(m1, 4),
                    "mean_right": round(m2, 4),
                    "mean_difference": round(mean_diff, 4),
                    "ci_lower": round(ci_lower, 4),
                    "ci_upper": round(ci_upper, 4),
                    "equal_variance_assumed": equal_var,
                    "paired_structure_detected": paired_structure_detected,
                }
                if paired_warning_msg:
                    extra["paired_structure_warning"] = paired_warning_msg

            elif test_type == "paired_ttest":
                if not (pd.api.types.is_numeric_dtype(df[left]) and pd.api.types.is_numeric_dtype(df[right])):
                    return fail("INVALID_TEST_COLUMN_TYPES", "paired_ttest requires two numeric sample columns.", pair_cols)
                paired = df[[left, right]].dropna()
                if len(paired) < 2:
                    return fail("INSUFFICIENT_DATA", "paired_ttest requires at least two paired observations.", pair_cols)
                s_left = pd.to_numeric(paired[left], errors="coerce")
                s_right = pd.to_numeric(paired[right], errors="coerce")
                diffs = s_left - s_right
                result = stats.ttest_rel(s_left, s_right, nan_policy="omit")
                statistic = float(result.statistic)
                p_value = float(result.pvalue)

                n_pairs = len(diffs)
                d_mean = float(diffs.mean())
                d_std = float(diffs.std(ddof=1))
                se_d = float(d_std / np.sqrt(n_pairs)) if n_pairs > 0 else 0.0
                effect_size = float(d_mean / d_std) if d_std > 0 else float("nan")
                effect_size_name = "cohens_dz"
                degrees_of_freedom = float(n_pairs - 1)

                t_crit = float(stats.t.ppf(1 - alpha / 2, df=degrees_of_freedom))
                ci_lower = d_mean - t_crit * se_d
                ci_upper = d_mean + t_crit * se_d

                test_name = f"Paired samples t-test ({left} vs {right})"
                extra = {
                    "pair_count": n_pairs,
                    "mean_difference": round(d_mean, 4),
                    "std_difference": round(d_std, 4),
                    "ci_lower": round(ci_lower, 4),
                    "ci_upper": round(ci_upper, 4)
                }

            elif test_type == "mann_whitney_u":
                if not (pd.api.types.is_numeric_dtype(df[left]) and pd.api.types.is_numeric_dtype(df[right])):
                    return fail("INVALID_TEST_COLUMN_TYPES", "mann_whitney_u requires two numeric sample columns.", pair_cols)
                sample_left = pd.to_numeric(df[left], errors="coerce").dropna()
                sample_right = pd.to_numeric(df[right], errors="coerce").dropna()
                if len(sample_left) < 2 or len(sample_right) < 2:
                    return fail("INSUFFICIENT_DATA", "mann_whitney_u requires at least two valid values in each sample column.", pair_cols)

                result = stats.mannwhitneyu(sample_left, sample_right, alternative=args.get("alternative", "two-sided"))
                statistic = float(result.statistic)
                p_value = float(result.pvalue)

                n1, n2 = len(sample_left), len(sample_right)
                effect_size = float(1.0 - (2.0 * statistic) / max(n1 * n2, 1))
                effect_size_name = "rank_biserial_r"
                test_name = f"Mann-Whitney U rank test ({left} vs {right})"
                extra = {
                    "sample_size_left": n1,
                    "sample_size_right": n2,
                    "median_left": round(float(sample_left.median()), 4),
                    "median_right": round(float(sample_right.median()), 4)
                }

            elif test_type == "wilcoxon_signed_rank":
                if not (pd.api.types.is_numeric_dtype(df[left]) and pd.api.types.is_numeric_dtype(df[right])):
                    return fail("INVALID_TEST_COLUMN_TYPES", "wilcoxon_signed_rank requires two numeric sample columns.", pair_cols)
                paired = df[[left, right]].dropna()
                diffs = pd.to_numeric(paired[left], errors="coerce") - pd.to_numeric(paired[right], errors="coerce")
                non_zero_diffs = diffs[diffs != 0]
                if len(non_zero_diffs) < 2:
                    return fail("INSUFFICIENT_DATA", "wilcoxon_signed_rank requires at least two non-zero differences.", pair_cols)

                result = stats.wilcoxon(paired[left], paired[right], alternative=args.get("alternative", "two-sided"))
                statistic = float(result.statistic)
                p_value = float(result.pvalue)

                n_pairs = len(non_zero_diffs)
                z_score = float(stats.norm.ppf(1 - max(min(p_value / 2, 0.4999), 1e-10)))
                effect_size = float(z_score / np.sqrt(n_pairs)) if n_pairs > 0 else float("nan")
                effect_size_name = "rank_correlation_r"
                test_name = f"Wilcoxon signed-rank test ({left} vs {right})"
                extra = {
                    "pair_count": len(paired),
                    "non_zero_diff_count": n_pairs,
                    "median_difference": round(float(diffs.median()), 4)
                }

            elif test_type == "one_way_anova":
                value_column, group_column = left, right
                if not pd.api.types.is_numeric_dtype(df[value_column]):
                    return fail("INVALID_TEST_COLUMN_TYPES", "one_way_anova requires its first column to be numeric.", pair_cols)
                grouped_items = [
                    (str(grp_name), pd.to_numeric(group[value_column], errors="coerce").dropna())
                    for grp_name, group in df[[value_column, group_column]].dropna(subset=[group_column]).groupby(group_column, dropna=False)
                ]
                grouped_items = [(g_name, g_vals) for g_name, g_vals in grouped_items if len(g_vals) > 0]
                grouped = [g_vals for _, g_vals in grouped_items]
                if len(grouped) < 2 or any(len(group) < 2 for group in grouped):
                    return fail("INSUFFICIENT_DATA", "one_way_anova requires at least two non-empty groups with at least two observations each.", pair_cols)
                result = stats.f_oneway(*grouped)
                statistic = float(result.statistic)
                p_value = float(result.pvalue)
                all_values = np.concatenate([group.to_numpy() for group in grouped])
                grand_mean = float(np.mean(all_values))
                between_ss = float(sum(len(group) * (float(group.mean()) - grand_mean) ** 2 for group in grouped))
                total_ss = float(np.sum((all_values - grand_mean) ** 2))
                effect_size = between_ss / total_ss if total_ss > 0 else float("nan")
                effect_size_name = "eta_squared"
                degrees_of_freedom = float(len(grouped) - 1)
                test_name = f"One-way ANOVA ({value_column} by {group_column})"
                extra = {"group_count": len(grouped), "observation_count": int(len(all_values))}

                if len(grouped_items) >= 3:
                    post_pairs = []
                    post_pvals = []
                    for (g1, s1), (g2, s2) in itertools.combinations(grouped_items, 2):
                        tt_res = stats.ttest_ind(s1, s2, equal_var=False, nan_policy="omit")
                        pv = float(tt_res.pvalue) if np.isfinite(tt_res.pvalue) else 1.0
                        post_pairs.append({
                            "group_a": g1,
                            "group_b": g2,
                            "mean_diff": round(float(s1.mean() - s2.mean()), 6),
                            "statistic": round(float(tt_res.statistic), 6) if np.isfinite(tt_res.statistic) else 0.0,
                            "p_value": round(pv, 8),
                        })
                        post_pvals.append(pv)
                    adj_post = self.adjust_multiple_comparisons(post_pvals, method=correction_method, alpha=alpha)
                    for idx_p, item_p in enumerate(post_pairs):
                        item_p["adjusted_p_value"] = adj_post["adjusted_p_values"][idx_p]
                        item_p["reject_null"] = adj_post["reject_null"][idx_p]
                        item_p["correction_method"] = correction_method
                    extra["post_hoc_comparisons"] = post_pairs
                    extra["post_hoc_correction_summary"] = adj_post

            elif test_type == "kruskal_wallis":
                value_column, group_column = left, right
                if not pd.api.types.is_numeric_dtype(df[value_column]):
                    return fail("INVALID_TEST_COLUMN_TYPES", "kruskal_wallis requires its first column to be numeric.", pair_cols)
                grouped_items = [
                    (str(grp_name), pd.to_numeric(group[value_column], errors="coerce").dropna())
                    for grp_name, group in df[[value_column, group_column]].dropna(subset=[group_column]).groupby(group_column, dropna=False)
                ]
                grouped_items = [(g_name, g_vals) for g_name, g_vals in grouped_items if len(g_vals) > 0]
                grouped = [g_vals for _, g_vals in grouped_items]
                if len(grouped) < 2 or any(len(group) < 2 for group in grouped):
                    return fail("INSUFFICIENT_DATA", "kruskal_wallis requires at least two non-empty groups with at least two observations each.", pair_cols)
                result = stats.kruskal(*grouped)
                statistic = float(result.statistic)
                p_value = float(result.pvalue)

                k = len(grouped)
                n_tot = sum(len(g) for g in grouped)
                epsilon_sq = float((statistic - k + 1) / max(n_tot - k, 1)) if n_tot > k else float("nan")
                effect_size = max(0.0, min(1.0, epsilon_sq)) if np.isfinite(epsilon_sq) else float("nan")
                effect_size_name = "epsilon_squared"
                degrees_of_freedom = float(k - 1)
                test_name = f"Kruskal-Wallis H-test ({value_column} by {group_column})"
                extra = {"group_count": k, "observation_count": n_tot}

                if len(grouped_items) >= 3:
                    post_pairs = []
                    post_pvals = []
                    for (g1, s1), (g2, s2) in itertools.combinations(grouped_items, 2):
                        mw_res = stats.mannwhitneyu(s1, s2, alternative="two-sided")
                        pv = float(mw_res.pvalue) if np.isfinite(mw_res.pvalue) else 1.0
                        post_pairs.append({
                            "group_a": g1,
                            "group_b": g2,
                            "median_diff": round(float(s1.median() - s2.median()), 6),
                            "statistic": round(float(mw_res.statistic), 6),
                            "p_value": round(pv, 8),
                        })
                        post_pvals.append(pv)
                    adj_post = self.adjust_multiple_comparisons(post_pvals, method=correction_method, alpha=alpha)
                    for idx_p, item_p in enumerate(post_pairs):
                        item_p["adjusted_p_value"] = adj_post["adjusted_p_values"][idx_p]
                        item_p["reject_null"] = adj_post["reject_null"][idx_p]
                        item_p["correction_method"] = correction_method
                    extra["post_hoc_comparisons"] = post_pairs
                    extra["post_hoc_correction_summary"] = adj_post

            elif test_type == "fisher_exact":
                contingency = pd.crosstab(df[left], df[right], dropna=False)
                if contingency.shape != (2, 2):
                    return fail(
                        "INVALID_TABLE_DIMENSION",
                        f"fisher_exact requires exactly a 2x2 contingency table; got shape {contingency.shape}.",
                        pair_cols
                    )
                result = stats.fisher_exact(contingency.values)
                statistic = float(result.statistic)
                p_value = float(result.pvalue)
                effect_size = statistic
                effect_size_name = "odds_ratio"
                test_name = f"Fisher's exact test ({left} vs {right})"
                extra = {
                    "contingency_table": contingency.to_dict(),
                    "observation_count": int(contingency.to_numpy().sum())
                }

            else:
                contingency = pd.crosstab(df[left], df[right], dropna=False)
                if contingency.shape[0] < 2 or contingency.shape[1] < 2 or contingency.to_numpy().sum() == 0:
                    return fail("INSUFFICIENT_DATA", "chi_square_independence requires a non-empty contingency table with at least two categories in each variable.", pair_cols)
                result = stats.chi2_contingency(contingency)
                statistic = float(result.statistic)
                p_value = float(result.pvalue)
                degrees_of_freedom = float(result.dof)
                expected = np.asarray(result.expected_freq)
                if (expected < 5).any():
                    p_warnings.append("Some chi-square expected cell frequencies are below 5; Fisher's exact test or Monte Carlo simulation may be more reliable.")
                denominator = contingency.to_numpy().sum() * min(contingency.shape[0] - 1, contingency.shape[1] - 1)
                effect_size = float(np.sqrt(statistic / denominator)) if denominator > 0 else float("nan")
                effect_size_name = "cramers_v"
                test_name = f"Chi-square independence test ({left} vs {right})"
                extra = {"contingency_rows": int(contingency.shape[0]), "contingency_columns": int(contingency.shape[1]), "observation_count": int(contingency.to_numpy().sum())}

            if test_type in {"independent_ttest", "welch_ttest", "student_ttest"}:
                null_hypothesis = f"Population means of '{left}' and '{right}' are equal (μ₁ = μ₂)"
                alt_hypothesis = f"Population means of '{left}' and '{right}' are unequal (μ₁ ≠ μ₂)"
            elif test_type == "paired_ttest":
                null_hypothesis = f"Mean difference between paired observations '{left}' and '{right}' is zero (μ_d = 0)"
                alt_hypothesis = f"Mean difference between paired observations '{left}' and '{right}' is non-zero (μ_d ≠ 0)"
            elif test_type == "mann_whitney_u":
                null_hypothesis = f"Distribution of '{left}' is identical to distribution of '{right}'"
                alt_hypothesis = f"Distribution of '{left}' is stochastically shifted relative to '{right}'"
                degrees_of_freedom = None
            elif test_type == "wilcoxon_signed_rank":
                null_hypothesis = f"Median difference between paired observations '{left}' and '{right}' is zero"
                alt_hypothesis = f"Median difference between paired observations '{left}' and '{right}' is non-zero"
                degrees_of_freedom = None
            elif test_type == "one_way_anova":
                null_hypothesis = f"Population means of '{left}' are equal across all '{right}' groups"
                alt_hypothesis = f"At least one '{right}' group population mean of '{left}' differs"
            elif test_type == "kruskal_wallis":
                null_hypothesis = f"Population medians of '{left}' are equal across all '{right}' groups"
                alt_hypothesis = f"At least one '{right}' group population median of '{left}' differs"
            elif test_type == "fisher_exact":
                null_hypothesis = f"True odds ratio between '{left}' and '{right}' equals 1 (no association)"
                alt_hypothesis = f"True odds ratio between '{left}' and '{right}' does not equal 1 (association present)"
                degrees_of_freedom = None
            else:
                null_hypothesis = f"'{left}' and '{right}' are independent categorical variables (no association)"
                alt_hypothesis = f"'{left}' and '{right}' are dependent (statistically significant association)"

            is_significant = bool(p_value < alpha)
            rec: Dict[str, Any] = {
                "test_name": test_name,
                "test_type": test_type,
                "column_left": left,
                "column_right": right,
                "statistic": round(statistic, 6),
                "degrees_of_freedom": round(degrees_of_freedom, 4) if degrees_of_freedom is not None and np.isfinite(degrees_of_freedom) else None,
                "p_value": round(p_value, 8),
                "alpha": alpha,
                "is_statistically_significant": is_significant,
                "effect_size_name": effect_size_name,
                "effect_size": round(effect_size, 6) if np.isfinite(effect_size) else None,
                "null_hypothesis": null_hypothesis,
                "alt_hypothesis": alt_hypothesis,
                "scientific_caution": "A statistically significant p-value rejects the null hypothesis under test assumptions but does not establish practical importance. Always evaluate the effect size and confidence intervals.",
                **extra,
            }
            return {
                "record": rec,
                "statistic": statistic,
                "p_value": p_value,
                "degrees_of_freedom": degrees_of_freedom,
                "effect_size": effect_size,
                "effect_size_name": effect_size_name,
                "test_name": test_name,
                "is_significant": is_significant,
                "extra": extra,
                "warnings": p_warnings,
                "assumptions": p_assumptions,
                "left": left,
                "right": right,
            }

        pair_outputs: List[Dict[str, Any]] = []
        warnings: List[str] = []
        assumptions: List[str] = []
        for pair in comparison_pairs:
            res_pair = _evaluate_pair(pair)
            if isinstance(res_pair, OperatorOutput):
                return res_pair
            pair_outputs.append(res_pair)
            for w in res_pair["warnings"]:
                if w not in warnings:
                    warnings.append(w)
            for a in res_pair["assumptions"]:
                if a not in assumptions:
                    assumptions.append(a)

        multi_comparison_summary: Optional[Dict[str, Any]] = None
        stats_computed = ["test_statistic", "degrees_of_freedom", "p_value", "effect_size", "significance"]
        if len(pair_outputs) > 1 or raw_correction is not None:
            multi_comparison_summary = self.adjust_multiple_comparisons(
                [item["p_value"] for item in pair_outputs],
                method=correction_method,
                alpha=alpha,
            )
            assumptions.append(f"Multiple-comparison p-values adjusted via {correction_method} (alpha={alpha:g})")
            stats_computed.append(f"p_value_adjusted_{correction_method}")
            for idx_m, item_m in enumerate(pair_outputs):
                item_m["record"]["adjusted_p_value"] = multi_comparison_summary["adjusted_p_values"][idx_m]
                item_m["record"]["correction_method"] = correction_method
                item_m["record"]["is_statistically_significant_adjusted"] = bool(multi_comparison_summary["reject_null"][idx_m])

        primary = pair_outputs[0]
        left, right = primary["left"], primary["right"]
        statistic = primary["statistic"]
        p_value = primary["p_value"]
        degrees_of_freedom = primary["degrees_of_freedom"]
        effect_size = primary["effect_size"]
        effect_size_name = primary["effect_size_name"]
        test_name = primary["test_name"]
        is_significant = primary["is_significant"]
        extra = primary["extra"]
        result_record = primary["record"]

        if "post_hoc_correction_summary" in extra:
            stats_computed.append(f"post_hoc_{correction_method}")
            assumptions.append(f"Multi-group pairwise post-hoc p-values adjusted via {correction_method} (alpha={alpha:g})")
            if multi_comparison_summary is None:
                multi_comparison_summary = extra["post_hoc_correction_summary"]

        records_all = [item["record"] for item in pair_outputs]
        res_df = pd.DataFrame(records_all)
        if len(pair_outputs) == 1:
            significance_text = "statistically significant" if is_significant else "not statistically significant"
            finding = (
                f"Performed **{test_name}** as explicitly requested. Statistic: `{statistic:.4f}`, "
                f"p-value: `{p_value:.6g}`, alpha: `{alpha:g}`; the result is **{significance_text}**. "
                f"Reported {effect_size_name}: `{effect_size:.4f}`." if np.isfinite(effect_size) else
                f"Performed **{test_name}** as explicitly requested. Statistic: `{statistic:.4f}`, "
                f"p-value: `{p_value:.6g}`, alpha: `{alpha:g}`; the result is **{significance_text}**."
            )
            if "post_hoc_comparisons" in extra:
                sig_post = [p for p in extra["post_hoc_comparisons"] if p["reject_null"]]
                finding += f" Post-hoc ({correction_method}): {len(sig_post)}/{len(extra['post_hoc_comparisons'])} pairwise group differences remained significant after adjustment."
        else:
            sig_adj = multi_comparison_summary["significant_count"] if multi_comparison_summary else 0
            finding = (
                f"Performed **{len(pair_outputs)} {test_type} comparisons** across {columns} with **{correction_method}** "
                f"multiple-comparison adjustment (alpha={alpha:g}): **{sig_adj}/{len(pair_outputs)}** tests remained significant after adjustment."
            )
        if warnings:
            finding += " Warning: " + " ".join(warnings)

        equal_var = bool(extra.get("equal_variance_assumed", False))
        value_column, group_column = left, right
        if test_type in {"independent_ttest", "welch_ttest", "student_ttest"}:
            code = (
                "# DataPilot DS Engine: Two-Sample t-test\n"
                "import pandas as pd\nfrom scipy import stats\n"
                f"s1 = df[{left!r}].dropna()\ns2 = df[{right!r}].dropna()\n"
                f"res = stats.ttest_ind(s1, s2, equal_var={equal_var})\n"
                "print(f'Statistic: {res.statistic:.4f}, p-value: {res.pvalue:.4e}')\n"
            )
        elif test_type == "paired_ttest":
            code = (
                "# DataPilot DS Engine: Paired Samples t-test\n"
                "import pandas as pd\nfrom scipy import stats\n"
                f"paired = df[[{left!r}, {right!r}]].dropna()\n"
                f"res = stats.ttest_rel(paired[{left!r}], paired[{right!r}])\n"
                "print(f'Statistic: {res.statistic:.4f}, p-value: {res.pvalue:.4e}')\n"
            )
        elif test_type == "mann_whitney_u":
            code = (
                "# DataPilot DS Engine: Mann-Whitney U Test (Non-parametric)\n"
                "import pandas as pd\nfrom scipy import stats\n"
                f"s1 = df[{left!r}].dropna()\ns2 = df[{right!r}].dropna()\n"
                "res = stats.mannwhitneyu(s1, s2)\n"
                "print(f'Statistic: {res.statistic:.4f}, p-value: {res.pvalue:.4e}')\n"
            )
        elif test_type == "wilcoxon_signed_rank":
            code = (
                "# DataPilot DS Engine: Wilcoxon Signed-Rank Test (Non-parametric Paired)\n"
                "import pandas as pd\nfrom scipy import stats\n"
                f"paired = df[[{left!r}, {right!r}]].dropna()\n"
                f"res = stats.wilcoxon(paired[{left!r}], paired[{right!r}])\n"
                "print(f'Statistic: {res.statistic:.4f}, p-value: {res.pvalue:.4e}')\n"
            )
        elif test_type == "one_way_anova":
            code = (
                "# DataPilot DS Engine: One-Way ANOVA\n"
                "import pandas as pd\nfrom scipy import stats\n"
                f"groups = [g[{value_column!r}].dropna() for _, g in df.groupby({group_column!r}, dropna=False)]\n"
                "res = stats.f_oneway(*groups)\n"
                "print(f'F-Statistic: {res.statistic:.4f}, p-value: {res.pvalue:.4e}')\n"
            )
        elif test_type == "kruskal_wallis":
            code = (
                "# DataPilot DS Engine: Kruskal-Wallis Test (Non-parametric ANOVA)\n"
                "import pandas as pd\nfrom scipy import stats\n"
                f"groups = [g[{value_column!r}].dropna() for _, g in df.groupby({group_column!r}, dropna=False)]\n"
                "res = stats.kruskal(*groups)\n"
                "print(f'H-Statistic: {res.statistic:.4f}, p-value: {res.pvalue:.4e}')\n"
            )
        elif test_type == "fisher_exact":
            code = (
                "# DataPilot DS Engine: Fisher's Exact Test (2x2 Contingency Table)\n"
                "import pandas as pd\nfrom scipy import stats\n"
                f"ct = pd.crosstab(df[{left!r}], df[{right!r}], dropna=False)\n"
                "res = stats.fisher_exact(ct.values)\n"
                "print(f'Odds Ratio: {res.statistic:.4f}, p-value: {res.pvalue:.4e}')\n"
            )
        else:
            code = (
                "# DataPilot DS Engine: Chi-Square Independence Test\n"
                "import pandas as pd\nfrom scipy import stats\n"
                f"ct = pd.crosstab(df[{left!r}], df[{right!r}], dropna=False)\n"
                "res = stats.chi2_contingency(ct)\n"
                "print(f'Chi2 Statistic: {res.statistic:.4f}, p-value: {res.pvalue:.4e}')\n"
            )

        if len(pair_outputs) > 1 or "post_hoc_comparisons" in extra or raw_correction is not None:
            code += (
                "from statsmodels.stats.multitest import multipletests\n"
                f"# Multiple-comparison adjustment ({correction_method}, alpha={alpha:g})\n"
            )

        extended_test_metrics: Dict[str, Any] = {
            "Test Statistic": round(statistic, 4),
            "p-value": round(p_value, 6),
            "alpha": alpha,
        }
        if degrees_of_freedom is not None and np.isfinite(degrees_of_freedom):
            extended_test_metrics["Degrees of Freedom"] = round(degrees_of_freedom, 4)
        if np.isfinite(effect_size):
            extended_test_metrics[f"Effect Size ({effect_size_name})"] = round(effect_size, 4)
        if "ci_lower" in extra and "ci_upper" in extra:
            extended_test_metrics["95% Confidence Interval"] = f"[{extra['ci_lower']:.4f}, {extra['ci_upper']:.4f}]"
        if multi_comparison_summary is not None:
            extended_test_metrics[f"Correction Method ({correction_method})"] = f"{multi_comparison_summary['significant_count']}/{multi_comparison_summary['total_tests']} significant"

        output_data: Dict[str, Any] = {
            "records": records_all,
            "columns": list(res_df.columns),
            "row_count": len(res_df),
            "statistical_test": result_record,
            "extended_metrics": extended_test_metrics,
        }
        if multi_comparison_summary is not None:
            output_data["multiple_comparisons"] = multi_comparison_summary
        if "post_hoc_comparisons" in extra:
            output_data["post_hoc_comparisons"] = extra["post_hoc_comparisons"]

        return OperatorOutput(
            status="SUCCEEDED",
            data=output_data,
            dataframe=res_df,
            manifest=ExecutionManifest(
                operator="statistical_test", columns_used=columns,
                statistics_computed=stats_computed,
                chart_type="none", row_count_in=len(df), row_count_out=len(res_df),
                assumptions=assumptions, warnings=warnings,
            ),
            written_finding=finding,
            reproducible_code=code,
        )

    @staticmethod
    def adjust_multiple_comparisons(
        p_values: List[float],
        method: str = "fdr_bh",
        alpha: float = 0.05
    ) -> Dict[str, Any]:
        """
        Adjust multiple simultaneous hypothesis test p-values using statsmodels.
        Supports: 'fdr_bh' (Benjamini-Hochberg FDR), 'bonferroni' (FWER), 'holm' (Holm-Bonferroni), 'fdr_by'.
        """
        from statsmodels.stats.multitest import multipletests
        if not p_values:
            raise ValueError("adjust_multiple_comparisons requires at least one p-value.")
        if method not in {"fdr_bh", "bonferroni", "holm", "fdr_by"}:
            raise ValueError(f"Unsupported multiple comparison correction method '{method}'.")
        p_arr = np.asarray(p_values, dtype=float)
        if not np.isfinite(p_arr).all() or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
            raise ValueError("All p-values must be finite and within [0.0, 1.0].")
        reject, pvals_corrected, alphacSidak, alphacBonf = multipletests(p_arr, alpha=alpha, method=method)
        return {
            "method": method,
            "alpha": alpha,
            "raw_p_values": [round(float(p), 6) for p in p_arr],
            "adjusted_p_values": [round(float(p), 6) for p in pvals_corrected],
            "reject_null": [bool(r) for r in reject],
            "significant_count": int(np.sum(reject)),
            "total_tests": len(p_values),
        }
