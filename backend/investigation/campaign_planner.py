"""
Autonomous Multi-Stage Investigation Decomposer for DataPilot OS.

Decomposes broad, open-ended business and product analytics questions
(e.g., 'Investigate why users exit early', 'Find root cause of drop-offs')
into an end-to-end, multi-stage analytical Directed Acyclic Graph (DAG)
following the 15-day Senior Data Scientist investigation lifecycle.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from modules.capability_registry import capability_registry

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class InvestigationCampaignPlanner:
    """
    Autonomous multi-stage analytical DAG planner.

    Inspects dataframe schema dynamically to select target and predictor features,
    and constructs a compliant 6-to-8 step sequential analytical investigation plan
    using real capabilities registered in CapabilityRegistry.
    """

    INVESTIGATION_KEYWORDS = [
        "investigate",
        "investigation",
        "early exit",
        "early_exit",
        "early-exit",
        "drop off",
        "drop-off",
        "dropoff",
        "root cause",
        "root-cause",
        "churn",
        "why do users",
        "why do customers",
        "why are users",
        "why are customers",
        "why users leave",
        "why customers leave",
        "why do clients leave",
        "full analysis",
        "deep dive",
        "deep-dive",
        "full investigation",
        "data scientist investigation",
        "end to end analysis",
        "end-to-end analysis",
        "funnel drop",
        "user attrition",
        "customer attrition",
        "customer retention",
    ]

    INVESTIGATION_PATTERNS = [
        re.compile(r"\bwhy\s+(?:do|did|are)\s+\w+\s+(?:leave|exit|churn|drop)", re.IGNORECASE),
        re.compile(r"\broot\s*cause\b", re.IGNORECASE),
        re.compile(r"\b(investigat(?:e|ion|ing))\b", re.IGNORECASE),
        re.compile(r"\bdeep\s*dive\b", re.IGNORECASE),
        re.compile(r"\bfull\s*(?:data\s*scientist\s*)?(?:investigation|analysis)\b", re.IGNORECASE),
        re.compile(r"\b(?:early|funnel)\s*(?:exit|drop\s*off|dropoff)\b", re.IGNORECASE),
    ]

    @classmethod
    def is_investigation_query(cls, query_raw: str) -> bool:
        """
        Detects whether a natural language query represents a broad,
        multi-stage investigation rather than a simple single-turn lookup.
        """
        if not isinstance(query_raw, str) or not query_raw.strip():
            return False
        q = query_raw.strip().lower()
        for kw in cls.INVESTIGATION_KEYWORDS:
            if kw in q:
                return True
        for pat in cls.INVESTIGATION_PATTERNS:
            if pat.search(q):
                return True
        return False

    @classmethod
    def decompose_investigation(
        cls, query_raw: str, df: pd.DataFrame, context: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Decomposes an open-ended business investigation query into a 6-to-8 step
        analytical DAG tailored dynamically to the schema of the provided dataframe.

        Args:
            query_raw: The user query string.
            df: The target dataframe to inspect and analyze.
            context: Optional contextual parameters (e.g., explicit target or metric).

        Returns:
            List[Dict[str, Any]]: List of capability command objects with valid tool and arguments.
        """
        if df is None or df.empty:
            raise ValueError("Dataframe cannot be None or empty for investigation decomposition.")

        context = context or {}
        explicit_target = context.get("target_column") or context.get("target")

        if explicit_target and explicit_target in df.columns:
            target_col = explicit_target
        else:
            target_col = cls._select_target_column(df, query_raw)

        numeric_features, categorical_features = cls._select_features(df, target_col)

        return cls._assemble_dag(
            df=df,
            target_col=target_col,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            query_raw=query_raw,
        )

    @classmethod
    def _is_id_column(cls, col_name: str, series: pd.Series, df_len: int) -> bool:
        """Determines if a column is an identifier or key that should not be used as a feature."""
        name_lower = col_name.lower().strip()
        if name_lower in ("id", "index", "key", "uuid", "guid", "row_id", "pk"):
            return True
        if name_lower.endswith(("_id", "_uuid", "_key", "_pk")) or name_lower.startswith(("id_", "uuid_")):
            return True
        if df_len > 5 and series.nunique() == df_len and not pd.api.types.is_float_dtype(series):
            return True
        return False

    @classmethod
    def _select_target_column(cls, df: pd.DataFrame, query_raw: str) -> str:
        """
        Dynamically analyzes columns in df to determine the primary target column.
        Considers name matches with query, outcome/event semantics, binary indicators,
        and continuous numeric variance without hardcoded domain columns.
        """
        q_lower = query_raw.lower() if query_raw else ""
        cols = list(df.columns)
        if len(cols) == 1:
            return cols[0]

        df_len = len(df)
        scores: Dict[str, float] = {}

        target_semantic_tokens = [
            "churn", "exit", "drop", "leave", "cancel", "status", "target", "label",
            "outcome", "y", "converted", "conversion", "attrition", "loss", "default",
            "retained", "retention", "churned", "delay", "duration", "time", "score",
            "amount", "metric", "failure", "success", "completed", "error",
            "adverse", "event", "flag", "incident", "disease", "complication", "readmission",
            "diagnosis", "response", "mortality"
        ]

        for col in cols:
            series = df[col]
            score = 0.0
            name_lower = col.lower().strip()

            if cls._is_id_column(col, series, df_len):
                score -= 100.0

            # Match in query text
            if name_lower in q_lower:
                score += 40.0
            for token in re.split(r"[_\s\-]+", name_lower):
                if len(token) >= 3 and token in q_lower:
                    score += 15.0

            # Semantic match
            for token in target_semantic_tokens:
                if token in name_lower:
                    score += 25.0
                    break

            nunique = series.nunique()
            is_bool = pd.api.types.is_bool_dtype(series)
            is_num = (
                pd.api.types.is_numeric_dtype(series)
                and not is_bool
                and not pd.api.types.is_datetime64_any_dtype(series)
            )

            # Binary targets (ideal for classification / root cause)
            if nunique == 2 or is_bool:
                score += 25.0
            elif 2 <= nunique <= 5 and pd.api.types.is_integer_dtype(series):
                score += 12.0
            elif is_num and nunique > 2:
                # Continuous numeric target candidate
                score += 5.0
                try:
                    std_val = float(series.std()) if not series.isna().all() else 0.0
                    mean_val = abs(float(series.mean())) if not series.isna().all() else 0.0
                    if std_val > 0:
                        score += min(std_val / (mean_val + 1.0), 5.0)
                except Exception:
                    pass

            scores[col] = score

        best_col = max(cols, key=lambda c: scores[c])
        logger.info(f"Dynamically selected target column '{best_col}' with score {scores[best_col]:.2f}")
        return best_col

    @classmethod
    def _select_features(cls, df: pd.DataFrame, target_col: str) -> Tuple[List[str], List[str]]:
        """
        Dynamically divides non-target, non-identifier columns into numeric and categorical features.
        """
        df_len = len(df)
        valid_cols = [
            c for c in df.columns
            if c != target_col and not cls._is_id_column(c, df[c], df_len) and df[c].nunique() > 1
        ]

        if not valid_cols:
            valid_cols = [c for c in df.columns if c != target_col]
        if not valid_cols:
            valid_cols = [target_col]

        numeric_features: List[str] = []
        categorical_features: List[str] = []

        for c in valid_cols:
            series = df[c]
            is_bool = pd.api.types.is_bool_dtype(series)
            is_num = (
                pd.api.types.is_numeric_dtype(series)
                and not is_bool
                and not pd.api.types.is_datetime64_any_dtype(series)
            )
            if is_num:
                numeric_features.append(c)
            else:
                categorical_features.append(c)

        return numeric_features, categorical_features

    @classmethod
    def _assemble_dag(
        cls,
        df: pd.DataFrame,
        target_col: str,
        numeric_features: List[str],
        categorical_features: List[str],
        query_raw: str,
    ) -> List[Dict[str, Any]]:
        """
        Assembles the sequential 6-to-8 step analytical DAG matching the 15-day Senior Data Scientist
        investigation workflow:
          Step 1: eda_data (Profiling & distributions)
          Step 2: clean_data (Missing value audit & outlier handling)
          Step 3: group_data (Funnel/journey breakdown across key categories)
          Step 4: correlate_data (Correlation matrix of features vs target)
          Step 5: statistical_test (Hypothesis testing: two-sample t-test or ANOVA on target segments)
          Step 6: train_model (Baseline classifier / regressor to evaluate predictability without leakage)
          Step 7: explain_features (Feature importance & driver extraction)
        """
        target_series = df[target_col]
        is_target_bool = pd.api.types.is_bool_dtype(target_series)
        is_target_num = (
            pd.api.types.is_numeric_dtype(target_series)
            and not is_target_bool
            and not pd.api.types.is_datetime64_any_dtype(target_series)
        )
        target_nunique = target_series.nunique()
        is_target_binary = target_nunique == 2 or is_target_bool
        is_target_categorical = (
            is_target_binary
            or not is_target_num
            or (target_nunique <= 10 and pd.api.types.is_integer_dtype(target_series))
        )

        features_all = (numeric_features + categorical_features)[:10]
        if not features_all:
            features_all = [target_col]

        commands: List[Dict[str, Any]] = []

        # Step 1: eda_data (Profiling & distributions)
        eda_cols = [target_col] + [c for c in features_all if c != target_col][:7]
        commands.append({
            "tool": "eda_data",
            "arguments": {
                "is_dataset_wide": True,
                "target_column": target_col,
                "columns": eda_cols,
            },
        })

        # Step 2: clean_data (Missing value audit & outlier handling)
        commands.append({
            "tool": "clean_data",
            "arguments": {
                "method": "drop_missing",
                "is_dataset_wide": True,
            },
        })

        # Step 3: group_data (Funnel/journey breakdown across key categories)
        group_candidates = [
            c for c in categorical_features
            if 2 <= df[c].nunique() <= 30
        ]
        if not group_candidates:
            group_candidates = categorical_features or numeric_features or [target_col]
        group_col = group_candidates[0]

        if is_target_num:
            group_args: Dict[str, Any] = {
                "group_by": [group_col],
                "metric": target_col,
                "metrics": [target_col],
                "aggregation": "mean",
                "chart_type": "bar",
            }
        else:
            metric_col = numeric_features[0] if numeric_features else (categorical_features[0] if categorical_features else df.columns[0])
            group_args = {
                "group_by": [group_col],
                "metric": metric_col,
                "metrics": [metric_col],
                "aggregation": "mean" if (numeric_features and metric_col in numeric_features) else "count",
                "chart_type": "bar",
            }
        commands.append({"tool": "group_data", "arguments": group_args})

        # Step 4: correlate_data (Correlation matrix of features vs target)
        corr_num_cols = [c for c in ([target_col] if is_target_num else []) + numeric_features]
        if len(corr_num_cols) >= 2:
            commands.append({
                "tool": "correlate_data",
                "arguments": {
                    "analysis_mode": "matrix",
                    "relationship_form": "linear",
                    "correlation_methods": ["pearson"],
                    "chart_type": "heatmap",
                    "smoother": "none",
                    "expected_direction": "unspecified",
                    "columns": corr_num_cols[:8],
                },
            })

        # Step 5: statistical_test (Hypothesis testing: two-sample t-test or ANOVA on target segments)
        if is_target_categorical and numeric_features:
            stat_args = {
                "columns": [numeric_features[0], target_col],
                "test_type": "one_way_anova",
                "alpha": 0.05,
            }
        elif not is_target_categorical and categorical_features:
            stat_args = {
                "columns": [target_col, categorical_features[0]],
                "test_type": "one_way_anova",
                "alpha": 0.05,
            }
        elif len(numeric_features) >= 2:
            stat_args = {
                "columns": [numeric_features[0], numeric_features[1]],
                "test_type": "independent_ttest",
                "alpha": 0.05,
            }
        elif len(categorical_features) >= 2:
            stat_args = {
                "columns": [categorical_features[0], categorical_features[1]],
                "test_type": "chi_square_independence",
                "alpha": 0.05,
            }
        elif numeric_features and is_target_num:
            stat_args = {
                "columns": [numeric_features[0], target_col],
                "test_type": "independent_ttest",
                "alpha": 0.05,
            }
        elif len(df.columns) >= 2:
            stat_args = {
                "columns": list(df.columns[:2]),
                "test_type": "one_way_anova",
                "alpha": 0.05,
            }
        else:
            stat_args = None

        if stat_args is not None:
            commands.append({"tool": "statistical_test", "arguments": stat_args})

        # Step 6: train_model (Baseline classifier / regressor to evaluate predictability without leakage)
        task_type = "classification" if is_target_categorical else "regression"
        eval_artifact = "confusion_matrix" if task_type == "classification" else "feature_importance"
        commands.append({
            "tool": "train_model",
            "arguments": {
                "target_column": target_col,
                "feature_columns": features_all,
                "task_type": task_type,
                "evaluation_artifact": eval_artifact,
                "prediction_context": "prospective_prediction",
            },
        })

        # Step 7: explain_features (Feature importance & driver extraction)
        commands.append({
            "tool": "explain_features",
            "arguments": {
                "target_column": target_col,
                "feature_columns": features_all,
                "task_type": task_type,
                "method": "permutation_importance",
                "prediction_context": "prospective_prediction",
            },
        })

        # Validate each tool command against the capability registry
        validated_commands: List[Dict[str, Any]] = []
        for cmd in commands:
            tool_name = cmd["tool"]
            arguments = cmd["arguments"]
            try:
                capability_registry.validate_tool_call(tool_name, arguments)
                validated_commands.append(cmd)
            except Exception as e:
                logger.warning(f"Omitting tool '{tool_name}' due to argument validation failure: {e}")

        if not (1 <= len(validated_commands) <= 8):
            raise ValueError(f"Investigation DAG produced invalid step count: {len(validated_commands)}")

        return validated_commands
