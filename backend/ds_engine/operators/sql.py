"""
DataPilot OS — Deterministic Typed Operators: Governed SQL operator.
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

class GovernedSQLOperator(BaseTypedOperator):
    """
    Governed DuckDB SQL Operator.
    Executes analytical queries directly against active dataset in-memory DataFrame via DuckDB.
    Enforces strict read-only safety, schema grounding, zero silent fallback, and zero mutation.
    """
    def execute(
        self,
        df: pd.DataFrame,
        intent: AnalysisIntentV2,
        profile: Optional[DatasetProfile] = None,
    ) -> OperatorOutput:
        from backend.sql_engine.duckdb_manager import GovernedDuckDBManager
        from backend.sql_engine.sql_validator import SQLValidator
        from backend.sql_engine.sql_builder import DeterministicSQLBuilder
        from backend.sql_engine.sql_models import SQLIntent

        tool_args = intent.arguments or {}
        sql = tool_args.get("query") or tool_args.get("sql")

        # If no raw SQL string is provided, but structured intent exists, compile it deterministically
        raw_intent = tool_args.get("sql_intent") or getattr(intent, "sql_intent", None)
        if not sql and raw_intent:
            try:
                if isinstance(raw_intent, dict):
                    parsed_intent = SQLIntent.model_validate(raw_intent)
                else:
                    parsed_intent = raw_intent
                sql = DeterministicSQLBuilder.build(parsed_intent, df)
            except Exception as e:
                return OperatorOutput(
                    status="FAILED",
                    error_code="SQL_BUILD_FAILED",
                    error_message=f"Failed to build SQL from intent: {str(e)}",
                    manifest=ExecutionManifest(
                        operator="sql_query",
                        columns_used=[],
                        statistics_computed=[],
                        chart_type="none",
                        row_count_in=len(df),
                        row_count_out=0,
                        warnings=[str(e)]
                    )
                )

        if not sql or not isinstance(sql, str) or not sql.strip():
            return OperatorOutput(
                status="FAILED",
                error_code="SQL_EMPTY",
                error_message="SQL query cannot be empty.",
                manifest=ExecutionManifest(
                    operator="sql_query",
                    columns_used=[],
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                )
            )

        sql_str = sql.strip()
        validation = SQLValidator.validate_query(sql_str, df)
        if not validation.is_valid:
            return OperatorOutput(
                status="FAILED",
                error_code=validation.error_code or "INVALID_SQL",
                error_message=validation.message or "Invalid SQL query.",
                manifest=ExecutionManifest(
                    operator="sql_query",
                    columns_used=validation.referenced_columns,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    warnings=[validation.message or "Invalid SQL query."]
                )
            )

        dataset_id = getattr(intent, "dataset_id", "active_dataset") or "active_dataset"
        dataset_fp = getattr(intent, "dataset_fingerprint", None)

        exec_res = GovernedDuckDBManager.execute_query(
            df=df,
            sql=sql_str,
            dataset_id=dataset_id,
            dataset_fingerprint=dataset_fp,
            page=1,
            page_size=1000
        )

        if exec_res.status != "SUCCEEDED":
            return OperatorOutput(
                status="FAILED",
                error_code=exec_res.error_code or "SQL_EXECUTION_ERROR",
                error_message=exec_res.error_message or "Query execution failed.",
                manifest=ExecutionManifest(
                    operator="sql_query",
                    columns_used=validation.referenced_columns,
                    statistics_computed=[],
                    chart_type="none",
                    row_count_in=len(df),
                    row_count_out=0,
                    warnings=[exec_res.error_message or "Query execution failed."]
                )
            )

        res_df = pd.DataFrame(exec_res.rows, columns=exec_res.columns) if exec_res.rows else pd.DataFrame(columns=exec_res.columns)

        return OperatorOutput(
            status="SUCCEEDED",
            data=exec_res.model_dump(),
            dataframe=res_df,
            manifest=ExecutionManifest(
                operator="sql_query",
                columns_used=exec_res.columns,
                statistics_computed=[str(validation.estimated_operation)],
                chart_type="none",
                row_count_in=len(df),
                row_count_out=exec_res.row_count,
            ),
            written_finding=f"Executed DuckDB SQL query in {exec_res.execution_time_ms:.2f}ms. Returned {exec_res.row_count} rows across {len(exec_res.columns)} columns.",
            reproducible_code=f"# DuckDB Governed SQL Execution\nimport duckdb\ncon = duckdb.connect(':memory:')\ncon.register('active_dataset', df)\nresult_df = con.execute('''{sql_str}''').df()\n"
        )
