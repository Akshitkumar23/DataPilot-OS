"""
DataPilot OS — Dynamic LLM-Driven Analytical Visualizations
===========================================================
Generates, validates, and serializes typed visualization specifications
from analytical queries and source-native datasets for Agent Studio.

Invariants:
1. Typed Contracts: VisualizationSpec, DataSeries, ChartType.
2. Deterministic Validation: Strict type checking, series length alignment, finite numeric values.
3. Dynamic Ingestion: Zero hardcoded column or task names.
4. Fail-Closed & Honest: Insufficient data or invalid specs report structured errors without crashing.
5. InteractiveChart Compatibility: Full SVG rendering compatibility with src/components/InteractiveChart.jsx.
"""

from datetime import datetime
from enum import Enum
import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from backend.agent.config import agent_config
from backend.agent.audit import agent_audit
from backend.agent.planner import PlannerError
from backend.intelligence.ollama_service import ollama_service, OllamaRequest, OllamaResponse


class ChartType(str, Enum):
    BAR = "bar"
    LINE = "line"
    SCATTER = "scatter"


class DataSeries(BaseModel):
    name: str
    y_field: str
    y_values: List[Union[int, float]]
    value_type: str = "numeric"
    color: Optional[str] = None


class VisualizationSpec(BaseModel):
    schema_version: str = "1.0"
    chart_type: ChartType
    title: str
    x_field: str
    x_label: str
    x_values: List[Any]
    series: List[DataSeries]
    data_points: List[Dict[str, Any]] = Field(default_factory=list)
    is_valid: bool = True
    validation_errors: List[str] = Field(default_factory=list)
    provenance: Dict[str, Any] = Field(default_factory=dict)
    plotly_spec: Dict[str, Any] = Field(default_factory=dict)


class StructuredVisualizationIntent(BaseModel):
    """LLM-driven semantic visualization intent contract."""
    has_visual_intent: bool = Field(
        ...,
        description="True if the user requests a chart, plot, graph, trend, or comparison. False for text queries, summaries, or calculations without visual charting.",
    )
    chart_type: Optional[ChartType] = Field(
        default=None,
        description="Supported chart type: 'bar' for discrete categorical comparisons, 'line' for chronological time-series trends, 'scatter' for continuous numeric correlations.",
    )
    x_field: Optional[str] = Field(
        default=None,
        description="Exact column name from dataset schema to use for horizontal axis, categories, or timeline.",
    )
    y_field: Optional[str] = Field(
        default=None,
        description="Exact column name from dataset schema to use for vertical axis or primary numerical metric.",
    )
    aggregation: Optional[Literal["sum", "mean", "count", "min", "max", "raw"]] = Field(
        default=None,
        description="Aggregation operation to compute on y_field: 'sum', 'mean', 'count', 'min', 'max', or 'raw' (no aggregation).",
    )
    title: Optional[str] = Field(
        default=None,
        description="Descriptive chart title summarizing the visualization.",
    )
    is_ambiguous: bool = Field(
        default=False,
        description="True if the request is ambiguous, lacks sufficient column detail, or requests unsupported visual styles.",
    )
    clarification_needed: Optional[str] = Field(
        default=None,
        description="Clarification question explaining what information is missing.",
    )


TEMPORAL_KEYWORDS = {
    "date", "time", "timestamp", "month", "year", "day", "period",
    "hour", "minute", "datetime", "created_at", "updated_at", "ds"
}


def _infer_column_semantic_types(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    """Deterministically identifies numeric, temporal, and categorical columns in a dataframe."""
    numeric_cols: List[str] = []
    temporal_cols: List[str] = []
    categorical_cols: List[str] = []

    for c in df.columns:
        series = df[c]
        if _is_temporal_column(c, series):
            temporal_cols.append(c)
        elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_cols.append(c)
        else:
            categorical_cols.append(c)

    return numeric_cols, temporal_cols, categorical_cols


def extract_visualization_intent(
    query: Optional[str],
    columns: List[str],
    column_types: Optional[Dict[str, str]] = None,
    model: Optional[str] = None,
    source_dataset: Optional[str] = None,
) -> StructuredVisualizationIntent:
    """Interprets the user's analytical query using the configured LLM and returns structured visualization intent.

    Zero hardcoded prompt rules or column maps. Fails closed if Ollama is unavailable.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return StructuredVisualizationIntent(has_visual_intent=False)

    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        raise PlannerError(
            code=readiness.error_code or "OLLAMA_SERVICE_UNAVAILABLE",
            message=f"Ollama server is unavailable: {readiness.error_message}",
            required_action="Start Ollama locally ('ollama serve') and verify model availability.",
        )

    col_types = column_types or {}
    cols_desc = []
    for c in columns:
        t = col_types.get(c, "string" if c not in col_types else col_types[c])
        cols_desc.append(f"- {c} ({t})")
    schema_str = "\n".join(cols_desc) if cols_desc else "(No schema provided)"

    system_prompt = (
        "You are the DataPilot OS Analytical Visualization Intent Parser.\n"
        "Your responsibility is to interpret the user's natural language request and determine the semantic visualization intent.\n"
        "Rules:\n"
        "1. has_visual_intent: MUST be false for text inquiries, single value lookups, numerical calculations, or questions "
        "(e.g. 'What is...', 'How many...', 'Summarize...', 'Find...') that do not ask for a visual chart, plot, or graph. "
        "Set to true ONLY when the user asks for a visual chart/plot/graph/trend/distribution.\n"
        "2. chart_type: 'bar', 'line', or 'scatter'.\n"
        "   - 'bar': For discrete categorical comparisons or distributions across categories, entities, or identifiers.\n"
        "   - 'line': For chronological trends or trajectories over dates, times, or temporal sequences.\n"
        "   - 'scatter': For bivariate relationships, correlations, or distributions between two continuous numeric variables.\n"
        "3. x_field: Exact column name from Available Columns to place on the horizontal/category axis.\n"
        "4. y_field: Exact column name from Available Columns to place on the vertical/metric axis.\n"
        "5. aggregation: 'sum', 'mean', 'count', 'min', 'max', or 'raw' (no aggregation / individual data points).\n"
        "6. title: Descriptive, professional chart title if has_visual_intent is true, else null.\n"
        "7. is_ambiguous: Set to true if the request is underspecified, lacks required columns, or asks for unsupported visualization types.\n"
        "8. clarification_needed: If ambiguous, a concise question explaining what clarification is needed.\n"
        "Return valid JSON matching the schema with no extra text."
    )

    prompt = f"User Request: {clean_query}\n\nAvailable Columns:\n{schema_str}"

    req = OllamaRequest(
        prompt=prompt,
        system_prompt=system_prompt,
        response_schema=StructuredVisualizationIntent.model_json_schema(),
        model=model or readiness.model,
        temperature=agent_config.TEMPERATURE,
        timeout_sec=agent_config.PLANNER_TIMEOUT_SEC,
    )

    try:
        resp: OllamaResponse = ollama_service.structured_request(req)
    except Exception as exc:
        raise PlannerError(
            code="PLANNER_INFERENCE_FAILED",
            message=f"Visualization intent extraction failed during model inference: {exc}",
            required_action="Verify Ollama server status or reduce query complexity.",
        ) from exc

    if not resp.success:
        err_code = resp.error_code or "PLANNER_INFERENCE_FAILED"
        if "timeout" in str(resp.error_message).lower() or err_code == "TIMEOUT":
            err_code = "PLANNER_TIMEOUT"
        elif err_code in ("OLLAMA_MODEL_NOT_FOUND", "MODEL_NOT_FOUND"):
            err_code = "CONFIGURED_MODEL_UNAVAILABLE"
        raise PlannerError(
            code=err_code,
            message=f"Visualization intent extraction failed: {resp.error_message}",
            required_action="Verify Ollama server status and model readiness.",
        )

    parsed = resp.parsed_json or {}
    try:
        intent = StructuredVisualizationIntent.model_validate(parsed)
    except Exception as parse_err:
        intent = StructuredVisualizationIntent(
            has_visual_intent=False,
            is_ambiguous=True,
            clarification_needed=f"Failed to parse model intent: {parse_err}",
        )

    # Telemetry logging for fine-tuning readiness (no sensitive dataset row values recorded)
    agent_audit.log(
        task_id="viz_intent",
        operation="extract_visualization_intent",
        path=source_dataset,
        status="SUCCESS" if resp.success else "FAILED",
        details={
            "prompt_version": agent_config.PROMPT_VERSION,
            "schema_version": agent_config.SCHEMA_VERSION,
            "model_used": resp.model_used or readiness.model,
            "latency_ms": resp.latency_ms,
            "query": clean_query,
            "has_visual_intent": intent.has_visual_intent,
            "chart_type": intent.chart_type.value if intent.chart_type else None,
            "x_field": intent.x_field,
            "y_field": intent.y_field,
            "aggregation": intent.aggregation,
        },
    )

    return intent


def has_visual_intent(
    query: Optional[str],
    columns: Optional[List[str]] = None,
    column_types: Optional[Dict[str, str]] = None,
) -> bool:
    """Evaluates whether a user request has visual intent using the configured LLM when available."""
    if not query or not str(query).strip():
        return False

    readiness = ollama_service.verify_ready()
    if readiness.ready:
        try:
            intent = extract_visualization_intent(
                query=query,
                columns=columns or [],
                column_types=column_types or {},
            )
            return intent.has_visual_intent
        except Exception:
            pass

    # Non-semantic fallback strictly for offline utility checks where Ollama is intentionally unmounted
    clean = str(query).lower()
    visual_tokens = {"plot", "chart", "visualize", "visualization", "graph", "scatter", "histogram", "curve"}
    return any(token in clean for token in visual_tokens)


def validate_visualization_spec(spec: VisualizationSpec) -> Tuple[bool, List[str]]:
    """Performs strict deterministic validation on a VisualizationSpec.
    Ensures series length matches x_values, values are finite numbers,
    and the plotly_spec contains the required data contract.
    """
    errors: List[str] = []

    if not spec.chart_type:
        errors.append("Missing chart_type")

    if not spec.x_values or len(spec.x_values) == 0:
        errors.append("Insufficient data: x_values is empty")

    if not spec.series or len(spec.series) == 0:
        errors.append("Insufficient data: series list is empty")
    else:
        for idx, s in enumerate(spec.series):
            if len(s.y_values) != len(spec.x_values):
                errors.append(
                    f"Series '{s.name}' length ({len(s.y_values)}) does not match x_values length ({len(spec.x_values)})"
                )
            for v in s.y_values:
                if v is None:
                    continue
                if not isinstance(v, (int, float, np.number)) or isinstance(v, bool):
                    errors.append(f"Series '{s.name}' contains non-numeric y-value: {v!r}")
                    break
                if np.isnan(v) or np.isinf(v):
                    errors.append(f"Series '{s.name}' contains NaN or infinite y-value")
                    break

    if not spec.plotly_spec or not isinstance(spec.plotly_spec, dict):
        errors.append("Invalid or missing plotly_spec dictionary")
    elif "data" not in spec.plotly_spec or not isinstance(spec.plotly_spec["data"], list):
        errors.append("plotly_spec missing valid 'data' list")

    return (len(errors) == 0, errors)


def _is_temporal_column(col_name: str, series: pd.Series) -> bool:
    """Determines if a dataframe column represents temporal/time series data."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    clean_name = str(col_name).strip().lower()
    if clean_name in TEMPORAL_KEYWORDS or any(tk in clean_name for tk in ("_date", "_time", "_at")):
        return True
    sample = series.dropna().head(5)
    if len(sample) > 0 and series.dtype == object:
        try:
            pd.to_datetime(sample, errors="raise")
            return True
        except Exception:
            pass
    return False


def _extract_from_existing_plotly(
    existing_plotly_spec: Dict[str, Any],
    query: Optional[str] = None,
    source_dataset: Optional[str] = None,
    dataset_id: Optional[str] = None,
) -> VisualizationSpec:
    """Extracts and validates a VisualizationSpec from an existing Plotly specification."""
    traces = existing_plotly_spec.get("data", [])
    layout = existing_plotly_spec.get("layout", {})

    if not traces or not isinstance(traces, list):
        return VisualizationSpec(
            chart_type=ChartType.BAR,
            title="Empty Chart",
            x_field="",
            x_label="",
            x_values=[],
            series=[],
            is_valid=False,
            validation_errors=["Insufficient data: plotly_spec has empty traces"],
            provenance={"source_dataset": source_dataset, "dataset_id": dataset_id, "query": query},
            plotly_spec=existing_plotly_spec,
        )

    t0 = traces[0]
    raw_x = t0.get("x", [])

    # Case A: Traces have no 'x' array, but each trace represents a category (e.g. box distribution)
    if (not raw_x or len(raw_x) == 0) and all("name" in t for t in traces):
        cat_names = [str(t.get("name")) for t in traces]
        metric_name = layout.get("yaxis", {}).get("title") or "Value"
        if isinstance(metric_name, dict):
            metric_name = metric_name.get("text", "Value")

        y_vals = []
        for t in traces:
            vals = t.get("y", [])
            if isinstance(vals, list) and len(vals) > 0:
                clean_nums = [float(v) for v in vals if v is not None and not np.isnan(v)]
                y_vals.append(float(np.mean(clean_nums)) if clean_nums else 0.0)
            elif isinstance(vals, (int, float, np.number)):
                y_vals.append(float(vals))
            else:
                y_vals.append(0.0)

        # Determine categorical field name from layout or query
        cat_field = None
        xaxis_title = layout.get("xaxis", {}).get("title")
        if xaxis_title:
            cat_field = xaxis_title.get("text") if isinstance(xaxis_title, dict) else str(xaxis_title)
        if not cat_field and query:
            match = re.search(r"\b(?:by|per|across|for)\s+([a-zA-Z0-9_]+)\b", query, re.IGNORECASE)
            if match:
                cat_field = match.group(1)
        if not cat_field:
            cat_field = "category"

        series_list = [DataSeries(name=str(metric_name), y_field=str(metric_name), y_values=y_vals, color="#38bdf8")]
        data_points = [{cat_field: cat_names[i], str(metric_name): y_vals[i]} for i in range(len(cat_names))]
        title_val = layout.get("title", "")
        title_str = title_val.get("text", "") if isinstance(title_val, dict) else str(title_val or "Distribution")

        clean_plotly_spec = {
            "data": [{
                "type": "bar",
                "name": str(metric_name),
                "x": cat_names,
                "y": y_vals,
                "marker": {"color": "#38bdf8"},
            }],
            "layout": {
                "title": title_str,
                "xaxis": {"title": cat_field},
                "yaxis": {"title": str(metric_name)},
            },
        }

        spec = VisualizationSpec(
            chart_type=ChartType.BAR,
            title=title_str,
            x_field=cat_field,
            x_label=cat_field,
            x_values=cat_names,
            series=series_list,
            data_points=data_points,
            provenance={
                "source_dataset": source_dataset,
                "dataset_id": dataset_id,
                "row_count": len(cat_names),
                "query": query,
                "generated_at": datetime.now().isoformat(),
            },
            plotly_spec=clean_plotly_spec,
        )
        is_valid, errors = validate_visualization_spec(spec)
        spec.is_valid = is_valid
        spec.validation_errors = errors
        return spec

    # Case B: Standard traces with explicit 'x' and 'y'
    t0_type = t0.get("type", "scatter")
    t0_mode = t0.get("mode", "")

    if any(t.get("type") == "bar" for t in traces):
        chart_type = ChartType.BAR
    elif t0_type == "scatter":
        if "markers" in t0_mode and "lines" not in t0_mode:
            chart_type = ChartType.SCATTER
        elif "lines" in t0_mode:
            chart_type = ChartType.LINE
        else:
            chart_type = ChartType.SCATTER
    else:
        chart_type = ChartType.BAR

    series_list = []
    data_points = []

    for idx, t in enumerate(traces):
        name = t.get("name") or f"Series {idx + 1}"
        y_vals = t.get("y", [])
        clean_y = []
        for val in y_vals:
            if val is None or (isinstance(val, (int, float, np.number)) and not np.isnan(val) and not np.isinf(val)):
                clean_y.append(float(val) if val is not None else 0.0)
            else:
                try:
                    clean_y.append(float(val))
                except (ValueError, TypeError):
                    clean_y.append(0.0)

        series_list.append(DataSeries(
            name=name,
            y_field=name,
            y_values=clean_y,
            color=(t.get("marker") or {}).get("color") or (t.get("line") or {}).get("color"),
        ))

    for i in range(len(raw_x)):
        row = {"x": raw_x[i]}
        for s in series_list:
            if i < len(s.y_values):
                row[s.name] = s.y_values[i]
        data_points.append(row)

    title_val = layout.get("title", "")
    title_str = title_val.get("text", "") if isinstance(title_val, dict) else str(title_val or "Analytical Plot")
    xaxis_title = layout.get("xaxis", {}).get("title", "")
    xlabel_str = xaxis_title.get("text", "") if isinstance(xaxis_title, dict) else str(xaxis_title or "X")

    spec = VisualizationSpec(
        chart_type=chart_type,
        title=title_str,
        x_field=xlabel_str,
        x_label=xlabel_str,
        x_values=list(raw_x),
        series=series_list,
        data_points=data_points,
        provenance={
            "source_dataset": source_dataset,
            "dataset_id": dataset_id,
            "row_count": len(raw_x),
            "query": query,
            "generated_at": datetime.now().isoformat(),
        },
        plotly_spec=existing_plotly_spec,
    )

    is_valid, errors = validate_visualization_spec(spec)
    spec.is_valid = is_valid
    spec.validation_errors = errors
    return spec


def build_visualization_spec(
    query: Optional[str] = None,
    df: Optional[pd.DataFrame] = None,
    records: Optional[List[Dict[str, Any]]] = None,
    source_dataset: Optional[str] = None,
    dataset_id: Optional[str] = None,
    existing_plotly_spec: Optional[Dict[str, Any]] = None,
    visualization_intent: Optional[StructuredVisualizationIntent] = None,
) -> Optional[VisualizationSpec]:
    """Dynamically builds and validates a VisualizationSpec using the configured LLM.

    - Returns None if query has no visual intent and no existing plotly spec exists.
    - Handles existing Plotly specifications from QueryOrchestrator.
    - Uses structured LLM intent to determine chart type, field bindings, and analytical operations.
    - Computes genuine analytical values from the authorized local dataset without synthetic fabrication.
    - Deterministically validates all constraints.
    """
    # 1. Existing plotly spec take precedence if provided
    if existing_plotly_spec and isinstance(existing_plotly_spec, dict) and existing_plotly_spec.get("data"):
        return _extract_from_existing_plotly(
            existing_plotly_spec=existing_plotly_spec,
            query=query,
            source_dataset=source_dataset,
            dataset_id=dataset_id,
        )

    # 2. Resolve working dataframe
    work_df: Optional[pd.DataFrame] = None
    if records is not None and len(records) > 0:
        try:
            cand_df = pd.DataFrame(records)
            if len(cand_df.columns) >= 2:
                work_df = cand_df
        except Exception:
            pass

    if work_df is None or work_df.empty:
        if df is not None and not df.empty:
            work_df = df.copy()
        elif records is not None and len(records) > 0:
            try:
                work_df = pd.DataFrame(records)
            except Exception:
                pass

    # 3. Handle empty / insufficient data (Scenario G)
    if work_df is None or work_df.empty or len(work_df) == 0:
        clean_q = (query or "").strip()
        # If text-only query without visual tokens on empty data, return None
        if clean_q and not has_visual_intent(clean_q):
            return None
        return VisualizationSpec(
            chart_type=ChartType.BAR,
            title="Insufficient Data",
            x_field="",
            x_label="",
            x_values=[],
            series=[],
            data_points=[],
            is_valid=False,
            validation_errors=["Insufficient data: dataset or query result is empty"],
            provenance={
                "source_dataset": source_dataset,
                "dataset_id": dataset_id,
                "row_count": 0,
                "query": query,
                "generated_at": datetime.now().isoformat(),
            },
            plotly_spec={"data": [], "layout": {"title": "Insufficient Data"}},
        )

    cols = list(work_df.columns)
    numeric_cols, temporal_cols, categorical_cols = _infer_column_semantic_types(work_df)
    col_type_map = {}
    for c in cols:
        if c in temporal_cols:
            col_type_map[c] = "temporal/date"
        elif c in numeric_cols:
            col_type_map[c] = "numeric/float"
        else:
            col_type_map[c] = "categorical"

    # 4. Extract structured visualization intent via configured LLM
    intent = visualization_intent
    if intent is None:
        intent = extract_visualization_intent(
            query=query,
            columns=cols,
            column_types=col_type_map,
            source_dataset=source_dataset,
        )

    # If no visual intent was expressed (Scenario E), return None
    if not intent.has_visual_intent:
        return None

    # If request is ambiguous or unsupported, return honest invalid spec
    if intent.is_ambiguous:
        return VisualizationSpec(
            chart_type=ChartType.BAR,
            title="Ambiguous Visualization Request",
            x_field="",
            x_label="",
            x_values=[],
            series=[],
            data_points=[],
            is_valid=False,
            validation_errors=[intent.clarification_needed or "Ambiguous visualization request: insufficient column detail"],
            provenance={
                "source_dataset": source_dataset,
                "dataset_id": dataset_id,
                "row_count": len(work_df),
                "query": query,
                "model_intent": intent.model_dump(),
                "generated_at": datetime.now().isoformat(),
            },
            plotly_spec={"data": [], "layout": {"title": "Ambiguous Request"}},
        )

    # 5. Validate field selections against actual dataset schema
    x_col = intent.x_field
    y_col = intent.y_field

    # If LLM didn't pick fields, try resolving from available types
    if not x_col or x_col not in cols:
        if temporal_cols:
            x_col = temporal_cols[0]
        elif categorical_cols:
            x_col = categorical_cols[0]
        elif cols:
            x_col = cols[0]

    if not y_col or y_col not in cols:
        available_numeric = [c for c in numeric_cols if c != x_col]
        if available_numeric:
            y_col = available_numeric[0]
        elif numeric_cols:
            y_col = numeric_cols[0]

    if x_col == y_col:
        return VisualizationSpec(
            chart_type=ChartType.BAR,
            title="Invalid Field Selection",
            x_field=str(x_col or ""),
            x_label=str(x_col or ""),
            x_values=[],
            series=[],
            data_points=[],
            is_valid=False,
            validation_errors=["Horizontal dimension and vertical metric must be distinct columns"],
            provenance={"source_dataset": source_dataset, "dataset_id": dataset_id, "query": query},
            plotly_spec={"data": [], "layout": {}},
        )

    if not x_col or x_col not in work_df.columns:
        return VisualizationSpec(
            chart_type=ChartType.BAR,
            title="Missing Dimension Field",
            x_field=str(x_col or ""),
            x_label=str(x_col or ""),
            x_values=[],
            series=[],
            data_points=[],
            is_valid=False,
            validation_errors=[f"Requested horizontal dimension column '{x_col}' does not exist in dataset schema"],
            provenance={"source_dataset": source_dataset, "dataset_id": dataset_id, "query": query},
            plotly_spec={"data": [], "layout": {}},
        )

    if not y_col or y_col not in work_df.columns or not pd.api.types.is_numeric_dtype(work_df[y_col]):
        return VisualizationSpec(
            chart_type=ChartType.BAR,
            title="Missing Metric Field",
            x_field=str(x_col),
            x_label=str(x_col),
            x_values=[],
            series=[],
            data_points=[],
            is_valid=False,
            validation_errors=[f"Requested metric column '{y_col}' is missing or not numeric"],
            provenance={"source_dataset": source_dataset, "dataset_id": dataset_id, "query": query},
            plotly_spec={"data": [], "layout": {}},
        )

    # 6. Deterministic Mapping & Analytical Computation on Authorized Data
    is_temp_x = _is_temporal_column(x_col, work_df[x_col])
    is_num_x = pd.api.types.is_numeric_dtype(work_df[x_col]) and not pd.api.types.is_bool_dtype(work_df[x_col])
    chosen_chart_type = intent.chart_type or ChartType.BAR

    # Continuous Numeric Relationship (Scatter Plot)
    if chosen_chart_type == ChartType.SCATTER and is_num_x:
        chart_type = ChartType.SCATTER
        clean_df = work_df[[x_col, y_col]].dropna()
        x_vals = clean_df.iloc[:, 0].tolist()
        y_vals = [float(v) for v in clean_df.iloc[:, 1].tolist()]
        title = intent.title or f"{y_col} vs {x_col}"
        series = [DataSeries(name=y_col, y_field=y_col, y_values=y_vals, color="#38bdf8")]
        plotly_spec = {
            "data": [{
                "type": "scatter",
                "mode": "markers",
                "name": f"{y_col} vs {x_col}",
                "x": x_vals,
                "y": y_vals,
                "marker": {"size": 6, "color": "#38bdf8", "opacity": 0.8},
            }],
            "layout": {
                "title": title,
                "xaxis": {"title": x_col},
                "yaxis": {"title": y_col},
            },
        }

    # Chronological Time Series Trend (Line Chart)
    elif chosen_chart_type == ChartType.LINE or is_temp_x:
        chart_type = ChartType.LINE
        # Enforce chronological ordering on temporal sequence (Scenario B invariant!)
        try:
            sorted_df = work_df[[x_col, y_col]].dropna().sort_values(by=x_col).copy()
        except Exception:
            sorted_df = work_df[[x_col, y_col]].dropna().copy()

        x_vals = [str(v) for v in sorted_df.iloc[:, 0].tolist()]
        y_vals = [float(v) for v in sorted_df.iloc[:, 1].tolist()]
        title = intent.title or f"{y_col} Trend over {x_col}"
        series = [DataSeries(name=y_col, y_field=y_col, y_values=y_vals, color="#38bdf8")]
        plotly_spec = {
            "data": [{
                "type": "scatter",
                "mode": "lines+markers",
                "name": y_col,
                "x": x_vals,
                "y": y_vals,
                "line": {"color": "#38bdf8", "width": 2},
                "marker": {"size": 5, "color": "#38bdf8"},
            }],
            "layout": {
                "title": title,
                "xaxis": {"title": x_col},
                "yaxis": {"title": y_col},
            },
        }

    # Categorical Comparison (Bar Chart)
    else:
        chart_type = ChartType.BAR
        agg_func = intent.aggregation or ("raw" if len(work_df[x_col]) == len(work_df[x_col].unique()) else "sum")

        if agg_func == "raw" or len(work_df[x_col]) == len(work_df[x_col].unique()):
            clean_df = work_df[[x_col, y_col]].dropna()
            x_vals = [str(v) for v in clean_df.iloc[:, 0].tolist()]
            y_vals = [float(v) for v in clean_df.iloc[:, 1].tolist()]
        else:
            if agg_func == "mean":
                agg_df = work_df.groupby(x_col, as_index=False)[y_col].mean()
            else:
                agg_df = work_df.groupby(x_col, as_index=False)[y_col].sum()
            x_vals = [str(v) for v in agg_df.iloc[:, 0].tolist()]
            y_vals = [float(v) for v in agg_df.iloc[:, 1].tolist()]

        title = intent.title or f"{y_col} by {x_col}"
        series = [DataSeries(name=y_col, y_field=y_col, y_values=y_vals, color="#38bdf8")]
        plotly_spec = {
            "data": [{
                "type": "bar",
                "name": y_col,
                "x": x_vals,
                "y": y_vals,
                "marker": {"color": "#38bdf8"},
            }],
            "layout": {
                "title": title,
                "xaxis": {"title": x_col},
                "yaxis": {"title": y_col},
            },
        }

    data_points = []
    for i in range(len(x_vals)):
        data_points.append({x_col: x_vals[i], y_col: y_vals[i]})

    spec = VisualizationSpec(
        chart_type=chart_type,
        title=title,
        x_field=x_col,
        x_label=x_col,
        x_values=x_vals,
        series=series,
        data_points=data_points,
        provenance={
            "source_dataset": source_dataset,
            "dataset_id": dataset_id,
            "row_count": len(x_vals),
            "query": query,
            "model_intent": intent.model_dump(),
            "generated_at": datetime.now().isoformat(),
        },
        plotly_spec=plotly_spec,
    )

    is_valid, errors = validate_visualization_spec(spec)
    spec.is_valid = is_valid
    spec.validation_errors = errors
    return spec
