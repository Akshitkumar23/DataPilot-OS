"""
DataPilot OS — Canonical MIME DisplayBundle Registry & Offline ECharts Adapter.

Normalizes every DataPilot Copilot / DS tool artifact into ranked, strictly
JSON-safe MIME representations without mutating or removing any existing
contract keys.
"""

from __future__ import annotations

import base64
import math
import os
import urllib.parse
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.agent.security import redact_secrets

# Canonical DataPilot MIME Types
MIME_GRID = "application/vnd.datapilot.grid+json"
MIME_ECHARTS = "application/vnd.echarts+json"
MIME_PLOTLY = "application/vnd.plotly.v1+json"
MIME_METRICS = "application/vnd.datapilot.metrics+json"
MIME_DIFF = "application/vnd.datapilot.diff+json"
MIME_FILE = "application/vnd.datapilot.file+json"
MIME_DOCUMENT = "application/vnd.datapilot.document+json"
MIME_WEB = "application/vnd.datapilot.web+json"
MIME_DESKTOP = "application/vnd.datapilot.desktop+json"
MIME_COMMAND = "application/vnd.datapilot.command+json"
MIME_JSON = "application/vnd.datapilot.json+json"
MIME_MARKDOWN = "text/markdown"
MIME_HTML_SANDBOX = "text/html;profile=sandbox"
MIME_MCP_APP = "text/html;profile=mcp-app"
MIME_PNG = "image/png"

MAX_DISPLAY_GRID_ROWS = 500
MAX_DISPLAY_GRID_COLUMNS = 100
_SANDBOX_FALLBACK_PRIORITY = 60

_ECHARTS_PALETTE: Tuple[str, ...] = (
    "#38bdf8",
    "#10b981",
    "#f59e0b",
    "#a855f7",
    "#ec4899",
    "#6366f1",
    "#06b6d4",
    "#f97316",
)

_DESKTOP_ARTIFACT_KEYS: Tuple[str, ...] = (
    "desktop_windows",
    "desktop_observation",
    "target_capture_grant",
    "desktop_evidence",
    "desktop_wait",
)

_STRUCTURED_JSON_KEYS: Tuple[Tuple[str, str], ...] = (
    ("python_result", "python_result"),
    ("system_info", "system_info"),
    ("reconciliation_report", "reconciliation_report"),
    ("discovered_tools", "discovered_tools"),
    ("mcp_servers", "mcp_servers"),
    ("mcp_tools", "mcp_tools"),
    ("mcp_resources", "mcp_resources"),
    ("mcp_resource", "mcp_resource"),
    ("mcp_result", "mcp_result"),
    ("datasets", "datasets"),
    ("skills", "skills"),
    ("subagent_results", "subagent_results"),
    ("subagent_runs", "subagent_runs"),
    ("subagent_run", "subagent_run"),
    ("subagent_message", "subagent_message"),
    ("background_tasks", "background_tasks"),
    ("background_task", "background_task"),
    ("steps_updated", "steps_updated"),
    ("clarification", "clarification"),
    ("resource_telemetry", "resource_telemetry"),
    ("profile_summary", "profile_summary"),
)


def _json_safe(obj: Any, *, _depth: int = 0) -> Any:
    """Recursively convert values into RFC 8259 JSON-safe primitives (scrubs NaN/Inf)."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if _depth > 32:
        return str(obj)
    if type(obj).__name__ in ("NaTType", "NAType"):
        return None
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Decimal):
        return None if (obj.is_nan() or obj.is_infinite()) else float(obj)
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", errors="replace")
    if hasattr(obj, "item") and not isinstance(obj, (dict, list, tuple, set, frozenset)):
        try:
            return _json_safe(obj.item(), _depth=_depth + 1)
        except Exception:
            return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, _depth=_depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, _depth=_depth + 1) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_json_safe(v, _depth=_depth + 1) for v in sorted(obj, key=str)]
    return str(obj)


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(num) or math.isinf(num)) else num


def _extract_title_text(val: Any) -> str:
    if isinstance(val, dict):
        return str(val.get("text") or "").strip()
    if val is None:
        return ""
    return str(val).strip()


def _quantile_sorted(sorted_vals: List[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _box_five_number_summary(raw_values: Sequence[Any]) -> Optional[List[float]]:
    nums = sorted(v for v in (_safe_float(x) for x in raw_values) if v is not None)
    if not nums:
        return None
    return [
        round(nums[0], 4),
        round(_quantile_sorted(nums, 0.25), 4),
        round(_quantile_sorted(nums, 0.50), 4),
        round(_quantile_sorted(nums, 0.75), 4),
        round(nums[-1], 4),
    ]


def _dark_echarts_base(title: str = "") -> Dict[str, Any]:
    opt: Dict[str, Any] = {
        "backgroundColor": "transparent",
        "color": list(_ECHARTS_PALETTE),
        "tooltip": {
            "backgroundColor": "#0f172a",
            "borderColor": "#334155",
            "borderWidth": 1,
            "textStyle": {"color": "#f8fafc", "fontSize": 12},
        },
        "grid": {
            "left": 56,
            "right": 24,
            "top": 52 if title else 28,
            "bottom": 46,
            "containLabel": True,
        },
    }
    if title:
        opt["title"] = {
            "text": str(title),
            "left": "center",
            "top": 8,
            "textStyle": {"color": "#f8fafc", "fontSize": 13, "fontWeight": 600},
        }
    return opt


def _dark_axis(axis_type: str, name: str = "", data: Optional[List[Any]] = None) -> Dict[str, Any]:
    ax: Dict[str, Any] = {
        "type": axis_type,
        "axisLine": {"lineStyle": {"color": "#334155"}},
        "axisTick": {"lineStyle": {"color": "#334155"}},
        "axisLabel": {"color": "#94a3b8", "fontSize": 11},
        "splitLine": {
            "show": axis_type == "value",
            "lineStyle": {"color": "#1e293b", "type": "dashed"},
        },
    }
    if name:
        ax["name"] = str(name)
        ax["nameLocation"] = "middle"
        ax["nameGap"] = 32 if axis_type == "category" else 42
        ax["nameTextStyle"] = {"color": "#cbd5e1", "fontSize": 11}
    if data is not None:
        ax["data"] = data
        if axis_type == "category" and (len(data) > 6 or any(len(str(d)) > 12 for d in data[:12])):
            ax["axisLabel"]["rotate"] = 25
    return ax


def build_echarts_option_from_chart(
    chart_type: str,
    *,
    title: str = "",
    x_label: str = "",
    y_label: str = "",
    x_values: Optional[Sequence[Any]] = None,
    series: Optional[Sequence[Dict[str, Any]]] = None,
    rows: Optional[Sequence[Dict[str, Any]]] = None,
    matrix: Optional[Dict[str, Any]] = None,
    labels: Optional[Sequence[str]] = None,
    values: Optional[Sequence[float]] = None,
    stacked: bool = False,
) -> Dict[str, Any]:
    """Build an offline dark-theme Apache ECharts config for DataPilot chart families."""
    ct = str(chart_type or "bar").strip().lower()
    if ct == "box":
        ct = "boxplot"

    opt = _dark_echarts_base(title=title)

    if ct == "pie":
        lbl_list = [str(x) for x in (labels or x_values or [])]
        raw_vals = list(values or [])
        if not raw_vals and series:
            raw_vals = list(series[0].get("data") or series[0].get("y_values") or [])
        if not lbl_list and rows:
            for r in rows:
                if isinstance(r, dict):
                    lbl_list.append(str(r.get("name") or r.get("label") or r.get("category") or ""))
                    raw_vals.append(r.get("value") if "value" in r else r.get("count"))
        pie_items = []
        for idx, (lbl, val) in enumerate(zip(lbl_list, raw_vals)):
            num = _safe_float(val)
            if num is None:
                continue
            pie_items.append({
                "name": lbl,
                "value": num,
                "itemStyle": {"color": _ECHARTS_PALETTE[idx % len(_ECHARTS_PALETTE)]},
            })
        opt["tooltip"]["trigger"] = "item"
        opt["legend"] = {
            "orient": "vertical",
            "right": 8,
            "top": "middle",
            "textStyle": {"color": "#cbd5e1", "fontSize": 11},
        }
        opt["grid"] = {"left": 16, "right": 16, "top": 44 if title else 16, "bottom": 16}
        opt["series"] = [{
            "type": "pie",
            "name": y_label or "Share",
            "radius": ["44%", "72%"],
            "center": ["38%", "54%"],
            "data": pie_items,
            "label": {"color": "#e2e8f0", "fontSize": 11},
            "itemStyle": {"borderColor": "#090d16", "borderWidth": 2},
        }]
        return _json_safe(opt)

    if ct == "heatmap":
        m = matrix if isinstance(matrix, dict) else {}
        x_cats = [str(c) for c in (m.get("x_labels") or x_values or [])]
        y_cats = [str(r) for r in (m.get("y_labels") or [])]
        raw_grid = m.get("values") or []
        is_corr = bool(m.get("is_corr", False))
        cells: List[List[Any]] = []
        observed_nums: List[float] = []
        for yi, row_vals in enumerate(raw_grid):
            if not isinstance(row_vals, (list, tuple)):
                continue
            for xi, cell in enumerate(row_vals):
                num = _safe_float(cell)
                if num is None:
                    continue
                rounded = round(num, 3) if is_corr else round(num, 4)
                cells.append([xi, yi, rounded])
                observed_nums.append(rounded)
        vmin = _safe_float(m.get("vmin"))
        vmax = _safe_float(m.get("vmax"))
        if vmin is None:
            vmin = min(observed_nums) if observed_nums else 0.0
        if vmax is None:
            vmax = max(observed_nums) if observed_nums else 1.0
        if vmin == vmax:
            vmax = vmin + 1.0

        opt["tooltip"]["trigger"] = "item"
        opt["grid"] = {"left": 76, "right": 24, "top": 52 if title else 28, "bottom": 78, "containLabel": True}
        opt["xAxis"] = {**_dark_axis("category", x_label, x_cats), "splitArea": {"show": True}}
        opt["yAxis"] = {**_dark_axis("category", y_label, y_cats), "splitArea": {"show": True}}
        opt["visualMap"] = {
            "min": vmin,
            "max": vmax,
            "calculable": True,
            "orient": "horizontal",
            "left": "center",
            "bottom": 8,
            "textStyle": {"color": "#cbd5e1", "fontSize": 11},
            "inRange": {
                "color": ["#1e3a8a", "#0f172a", "#ef4444"] if is_corr else ["#0f172a", "#0284c7", "#38bdf8"]
            },
        }
        opt["series"] = [{
            "type": "heatmap",
            "name": title or "Heatmap",
            "data": cells,
            "label": {"show": len(cells) <= 196, "color": "#f8fafc", "fontSize": 10},
            "emphasis": {"itemStyle": {"shadowBlur": 8, "shadowColor": "rgba(56, 189, 248, 0.45)"}},
        }]
        return _json_safe(opt)

    if ct == "boxplot":
        groups: List[str] = []
        box_data: List[List[float]] = []
        if rows:
            for r in rows:
                if not isinstance(r, dict):
                    continue
                vals_5 = [
                    _safe_float(r.get("min")),
                    _safe_float(r.get("q1")),
                    _safe_float(r.get("median")),
                    _safe_float(r.get("q3")),
                    _safe_float(r.get("max")),
                ]
                if all(v is not None for v in vals_5):
                    groups.append(str(r.get("group") or r.get("name") or len(groups) + 1))
                    box_data.append([float(v) for v in vals_5])
        elif series:
            groups = [str(x) for x in (x_values or [])]
            s0 = series[0]
            raw_data = s0.get("data") or []
            for idx, item in enumerate(raw_data):
                if isinstance(item, (list, tuple)) and len(item) == 5:
                    vals_5 = [_safe_float(v) for v in item]
                    if all(v is not None for v in vals_5):
                        box_data.append([float(v) for v in vals_5])
                        if idx >= len(groups):
                            groups.append(str(idx + 1))

        opt["tooltip"]["trigger"] = "item"
        opt["xAxis"] = _dark_axis("category", x_label, groups)
        opt["yAxis"] = {**_dark_axis("value", y_label), "scale": True}
        opt["series"] = [{
            "type": "boxplot",
            "name": y_label or "Distribution",
            "data": box_data,
            "itemStyle": {
                "color": "#1e3a5f",
                "borderColor": "#38bdf8",
                "borderWidth": 1.5,
            },
        }]
        return _json_safe(opt)

    x_list = [_json_safe(x) for x in (x_values or [])]
    series_list = list(series or [])

    if ct == "scatter":
        all_numeric_x = bool(x_list) and all(_safe_float(x) is not None for x in x_list if x is not None)
        if not x_list and series_list:
            first_data = series_list[0].get("data") or []
            if first_data and isinstance(first_data[0], (list, tuple)) and len(first_data[0]) >= 2:
                all_numeric_x = True

        opt["tooltip"]["trigger"] = "item"
        if all_numeric_x:
            opt["xAxis"] = {**_dark_axis("value", x_label), "scale": True}
        else:
            opt["xAxis"] = _dark_axis("category", x_label, x_list)
        opt["yAxis"] = {**_dark_axis("value", y_label), "scale": True}

        ec_series: List[Dict[str, Any]] = []
        for idx, s in enumerate(series_list):
            color = s.get("color") or _ECHARTS_PALETTE[idx % len(_ECHARTS_PALETTE)]
            raw_y = s.get("data") if "data" in s else s.get("y_values") or []
            if raw_y and isinstance(raw_y[0], (list, tuple)):
                pts = [[_safe_float(p[0]), _safe_float(p[1])] for p in raw_y if len(p) >= 2]
            elif all_numeric_x:
                pts = [
                    [_safe_float(xv), _safe_float(yv)]
                    for xv, yv in zip(x_list, raw_y)
                    if _safe_float(xv) is not None and _safe_float(yv) is not None
                ]
            else:
                pts = [_safe_float(yv) for yv in raw_y]
            ec_series.append({
                "type": "scatter",
                "name": str(s.get("name") or f"Series {idx + 1}"),
                "data": pts,
                "symbolSize": 8,
                "itemStyle": {"color": color, "opacity": 0.85},
            })
        if len(ec_series) > 1:
            opt["legend"] = {"bottom": 4, "textStyle": {"color": "#cbd5e1", "fontSize": 11}}
        if len(x_list) > 25:
            opt["dataZoom"] = [{"type": "inside"}]
        opt["series"] = ec_series
        return _json_safe(opt)

    # bar / histogram / line
    is_line = ct == "line"
    is_hist = ct == "histogram"
    opt["tooltip"]["trigger"] = "axis"
    opt["xAxis"] = _dark_axis("category", x_label, x_list)
    opt["yAxis"] = _dark_axis("value", y_label)
    ec_series = []
    for idx, s in enumerate(series_list):
        color = s.get("color") or _ECHARTS_PALETTE[idx % len(_ECHARTS_PALETTE)]
        raw_y = s.get("data") if "data" in s else s.get("y_values") or []
        y_clean = [_safe_float(v) for v in raw_y]
        entry: Dict[str, Any] = {
            "type": "line" if is_line else "bar",
            "name": str(s.get("name") or f"Series {idx + 1}"),
            "data": y_clean,
            "itemStyle": {"color": color},
        }
        if is_line:
            entry["smooth"] = False
            entry["showSymbol"] = len(x_list) <= 60
            entry["lineStyle"] = {"width": 2, "color": color}
        else:
            entry["itemStyle"]["borderRadius"] = [2, 2, 0, 0] if is_hist else [4, 4, 0, 0]
            if is_hist:
                entry["barCategoryGap"] = "8%"
            if stacked:
                entry["stack"] = "total"
        ec_series.append(entry)

    if len(ec_series) > 1:
        opt["legend"] = {"bottom": 4, "textStyle": {"color": "#cbd5e1", "fontSize": 11}}
    if len(x_list) > 25:
        opt["dataZoom"] = [{"type": "inside"}]
    opt["series"] = ec_series
    return _json_safe(opt)


def plotly_spec_to_echarts_option(spec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Convert a Plotly `{data, layout}` specification into a dark-theme ECharts option."""
    if not isinstance(spec, dict):
        return None
    raw_traces = spec.get("data")
    if not isinstance(raw_traces, list) or not raw_traces:
        return None
    traces = [t for t in raw_traces if isinstance(t, dict)]
    if not traces:
        return None

    layout = spec.get("layout") if isinstance(spec.get("layout"), dict) else {}
    title = _extract_title_text(layout.get("title"))
    x_label = _extract_title_text((layout.get("xaxis") or {}).get("title") if isinstance(layout.get("xaxis"), dict) else "")
    y_label = _extract_title_text((layout.get("yaxis") or {}).get("title") if isinstance(layout.get("yaxis"), dict) else "")

    t0 = traces[0]
    t0_type = str(t0.get("type") or "scatter").strip().lower()

    if t0_type == "pie":
        return build_echarts_option_from_chart(
            "pie",
            title=title,
            x_label=x_label,
            y_label=y_label,
            labels=[str(v) for v in (t0.get("labels") or [])],
            values=list(t0.get("values") or []),
        )

    if t0_type == "heatmap":
        z = t0.get("z") or []
        return build_echarts_option_from_chart(
            "heatmap",
            title=title,
            x_label=x_label,
            y_label=y_label,
            matrix={
                "x_labels": [str(v) for v in (t0.get("x") or [])],
                "y_labels": [str(v) for v in (t0.get("y") or [])],
                "values": z,
                "vmin": _safe_float(t0.get("zmin")),
                "vmax": _safe_float(t0.get("zmax")),
            },
        )

    if t0_type == "box":
        rows: List[Dict[str, Any]] = []
        if len(traces) == 1 and isinstance(t0.get("x"), list) and isinstance(t0.get("y"), list) and len(t0["x"]) == len(t0["y"]):
            grouped: Dict[str, List[Any]] = {}
            for gx, gy in zip(t0["x"], t0["y"]):
                grouped.setdefault(str(gx), []).append(gy)
            for gname, gvals in grouped.items():
                summary = _box_five_number_summary(gvals)
                if summary:
                    rows.append({
                        "group": gname,
                        "min": summary[0],
                        "q1": summary[1],
                        "median": summary[2],
                        "q3": summary[3],
                        "max": summary[4],
                    })
        else:
            for idx, tr in enumerate(traces):
                summary = _box_five_number_summary(tr.get("y") or tr.get("x") or [])
                if summary:
                    rows.append({
                        "group": str(tr.get("name") or f"Group {idx + 1}"),
                        "min": summary[0],
                        "q1": summary[1],
                        "median": summary[2],
                        "q3": summary[3],
                        "max": summary[4],
                    })
        return build_echarts_option_from_chart(
            "boxplot",
            title=title,
            x_label=x_label,
            y_label=y_label,
            rows=rows,
        )

    if t0_type == "histogram":
        if isinstance(t0.get("x"), list) and isinstance(t0.get("y"), list):
            return build_echarts_option_from_chart(
                "histogram",
                title=title,
                x_label=x_label,
                y_label=y_label or "Count",
                x_values=t0["x"],
                series=[{"name": str(t0.get("name") or "count"), "data": t0["y"]}],
            )
        nums = sorted(v for v in (_safe_float(x) for x in (t0.get("x") or [])) if v is not None)
        if not nums:
            return None
        vmin, vmax = nums[0], nums[-1]
        n_bins = 1 if vmin == vmax else min(20, max(5, int(math.ceil(math.log2(len(nums)) + 1))))
        width = (vmax - vmin) / n_bins if vmax > vmin else 1.0
        counts = [0] * n_bins
        for val in nums:
            idx = min(n_bins - 1, max(0, int((val - vmin) / width))) if vmax > vmin else 0
            counts[idx] += 1
        bin_labels = [f"{vmin + i * width:.2f}–{vmin + (i + 1) * width:.2f}" for i in range(n_bins)]
        return build_echarts_option_from_chart(
            "histogram",
            title=title,
            x_label=x_label,
            y_label=y_label or "Count",
            x_values=bin_labels,
            series=[{"name": str(t0.get("name") or "count"), "data": counts}],
        )

    if any(str(t.get("type") or "").lower() == "bar" for t in traces):
        chart_type = "bar"
    elif t0_type == "line" or (t0_type == "scatter" and "lines" in str(t0.get("mode") or "").lower()):
        chart_type = "line"
    elif t0_type == "scatter":
        chart_type = "scatter"
    else:
        chart_type = "bar"

    x_values = list(t0.get("x") or [])
    ec_series: List[Dict[str, Any]] = []
    for idx, tr in enumerate(traces):
        marker = tr.get("marker") if isinstance(tr.get("marker"), dict) else {}
        line = tr.get("line") if isinstance(tr.get("line"), dict) else {}
        tr_color = marker.get("color") or line.get("color")
        if isinstance(tr_color, list):
            tr_color = tr_color[0] if tr_color else None
        ec_series.append({
            "name": str(tr.get("name") or y_label or f"Series {idx + 1}"),
            "data": list(tr.get("y") or []),
            "color": tr_color if isinstance(tr_color, str) else None,
        })

    return build_echarts_option_from_chart(
        chart_type,
        title=title,
        x_label=x_label,
        y_label=y_label,
        x_values=x_values,
        series=ec_series,
        stacked=str(layout.get("barmode") or "").lower() == "stack",
    )


def _is_unified_diff(text: Any) -> bool:
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped:
        return False
    has_from = stripped.startswith("--- ") or "\n--- " in stripped
    has_to = stripped.startswith("+++ ") or "\n+++ " in stripped
    has_hunk = "\n@@ " in stripped or stripped.startswith("@@ ")
    return (has_from and has_to) or (has_hunk and (has_from or has_to))


def _summarize_diff(diff_text: str) -> Dict[str, Any]:
    additions = 0
    deletions = 0
    hunks = 0
    for line in diff_text.splitlines():
        if line.startswith("@@ "):
            hunks += 1
        elif line.startswith("+") and not line.startswith("+++ "):
            additions += 1
        elif line.startswith("-") and not line.startswith("--- "):
            deletions += 1
    return {
        "diff_text": redact_secrets(diff_text),
        "additions": additions,
        "deletions": deletions,
        "hunks": hunks,
    }


def _extract_mcp_html_block(mcp_payload: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Return `(mime, data)` if an MCP result or resource contains renderable HTML/MCP-App UI."""
    ui_res = mcp_payload.get("ui_resource")
    if isinstance(ui_res, dict) and isinstance(ui_res.get("html"), str) and ui_res["html"].strip():
        mime_raw = str(ui_res.get("mimeType") or "").strip()
        uri = str(ui_res.get("uri") or "").strip()
        if mime_raw.lower().startswith("text/html"):
            mime = MIME_MCP_APP if ("mcp-app" in mime_raw.lower() or uri.startswith("ui://")) else MIME_HTML_SANDBOX
            return mime, {
                "html": ui_res["html"],
                "uri": uri or None,
                "mimeType": mime_raw or mime,
                "server": mcp_payload.get("server"),
                "tool": mcp_payload.get("tool"),
            }

    for container_key in ("contents", "content"):
        items = mcp_payload.get(container_key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            item_mime = str(item.get("mimeType") or "").strip()
            item_uri = str(item.get("uri") or mcp_payload.get("uri") or "").strip()
            html_text = item.get("text") if isinstance(item.get("text"), str) else None
            if not html_text and isinstance(item.get("blob"), str) and "html" in item_mime.lower():
                try:
                    html_text = base64.b64decode(item["blob"]).decode("utf-8", errors="replace")
                except Exception:
                    html_text = None
            if html_text and html_text.strip() and item_mime.lower().startswith("text/html"):
                mime = MIME_MCP_APP if ("mcp-app" in item_mime.lower() or item_uri.startswith("ui://")) else MIME_HTML_SANDBOX
                return mime, {
                    "html": html_text,
                    "uri": item_uri or None,
                    "mimeType": item_mime or mime,
                    "server": mcp_payload.get("server"),
                    "tool": mcp_payload.get("tool"),
                }
            res_obj = item.get("resource") if isinstance(item.get("resource"), dict) else None
            if res_obj and isinstance(res_obj.get("text"), str) and res_obj["text"].strip():
                r_mime = str(res_obj.get("mimeType") or "").strip()
                r_uri = str(res_obj.get("uri") or "").strip()
                if r_mime.lower().startswith("text/html"):
                    mime = MIME_MCP_APP if ("mcp-app" in r_mime.lower() or r_uri.startswith("ui://")) else MIME_HTML_SANDBOX
                    return mime, {
                        "html": res_obj["text"],
                        "uri": r_uri or None,
                        "mimeType": r_mime or mime,
                        "server": mcp_payload.get("server"),
                        "tool": mcp_payload.get("tool"),
                    }
    return None


def _sanitize_json_payload(key: str, val: Any) -> Any:
    safe = _json_safe(val)
    if key == "python_result" and isinstance(safe, dict):
        if isinstance(safe.get("stdout"), str):
            safe["stdout"] = redact_secrets(safe["stdout"])
        return safe
    if key == "mcp_result" and isinstance(safe, dict):
        if isinstance(safe.get("text"), str):
            safe["text"] = redact_secrets(safe["text"])
        return safe
    return safe


def _bounded_grid_payload(
    rows: Sequence[Any],
    columns: Sequence[Any],
    *,
    row_count: Optional[int] = None,
    truncated: bool = False,
) -> Dict[str, Any]:
    """Keep display bundles small; full datasets stay in backend/file artifacts."""
    try:
        total_rows = int(row_count) if row_count is not None else len(rows)
    except (TypeError, ValueError):
        total_rows = len(rows)
    raw_columns = list(columns)
    visible_raw_columns = raw_columns[:MAX_DISPLAY_GRID_COLUMNS]
    all_columns = [str(col) for col in raw_columns]
    visible_columns = [str(col) for col in visible_raw_columns]
    visible_rows: List[Any] = []
    for row in rows[:MAX_DISPLAY_GRID_ROWS]:
        if isinstance(row, dict) and visible_columns:
            visible_rows.append({str(col): row.get(col) for col in visible_raw_columns})
        elif isinstance(row, (list, tuple)) and visible_columns:
            visible_rows.append(list(row[:len(visible_columns)]))
        else:
            visible_rows.append(row)
    return {
        "columns": visible_columns,
        "rows": visible_rows,
        "row_count": total_rows,
        "column_count": len(all_columns),
        "truncated": bool(
            truncated
            or total_rows > len(visible_rows)
            or len(all_columns) > len(visible_columns)
        ),
        "rows_truncated": total_rows > len(visible_rows),
        "columns_truncated": len(all_columns) > len(visible_columns),
    }


def build_display_bundle(
    artifact: Dict[str, Any],
    artifact_type: str = "",
    title: str = "",
) -> List[Dict[str, Any]]:
    """
    Build ranked MIME display blocks for recognized DataPilot artifact payloads.

    Returns an empty list when `artifact` has no recognized DataPilot tool blocks
    (preserving explicit `unsupported: true` handling for unknown artifacts).
    """
    if not isinstance(artifact, dict) or not artifact:
        return []

    bundle: List[Dict[str, Any]] = []
    seen_mimes: set[Tuple[str, str]] = set()
    art_type_lower = str(artifact_type or artifact.get("type") or "").strip().lower()

    def _add(mime: str, kind: str, block_title: str, priority: int, data: Any) -> None:
        sig = (mime, kind)
        if sig in seen_mimes:
            return
        seen_mimes.add(sig)
        bundle.append({
            "mime": mime,
            "kind": kind,
            "title": block_title or title or kind.replace("_", " ").title(),
            "priority": int(priority),
            "data": _json_safe(data),
        })

    # 1. Sandboxed HTML & MCP Apps are escape hatches, below declarative blocks.
    html_box = artifact.get("html_sandbox")
    if isinstance(html_box, str) and html_box.strip():
        _add(MIME_HTML_SANDBOX, "html_sandbox", title or "Interactive Widget", _SANDBOX_FALLBACK_PRIORITY, {"html": html_box})
    elif isinstance(html_box, dict) and isinstance(html_box.get("html"), str) and html_box["html"].strip():
        _add(MIME_HTML_SANDBOX, "html_sandbox", str(html_box.get("title") or title or "Interactive Widget"), _SANDBOX_FALLBACK_PRIORITY, html_box)

    top_ui_res = artifact.get("ui_resource")
    if isinstance(top_ui_res, dict) and isinstance(top_ui_res.get("html"), str) and top_ui_res["html"].strip():
        mime_raw = str(top_ui_res.get("mimeType") or "")
        uri = str(top_ui_res.get("uri") or "")
        if mime_raw.lower().startswith("text/html"):
            mime = MIME_MCP_APP if ("mcp-app" in mime_raw.lower() or uri.startswith("ui://")) else MIME_HTML_SANDBOX
            _add(mime, "mcp_app" if mime == MIME_MCP_APP else "html_sandbox", title or "MCP App", _SANDBOX_FALLBACK_PRIORITY, top_ui_res)

    for mcp_key in ("mcp_result", "mcp_resource"):
        mcp_val = artifact.get(mcp_key)
        if isinstance(mcp_val, dict):
            extracted = _extract_mcp_html_block(mcp_val)
            if extracted is not None:
                m_mime, m_data = extracted
                _add(
                    m_mime,
                    "mcp_app" if m_mime == MIME_MCP_APP else "html_sandbox",
                    title or str(mcp_val.get("tool") or mcp_val.get("uri") or "MCP App"),
                    _SANDBOX_FALLBACK_PRIORITY,
                    m_data,
                )

    # 2. Unified Diff (priority 92)
    raw_code = artifact.get("code")
    raw_diff = artifact.get("diff")
    diff_text: Optional[str] = None
    if isinstance(raw_code, str) and _is_unified_diff(raw_code):
        diff_text = raw_code
    elif isinstance(raw_diff, str) and raw_diff.strip():
        diff_text = raw_diff
    if diff_text is not None:
        diff_data = _summarize_diff(diff_text)
        if artifact.get("path"):
            diff_data["path"] = str(artifact["path"])
        _add(MIME_DIFF, "diff", title or "Code Diff", 92, diff_data)

    # 3. Exported / Workspace File Download (priority 90)
    raw_path = artifact.get("path")
    has_file_meta = (
        art_type_lower == "dataset_export"
        or bool(artifact.get("format"))
        or bool(artifact.get("sha256"))
        or bool(artifact.get("receipt_export"))
    )
    if isinstance(raw_path, str) and raw_path.strip() and has_file_meta:
        path_str = raw_path.strip()
        filename = os.path.basename(path_str) or "artifact"
        download_url = f"/api/chat/download-artifact-file?path={urllib.parse.quote(path_str, safe='')}"
        _add(
            MIME_FILE,
            "file",
            title or filename,
            90,
            {
                "path": path_str,
                "filename": filename,
                "format": artifact.get("format"),
                "sha256": artifact.get("sha256"),
                "size_bytes": artifact.get("size_bytes"),
                "receipt_id": artifact.get("receipt_id"),
                "download_url": download_url,
            },
        )

    # 4. Document Preview (.pdf / .xlsx / .parquet) (priority 88)
    doc_preview = artifact.get("document_preview")
    if isinstance(doc_preview, dict) and doc_preview:
        if isinstance(doc_preview.get("sheets"), dict):
            raw_previews = doc_preview["sheets"]
            doc_preview = dict(doc_preview)
            doc_preview.setdefault(
                "sheet_previews",
                {
                    str(name): (
                        {**sheet_data, "sample_rows": sheet_data["rows"]}
                        if isinstance(sheet_data, dict) and "rows" in sheet_data and "sample_rows" not in sheet_data
                        else sheet_data
                    )
                    for name, sheet_data in raw_previews.items()
                },
            )
            doc_preview["sheets"] = [
                str(s) for s in (doc_preview.get("sheet_names") or raw_previews.keys())
            ]
        doc_name = os.path.basename(str(doc_preview.get("path") or "")) or "Document Preview"
        _add(MIME_DOCUMENT, "document", title or doc_name, 88, doc_preview)

    # 5. Web Search & Web Page (priority 86)
    web_search = artifact.get("web_search")
    if isinstance(web_search, dict) and web_search:
        q_sent = str(web_search.get("query_sent") or "").strip()
        _add(MIME_WEB, "web_search", title or (f"Web Search: {q_sent}" if q_sent else "Web Search"), 86, {"mode": "search", **web_search})

    web_page = artifact.get("web_page")
    if isinstance(web_page, dict) and web_page:
        _add(MIME_WEB, "web_page", title or str(web_page.get("url") or "Web Page"), 86, {"mode": "page", **web_page})

    # 6. Interactive Charts: ECharts (85), Plotly (80), PNG fallback (40)
    chart_obj = artifact.get("chart") if isinstance(artifact.get("chart"), dict) else {}
    echarts_opt = artifact.get("echarts_option") or chart_obj.get("echarts_option")
    plotly_spec = artifact.get("plotly_spec") or chart_obj.get("plotly_spec")
    plot_img = artifact.get("plot_image") or artifact.get("plot_base64") or chart_obj.get("image_base64")

    if not isinstance(echarts_opt, dict) and isinstance(plotly_spec, dict) and plotly_spec.get("data"):
        echarts_opt = plotly_spec_to_echarts_option(plotly_spec)

    if isinstance(echarts_opt, dict) and echarts_opt.get("series"):
        _add(MIME_ECHARTS, "echarts", title or "Interactive Chart", 85, echarts_opt)

    if isinstance(plotly_spec, dict) and plotly_spec.get("data"):
        _add(MIME_PLOTLY, "plotly", title or "Plotly Specification", 80, plotly_spec)

    # 7. Tabular Grid (priority 82)
    table_val = artifact.get("table")
    grid_payload: Optional[Dict[str, Any]] = None
    if isinstance(table_val, dict) and (table_val.get("columns") or table_val.get("rows")):
        rows = table_val.get("rows") if isinstance(table_val.get("rows"), list) else []
        cols = table_val.get("columns") if isinstance(table_val.get("columns"), list) else []
        if not cols and rows and isinstance(rows[0], dict):
            cols = list(rows[0].keys())
        grid_payload = _bounded_grid_payload(
            rows,
            cols,
            row_count=artifact.get("row_count", table_val.get("row_count", len(rows))),
            truncated=bool(table_val.get("truncated", False)),
        )
    elif isinstance(table_val, list) and table_val:
        cols = list(artifact.get("columns") or (list(table_val[0].keys()) if isinstance(table_val[0], dict) else []))
        grid_payload = _bounded_grid_payload(
            table_val,
            cols,
            row_count=artifact.get("row_count", len(table_val)),
        )
    elif isinstance(artifact.get("data"), dict) and isinstance(artifact["data"].get("records"), list) and artifact["data"]["records"]:
        recs = artifact["data"]["records"]
        cols = list(artifact.get("columns") or (list(recs[0].keys()) if isinstance(recs[0], dict) else []))
        grid_payload = _bounded_grid_payload(recs, cols, row_count=len(recs))

    if grid_payload is not None:
        _add(MIME_GRID, "grid", title or "Data Table", 82, grid_payload)

    # 8. Metrics, CV Folds, Residuals, Thresholds, Leaderboard, Confusion Matrix (priority 78)
    metrics_payload: Dict[str, Any] = {}
    for mkey in (
        "metrics",
        "extended_metrics",
        "cv_folds",
        "residual_diagnostics",
        "threshold_tuning_payload",
        "leaderboard",
        "confusion_matrix",
    ):
        mval = artifact.get(mkey)
        if mval is not None and mval != {} and mval != []:
            metrics_payload[mkey] = mval
    if metrics_payload:
        _add(MIME_METRICS, "metrics", title or "Evaluation Metrics", 78, metrics_payload)

    # 9. Command Output (priority 76)
    cmd_out = artifact.get("command_output")
    if isinstance(cmd_out, dict):
        _add(
            MIME_COMMAND,
            "command",
            title or "Command Output",
            76,
            {
                "exit_code": cmd_out.get("exit_code"),
                "stdout": redact_secrets(str(cmd_out.get("stdout") or "")),
                "stderr": redact_secrets(str(cmd_out.get("stderr") or "")),
            },
        )

    # 10. Skill Markdown / Receipt HTML Badge
    skill_obj = artifact.get("skill")
    if isinstance(skill_obj, dict) and skill_obj.get("instructions") is not None:
        _add(
            MIME_MARKDOWN,
            "skill",
            title or str(skill_obj.get("name") or "Skill Instructions"),
            72,
            {
                "markdown": str(skill_obj.get("instructions") or ""),
                "name": skill_obj.get("name"),
                "source": skill_obj.get("source"),
                "description": skill_obj.get("description"),
            },
        )

    receipt_export = artifact.get("receipt_export")
    if isinstance(receipt_export, str) and receipt_export.strip():
        if receipt_export.lstrip().startswith("<"):
            _add(
                MIME_HTML_SANDBOX,
                "receipt_badge",
                title or f"Receipt {artifact.get('receipt_id') or ''}".strip(),
                _SANDBOX_FALLBACK_PRIORITY,
                {"html": receipt_export, "receipt_id": artifact.get("receipt_id"), "receipt_valid": artifact.get("receipt_valid")},
            )
        else:
            _add(
                MIME_JSON,
                "receipt",
                title or f"Receipt {artifact.get('receipt_id') or ''}".strip(),
                65,
                {
                    "receipt_id": artifact.get("receipt_id"),
                    "receipt_valid": artifact.get("receipt_valid"),
                    "receipt_export": receipt_export,
                },
            )

    # 11. Desktop Automation Payloads (priority 70)
    desktop_data = {k: artifact[k] for k in _DESKTOP_ARTIFACT_KEYS if k in artifact and artifact[k] is not None}
    if desktop_data:
        _add(MIME_DESKTOP, "desktop", title or "Desktop Automation", 70, desktop_data)

    # 12. Structured Tool JSON Blocks (priority 65)
    for src_key, kind_name in _STRUCTURED_JSON_KEYS:
        val = artifact.get(src_key)
        if val is None:
            continue
        render_val = val
        if src_key == "mcp_result" and isinstance(val, dict):
            structured = val.get("structuredContent")
            if structured not in (None, {}, []):
                render_val = structured
            elif _extract_mcp_html_block(val) is not None:
                # A custom MCP App with no declarative result should stay usable;
                # do not outrank it with a duplicate raw protocol envelope.
                continue
        _add(
            MIME_JSON,
            kind_name,
            title or kind_name.replace("_", " ").title(),
            65,
            _sanitize_json_payload(src_key, render_val),
        )

    if isinstance(artifact.get("report"), dict):
        _add(
            MIME_JSON,
            "report",
            title or str(artifact["report"].get("title") or "Governed Report"),
            65,
            {"report_url": artifact.get("report_url"), "report": artifact["report"]},
        )

    if artifact.get("dataset_updated") and artifact.get("dataset_id") and not bundle:
        _add(
            MIME_JSON,
            "dataset_updated",
            title or str(artifact.get("dataset_name") or "Dataset Switched"),
            65,
            {
                "dataset_updated": True,
                "dataset_id": artifact.get("dataset_id"),
                "dataset_name": artifact.get("dataset_name"),
            },
        )

    # 13. Static PNG Image fallback (priority 40)
    if isinstance(plot_img, str) and plot_img.strip():
        _add(MIME_PNG, "png", title or "Chart Image", 40, {"image_base64": plot_img.strip()})

    bundle.sort(key=lambda item: (-int(item["priority"]), str(item["mime"])))
    return bundle
