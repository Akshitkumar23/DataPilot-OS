"""
DataPilot OS — Autonomous DataPilot Copilot ReAct Agent.
Supports multi-turn native Qwen tool calling over Ollama /api/chat (streaming & buffered),
PII-sanitized context/messages, full CopilotToolCatalog schemas,
self-correcting SQL/argument repair bounded by RepairBudgetManager, and strict Plan/Act gating.
"""
from __future__ import annotations

import concurrent.futures
import base64
import hashlib
import json
import logging
import ntpath
import os
import queue
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Tuple

import pandas as pd

from backend.agent.copilot_tools import (
    CopilotToolCatalog,
    CopilotToolContext,
    CopilotToolSpec,
    build_ollama_tool_schemas,
    compact_observation_json,
    copilot_tool_catalog,
    is_destructive_tool_call,
    is_mutating_tool_call,
    validate_and_execute_copilot_tool,
)
from backend.agent.skills_loader import skill_registry
from backend.agent.subagent_runner import resolve_model_execution_profile
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.execution_context import classify_tool_approval
from backend.core.execution_trace import (
    get_trace_request_id,
    resolve_origin,
    sanitize_for_trace,
    trace_event,
    trace_scope,
)
from backend.ds_engine.repair_budget import RepairBudgetManager
from backend.intelligence.ollama_service import OllamaRequest, OllamaService, ollama_service

logger = logging.getLogger(__name__)

_APPROVAL_PROPOSALS: "OrderedDict[tuple[str, str], List[Dict[str, Any]]]" = OrderedDict()
_APPROVAL_PROPOSALS_LOCK = threading.Lock()
_APPROVAL_PROPOSALS_MAX = 256


def _approval_proposal_digest(calls: List[Dict[str, Any]]) -> str:
    canonical = json.dumps(calls, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _remember_approval_proposal(task_id: str, calls: List[Dict[str, Any]]) -> None:
    """Keep the exact server proposal; client-provided approval flags are never authority."""
    stored = json.loads(json.dumps(calls, ensure_ascii=False, default=str))
    key = (str(task_id), _approval_proposal_digest(stored))
    with _APPROVAL_PROPOSALS_LOCK:
        _APPROVAL_PROPOSALS[key] = stored
        _APPROVAL_PROPOSALS.move_to_end(key)
        while len(_APPROVAL_PROPOSALS) > _APPROVAL_PROPOSALS_MAX:
            _APPROVAL_PROPOSALS.popitem(last=False)


def _consume_approval_proposal(task_id: str, calls: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    key = (str(task_id), _approval_proposal_digest(calls))
    with _APPROVAL_PROPOSALS_LOCK:
        stored = _APPROVAL_PROPOSALS.pop(key, None)
    return stored

MAX_AGENT_TURNS = 8
MAX_ACTIVE_TOOLS = 10
_MAX_WORKSPACE_RULES_CHARS = 1200
_MAX_COMPACT_CONTEXT_CHARS = 24000

_AUTO_EDIT_APPROVAL_TOOLS = {
    "execute_command",
    "manage_background_task",
    "invoke_subagent",
    "manage_subagents",
    "mcp_tool",
    "restart_backend",
    "capture_desktop_window",
    "interact_desktop_element",
    "interact_desktop_pointer",
}


def _policy_requires_approval(tool_name: str, arguments: Dict[str, Any], *, mutating: bool) -> bool:
    """Apply the user-selected access level before any consequential tool runs."""
    policy = workspace_registry.get_policy()
    return classify_tool_approval(
        policy,
        tool_name,
        arguments,
        "mutating" if mutating else "read_only",
        destructive=is_destructive_tool_call(tool_name),
        expanded_scope=workspace_registry.get_expanded_filesystem_scope(),
    ).requires_approval


def _sanitize_for_llm(text: str) -> str:
    if not text:
        return ""
    try:
        from backend.governance.pii_sanitizer import pii_vault
        sanitized, _ = pii_vault.tokenize_text(str(text), field="copilot_chat")
        return sanitized
    except Exception:
        return str(text)


def _build_passive_context_summary(
    df: Optional[pd.DataFrame],
    dataset_id: Optional[str],
    dataset_name: Optional[str],
    workspace_path: Optional[str],
    mode: str,
    model_profile: Optional[Dict[str, Any]] = None,
) -> str:
    lines: List[str] = [
        f"Current Date/Time: {datetime.now().strftime('%A, %d %B %Y, %I:%M %p')} (local system clock).",
        f"Execution Mode: {mode.upper()} ("
        + ("read-only tools execute immediately; mutating/write/training/command tools require user approval before execution"
           if mode == "plan"
           else "read-only and authorized mutating tools execute directly")
        + ")."
    ]
    access_policy = workspace_registry.get_policy()
    if access_policy == AgentPolicy.REVIEW:
        access_text = "Ask for approval: file, system, data, external, and mutating tool actions require confirmation."
    elif access_policy == AgentPolicy.AUTO_EDIT:
        access_text = "Approve for me: ordinary file edits run directly; unsafe commands, external actions, overwrites, and destructive actions require confirmation."
    else:
        access_text = "Full access: authorized local filesystem actions run autonomously; destructive and reduced-isolation safety confirmations still apply."
    lines.append(f"Access Level: {access_text}")

    try:
        from backend.core.dataset_registry import dataset_registry
        entries = dataset_registry.list_all()
        if entries:
            ds_brief = [
                f"{e.name} (id={e.dataset_id}, rows={e.row_count}, cols={e.column_count}"
                + (", ACTIVE" if e.dataset_id == dataset_id else "")
                + ")"
                for e in entries[:8]
            ]
            lines.append("Connected Datasets: " + "; ".join(ds_brief))
    except Exception:
        pass

    if isinstance(df, pd.DataFrame):
        n_rows, n_cols = df.shape
        lines.append(
            f"Active Dataset (DuckDB table 'active_dataset'): name='{dataset_name or 'active_dataset'}', "
            f"dataset_id='{dataset_id or 'active_dataset'}', rows={n_rows}, columns={n_cols}."
        )
        col_summaries: List[str] = []
        for col in list(df.columns)[:40]:
            s = df[col]
            null_pct = round(float(s.isna().mean() * 100.0), 1) if n_rows > 0 else 0.0
            col_summaries.append(f"{col} ({s.dtype}, null={null_pct}%)")
        if len(df.columns) > 40:
            col_summaries.append(f"... +{len(df.columns) - 40} more columns")
        lines.append("Active Columns: " + ", ".join(col_summaries))
    else:
        lines.append("Active Dataset: None currently loaded.")

    try:
        home_dir = Path.home()
    except Exception:
        home_dir = Path(os.path.expanduser("~"))
    std_folders_present: List[str] = []
    for folder_name in ("Desktop", "Documents", "Downloads"):
        try:
            candidate = home_dir / folder_name
            if candidate.is_dir():
                std_folders_present.append(f"{folder_name}={candidate}")
        except OSError:
            continue

    lines.append(f"OS Platform: {sys.platform} ({os.name}) | User Home: {home_dir}")
    lines.append(
        "Standard User Folders Present: "
        + (", ".join(std_folders_present) if std_folders_present else "None")
    )
    if workspace_path:
        lines.append(f"Authorized Workspace Root: {workspace_path}")
    else:
        lines.append("Authorized Workspace Root: None.")
    try:
        auth_roots = [
            str(r) for r in (workspace_registry.get_authorized_workspaces() or []) if str(r or "").strip()
        ]
        full_access_on = bool(workspace_registry.get_full_access())
    except Exception:
        auth_roots = []
        full_access_on = False
    scope_label = "Full Access ON" if full_access_on else "Scoped"
    roots_preview = ", ".join(auth_roots[:12]) if auth_roots else "None"
    extra_roots = f" ... (+{len(auth_roots) - 12} more)" if len(auth_roots) > 12 else ""
    lines.append(
        f"Access Scope: {scope_label} | Authorized Volumes / Roots ({len(auth_roots)}): {roots_preview}{extra_roots}"
    )
    lines.append(
        f"Full Access Scope: {'ON' if full_access_on else 'OFF'}"
        + (f" | Authorized Roots / Mounted Drives: {roots_preview}{extra_roots}" if auth_roots else "")
    )
    prof = model_profile if isinstance(model_profile, dict) else {}
    tier = str(prof.get("tier") or "compact").strip() or "compact"
    budget = int(prof.get("max_active_tools") or (8 if tier == "compact" else MAX_ACTIVE_TOOLS))
    lines.append(f"Model Execution Tier: {tier} (active_tool_budget={budget})")

    return "\n".join(lines)


_FOLD_FILE_PATH_RE = re.compile(
    r"[A-Za-z]:[\\/][^\s\"'<>|`]+|"
    r"(?:(?<=^)|(?<=[\s\"'(]))(?:\.{0,2}/|~/|(?:[\w.-]+/)+)[\w.-]+\.[A-Za-z0-9]{1,10}\b|"
    r"\b[\w.-]+\.(?:csv|tsv|xlsx|xls|parquet|json|jsonl|py|js|jsx|ts|tsx|md|txt|sql|log|yaml|yml|real|pdf|png|svg|html)\b",
    re.IGNORECASE,
)
_FOLD_DATASET_FILE_RE = re.compile(r"\b[\w.-]+\.(?:csv|tsv|xlsx|xls|parquet|json|jsonl)\b", re.IGNORECASE)
_FOLD_BACKTICK_OR_PIN_COL_RE = re.compile(r"(?:`([A-Za-z_][A-Za-z0-9_ ]{0,60})`|@([A-Za-z_][A-Za-z0-9_]{0,60}))")
_FOLD_METRIC_OR_DECISION_RE = re.compile(
    r"(?:\b(?:mean|median|std|min|max|avg|average|sum|count|total|rows?|columns?|nulls?|missing|"
    r"p[- ]?value|r2|r\^2|rmse|mae|auc|f1|accuracy|precision|recall|correlation|corr|"
    r"decided|decision|approved|confirmed|verified|selected|chose|chosen|switched|"
    r"imputed|dropped|filtered|cleaned|created|wrote|saved|generated|plotted)\b|"
    r"\b\d+(?:\.\d+)?\s*%|\b[a-zA-Z_]+\s*=\s*-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_FOLD_CHART_OR_ARTIFACT_RE = re.compile(
    r"\b(?:chart|plot|graph|histogram|heatmap|scatter|boxplot|bar\s+chart|line\s+chart|"
    r"plotly|artifact|report|receipt|dashboard)\b",
    re.IGNORECASE,
)


def _append_unique_fact(bucket: List[str], value: Any, *, limit: int = 24, max_chars: int = 360) -> None:
    if value is None:
        return
    clean = re.sub(r"\s+", " ", str(value)).strip()
    if not clean:
        return
    if len(clean) > max_chars:
        clean = clean[: max(1, max_chars - 3)].rstrip() + "..."
    if clean not in bucket and len(bucket) < limit:
        bucket.append(clean)


def _extract_structured_facts(
    *,
    turns: Optional[List[Dict[str, Any]]] = None,
    exec_context: Optional[Dict[str, Any]] = None,
    pinned_refs: Optional[List[Dict[str, Any]]] = None,
    executed_tool_logs: Optional[List[Dict[str, Any]]] = None,
    collected_artifacts: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    file_paths: List[str] = []
    datasets: List[str] = []
    columns: List[str] = []
    charts_and_artifacts: List[str] = []
    metrics_and_decisions: List[str] = []

    ctx_dict = exec_context if isinstance(exec_context, dict) else {}
    if ctx_dict.get("dataset_name"):
        _append_unique_fact(datasets, _sanitize_for_llm(str(ctx_dict["dataset_name"])))
    if ctx_dict.get("dataset_id"):
        _append_unique_fact(datasets, _sanitize_for_llm(str(ctx_dict["dataset_id"])))
    df_obj = ctx_dict.get("df")
    if isinstance(df_obj, pd.DataFrame):
        for col in list(df_obj.columns)[:40]:
            _append_unique_fact(columns, _sanitize_for_llm(str(col)), limit=40)

    for ref in (pinned_refs or []):
        if not isinstance(ref, dict):
            continue
        for k in ("path", "file_path"):
            if ref.get(k):
                _append_unique_fact(file_paths, _sanitize_for_llm(str(ref[k])))
        for k in ("dataset_name", "dataset_id"):
            if ref.get(k):
                _append_unique_fact(datasets, _sanitize_for_llm(str(ref[k])))
        for k in ("column_id", "display_name"):
            if ref.get(k):
                _append_unique_fact(columns, _sanitize_for_llm(str(ref[k])), limit=40)

    for art in (collected_artifacts or []):
        if not isinstance(art, dict):
            continue
        title = art.get("title")
        art_type = art.get("chart_type") or art.get("type")
        art_path = art.get("path") or art.get("file_path")
        if art_path:
            _append_unique_fact(file_paths, _sanitize_for_llm(str(art_path)))
        plotly_spec = art.get("plotly_spec")
        if not title and isinstance(plotly_spec, dict):
            layout = plotly_spec.get("layout") if isinstance(plotly_spec.get("layout"), dict) else {}
            title_obj = layout.get("title")
            title = title_obj.get("text") if isinstance(title_obj, dict) else title_obj
        label_parts = [str(p).strip() for p in (title, art_type, art_path) if p]
        if label_parts:
            _append_unique_fact(charts_and_artifacts, _sanitize_for_llm(" | ".join(label_parts)))

    for log_entry in (executed_tool_logs or []):
        if not isinstance(log_entry, dict):
            continue
        t_name = str(log_entry.get("tool") or "").strip()
        args = log_entry.get("arguments") if isinstance(log_entry.get("arguments"), dict) else {}
        obs = log_entry.get("observation") if isinstance(log_entry.get("observation"), dict) else {}
        ok_val = log_entry.get("ok")

        for container in (args, obs):
            for k in ("path", "file_path", "output_path", "target_path"):
                if container.get(k):
                    _append_unique_fact(file_paths, _sanitize_for_llm(str(container[k])))
            for k in ("dataset_name", "dataset_id"):
                if container.get(k):
                    _append_unique_fact(datasets, _sanitize_for_llm(str(container[k])))
            for k in ("column", "metric", "target", "x", "y", "hue", "date_col"):
                if isinstance(container.get(k), str) and container.get(k):
                    _append_unique_fact(columns, _sanitize_for_llm(container[k]), limit=40)
            for k in ("columns", "group_by"):
                vals = container.get(k)
                if isinstance(vals, list):
                    for col_item in vals[:20]:
                        if isinstance(col_item, str) and col_item:
                            _append_unique_fact(columns, _sanitize_for_llm(col_item), limit=40)
                        elif isinstance(col_item, dict) and col_item.get("name"):
                            _append_unique_fact(columns, _sanitize_for_llm(str(col_item["name"])), limit=40)

        if obs:
            metric_bits: List[str] = []
            if t_name:
                metric_bits.append(f"{t_name}(ok={ok_val})")
            if obs.get("row_count") is not None:
                metric_bits.append(f"rows={obs['row_count']}")
            if obs.get("column_count") is not None:
                metric_bits.append(f"cols={obs['column_count']}")
            for mk in ("mean", "median", "std", "min", "max", "p_value", "r2", "accuracy", "f1", "rmse", "auc", "correlation", "null_count", "rows_dropped"):
                if obs.get(mk) is not None:
                    metric_bits.append(f"{mk}={obs[mk]}")
            summary_txt = obs.get("summary") or obs.get("finding") or obs.get("error")
            if summary_txt:
                metric_bits.append(_sanitize_for_llm(str(summary_txt)))
            if metric_bits:
                _append_unique_fact(metrics_and_decisions, ": ".join(metric_bits[:2]) + (f" — {'; '.join(metric_bits[2:])}" if len(metric_bits) > 2 else ""), max_chars=420)

    for turn in (turns or []):
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or "").strip().lower()
        raw_content = str(turn.get("content") or "").strip()
        if not raw_content:
            continue
        sanitized = _sanitize_for_llm(raw_content)

        for match in _FOLD_FILE_PATH_RE.findall(sanitized):
            cleaned_path = match.rstrip(".,;:)]}\"'")
            if cleaned_path:
                _append_unique_fact(file_paths, cleaned_path)
        for ds_match in _FOLD_DATASET_FILE_RE.findall(sanitized):
            _append_unique_fact(datasets, ds_match)
        for g1, g2 in _FOLD_BACKTICK_OR_PIN_COL_RE.findall(sanitized):
            col_tok = (g1 or g2).strip()
            if col_tok:
                _append_unique_fact(columns, col_tok, limit=40)

        sentences = re.split(r"(?<=[.!?])\s+|\n+", sanitized)
        for sent in sentences:
            s_clean = sent.strip()
            if not s_clean:
                continue
            if _FOLD_CHART_OR_ARTIFACT_RE.search(s_clean):
                _append_unique_fact(charts_and_artifacts, f"[{role}] {s_clean}" if role else s_clean, max_chars=360)
            if _FOLD_METRIC_OR_DECISION_RE.search(s_clean):
                _append_unique_fact(metrics_and_decisions, f"[{role}] {s_clean}" if role else s_clean, max_chars=420)

    return {
        "file_paths": file_paths,
        "datasets": datasets,
        "columns": columns,
        "charts_and_artifacts": charts_and_artifacts,
        "verified_metrics_and_decisions": metrics_and_decisions,
    }


def _fold_structured_history(
    *,
    objective: str,
    exec_context: Dict[str, Any],
    pinned_refs: List[Dict[str, Any]],
    executed_tool_logs: List[Dict[str, Any]],
    collected_artifacts: List[Dict[str, Any]],
    history: Optional[List[Dict[str, Any]]],
    keep_turns: int = 4,
) -> List[Dict[str, Any]]:
    """
    Fold older conversational turns into a structured working-memory block while
    preserving the objective, active dataset/schema, pinned references, file paths,
    dataset/column names, charts/artifacts, verified metrics/decisions, and the most
    recent `keep_turns` turns verbatim.
    """
    keep = max(1, int(keep_turns or 4))
    if not isinstance(history, list) or len(history) <= keep:
        out: List[Dict[str, Any]] = []
        if isinstance(history, list):
            for turn in history:
                if isinstance(turn, dict):
                    role = str(turn.get("role", "")).strip().lower()
                    if role in ("user", "assistant") and turn.get("content"):
                        out.append({"role": role, "content": _sanitize_for_llm(str(turn["content"]))})
        return out

    older = history[:-keep]
    recent = history[-keep:]
    facts = _extract_structured_facts(
        turns=older,
        exec_context=exec_context,
        pinned_refs=pinned_refs,
        executed_tool_logs=executed_tool_logs,
        collected_artifacts=collected_artifacts,
    )
    summary_obj = {
        "current_objective": _sanitize_for_llm(objective)[:400],
        "active_dataset_id": exec_context.get("dataset_id"),
        "active_dataset_name": exec_context.get("dataset_name"),
        "pinned_references": [r.get("display_name") or r.get("column_id") for r in pinned_refs if isinstance(r, dict)],
        "prior_turns_count": len(older),
        "file_paths": facts["file_paths"],
        "datasets": facts["datasets"],
        "columns": facts["columns"],
        "charts_and_artifacts": facts["charts_and_artifacts"],
        "verified_metrics_and_decisions": facts["verified_metrics_and_decisions"],
        "completed_steps": [
            {
                "tool": t.get("tool"),
                "ok": t.get("ok"),
                "summary": _sanitize_for_llm(str((t.get("observation") or {}).get("summary") or ""))[:300],
            }
            for t in executed_tool_logs[-8:]
            if isinstance(t, dict)
        ],
        "artifacts": [a.get("title") or a.get("type") for a in collected_artifacts[-8:] if isinstance(a, dict)],
    }
    folded: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "STRUCTURED WORKING MEMORY (folded prior context):\n"
                "<CONTEXT_SUMMARY>\n"
                f"{json.dumps(summary_obj, ensure_ascii=False, default=str)}\n"
                "</CONTEXT_SUMMARY>"
            ),
        }
    ]
    for turn in recent:
        if isinstance(turn, dict):
            role = str(turn.get("role", "")).strip().lower()
            if role in ("user", "assistant") and turn.get("content"):
                folded.append({"role": role, "content": _sanitize_for_llm(str(turn["content"]))})
    return folded


_MD_IMAGE_TAG_RE = re.compile(r"([ \t]*)!\[([^\]\r\n]*)\]\(([^)\r\n]*)\)([ \t]*)")


def _strip_placeholder_markdown_images(text: Optional[str]) -> str:
    """Remove markdown image tags whose target is a non-URL placeholder (e.g. `plot_url`)."""
    if not text:
        return ""
    raw = str(text)

    def _replace(match: re.Match[str]) -> str:
        inner = (match.group(3) or "").strip()
        target = inner.split()[0] if inner else ""
        if target.startswith("<") and target.endswith(">"):
            target = target[1:-1].strip()
        lower_target = target.lower()
        if lower_target.startswith(("http://", "https://", "data:image/", "/")):
            return match.group(0)
        return " " if (match.group(1) and match.group(4)) else ""

    cleaned = _MD_IMAGE_TAG_RE.sub(_replace, raw)
    if cleaned == raw:
        return raw
    cleaned = re.sub(r"(?m)^[ \t]+(?=\r?$)", "", cleaned)
    cleaned = re.sub(r"(?:\r?\n){3,}", "\n\n", cleaned)
    return cleaned.strip()


def _load_workspace_rules(
    workspace_path: Optional[str] = None,
    context_summary: str = "",
    max_chars: int = _MAX_WORKSPACE_RULES_CHARS,
) -> str:
    """Load AGENTS.md / .datapilot/rules.md from the active workspace, capped for compact models."""
    target_root: Optional[Path] = None
    if isinstance(workspace_path, str) and workspace_path.strip():
        target_root = Path(workspace_path.strip())
    elif "Authorized Workspace Root:" in context_summary:
        match = re.search(r"Authorized Workspace Root:\s*(.+)", context_summary)
        if match:
            raw_root = match.group(1).strip().rstrip(".")
            if raw_root and raw_root.lower() != "none":
                target_root = Path(raw_root)
            else:
                return ""
    else:
        target_root = Path.cwd()

    if target_root is None:
        return ""

    try:
        resolved_root = target_root.resolve()
    except OSError:
        return ""
    if not resolved_root.is_dir():
        return ""

    sections: List[str] = []
    remaining = max(0, int(max_chars))
    for rel_parts, label in (((".datapilot", "rules.md"), ".datapilot/rules.md"), (("AGENTS.md",), "AGENTS.md")):
        if remaining <= 40:
            break
        candidate = resolved_root.joinpath(*rel_parts)
        if not candidate.is_file():
            continue
        try:
            resolved_file = candidate.resolve()
            if not resolved_file.is_relative_to(resolved_root):
                logger.warning("[copilot] skipped non-contained workspace rules file '%s'", candidate)
                continue
            raw_text = resolved_file.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning("[copilot] failed reading workspace rules '%s': %s", candidate, exc)
            continue

        compact = re.sub(r"\r\n?", "\n", raw_text).strip()
        compact = re.sub(r"\n{3,}", "\n\n", compact)
        if not compact:
            continue
        header = f"[{label}]\n"
        budget = remaining - len(header)
        if budget <= 20:
            break
        if len(compact) > budget:
            compact = compact[: max(1, budget - 3)].rstrip() + "..."
        block = header + compact
        sections.append(block)
        remaining -= len(block) + 2

    combined = "\n\n".join(sections).strip()
    if len(combined) > max_chars:
        combined = combined[: max(1, max_chars - 3)].rstrip() + "..."
    return combined


def _build_system_prompt(
    context_summary: str,
    language_directive: Optional[str] = None,
    skills_catalog: Optional[str] = None,
    workspace_path: Optional[str] = None,
    workspace_rules: Optional[str] = None,
) -> str:
    lang_rule = language_directive or "Reply in the exact same language and script as the user's latest message (for example English, Hindi in Devanagari, or Hinglish in Roman/Latin script). Keep column/tool names exact."
    if skills_catalog is None:
        try:
            skills_catalog = skill_registry.format_prompt_catalog()
        except Exception as exc:
            logger.warning("[copilot] failed loading skills prompt catalog: %s", exc)
            skills_catalog = ""
    if workspace_rules is None:
        workspace_rules = _load_workspace_rules(workspace_path=workspace_path, context_summary=context_summary)
    elif len(workspace_rules) > _MAX_WORKSPACE_RULES_CHARS:
        workspace_rules = workspace_rules[: _MAX_WORKSPACE_RULES_CHARS - 3].rstrip() + "..."

    rules_section = f"\n\nWorkspace Rules:\n{workspace_rules.strip()}" if workspace_rules and workspace_rules.strip() else ""
    skills_section = f"\n\n{skills_catalog.strip()}" if skills_catalog and skills_catalog.strip() else ""
    return (
        "You are DataPilot Copilot, a precise data science and software engineering assistant in DataPilot OS.\n"
        "Core Rules:\n"
        "1. Style: Be succinct, factual, and data-centric. Lead with verified numbers, columns, file paths, and actions. Avoid chatty filler or over-documenting prose.\n"
        "2. Grounding: Never fabricate filenames, paths, numbers, row counts, columns, statistics, p-values, or file contents — cite only filenames, paths, numbers, and exact values actually observed in context or tool outputs.\n"
        "3. Tools & Paths: Call tools whenever datasets, SQL, stats/ML, calculations, system/laptop info, documents, or workspace files are involved. Call `read_file` for text files (`.real`, `.log`, `.txt`, `.md`, `.py`, `.json`), `read_document` for `.pdf`/`.xlsx`/`.parquet`, `get_system_info` for laptop RAM/disk/CPU/OS/folders, `join_datasets` to merge connected datasets, `export_dataset` to save the active dataset to `.csv`/`.xlsx`/`.parquet`/`.json`, and `run_python` for ANY math, finance (NPV/IRR/EMI/CAGR), date math, or custom calculation instead of computing in your head.\n"
        "4. Analytical Tools & Charts: Prefer `aggregate_or_group`, `pivot_table`, `filter_and_sort`, `run_statistical_analysis`, `train_automl`, `predict_with_model`, `forecast_timeseries`, and `clean_nulls` over raw `query_sql` when applicable (`run_python` also has read-only `df`, `pd`, `np`, `math`, `statistics`). Use `generate_chart` for `bar`, `line`, `scatter`, `histogram`, `box`, `heatmap`, or `pie` charts (or set `chart_type=\"line\"`/`\"bar\"` in `aggregate_or_group`). Never output fake markdown links like `![...](plot_url)` — tool charts render automatically.\n"
        "5. DuckDB SQL (`query_sql`): Query `active_dataset` with exact Active Columns; double-quote column names with spaces or symbols (e.g. \"Rented Bike Count\"); never use backticks (`); use `STRFTIME(col, fmt)` / `STRPTIME(col, fmt)` / `DATE_TRUNC` (column first, format second — never `DATE_FORMAT`).\n"
        "6. Error Recovery: Read tool error observations and fix arguments on the next call; never repeat identical failing calls.\n"
        "7. Workflow & Tool Discovery: Use `manage_steps` (`pending`, `in_progress`, `done`, `skipped`, `failed`) for multi-step tasks and update every step before concluding. Only core tools are preloaded to save context; when you need specialized tools (ML/AutoML, statistics, missingness/cleaning, time-series forecasting, pivot/filter, join/export, PII audit, file delete/move, git, web/MCP), call `discover_tools` first to load their schemas. Use `load_skill` for skills, `invoke_subagent` for parallel tasks, and `ask_user_clarification` when truly ambiguous.\n"
        "8. ACT Verification: After any mutating tool (`clean_nulls`, `transform_features`, `create_file`, `apply_file_patch`, `execute_command`, or imputing `diagnose_missingness`), verify state with a read/test tool (`profile_dataset`, `query_sql`, `run_statistical_analysis`, `read_file`, `get_diff`, or `execute_command`) before finalizing.\n"
        f"9. Language: Match the user's language and script (English, Hindi, or Hinglish). {lang_rule}\n"
        "10. Date/Time: For questions about today's date, day, or current time, answer directly from the "
        "'Current Date/Time' line in the Current Environment Context. Never call dataset tools for calendar questions.\n"
        "11. Full Control & Environment Discovery: Volumes and roots vary by computer (1 root on POSIX, or 2, 4, or "
        "more drives on Windows) — read `Authorized Volumes / Roots` and `Standard User Folders Present` directly "
        "from Current Environment Context instead of guessing paths. Use `delete_file` only for a clear "
        "user-requested deletion (it pauses for explicit approval), `move_file` for renames/moves, and "
        "`restart_backend` after editing DataPilot's own Python backend so the change takes effect (the desktop "
        "supervisor relaunches it). When the user names a standard folder such as Desktop, Documents, or Downloads, "
        "use its resolved path from `Standard User Folders Present` or pass that exact folder name; do not substitute "
        "the workspace root. On Windows, drive shorthand like `<letter>\\<folder>`, `<letter>/<folder>`, or "
        "`<letter> drive` resolves to `<LETTER>:\\<folder>`. When the user asks to find or list only matching files "
        "(by name, keyword, or extension), call `search_files` with a glob `pattern` (like `*keyword*` or `*.ext`) or "
        "return ONLY matching entries — never dump unrelated files. Use `list_directory`, `search_files`, `get_system_info`, "
        "and `read_file` to verify paths and recover automatically from `PATH_NOT_FOUND` (`suggested_paths`) or "
        "`COLUMN_NOT_FOUND` / SQL (`similar_columns`, `available_columns`, `hint`) errors.\n"
        "12. Questions vs. Actions: If the user is only asking whether you can perform an action (rather than instructing you to do it), answer in plain text and NEVER call mutating tools (`create_file`, `edit_file`, `apply_file_patch`, `delete_file`, `move_file`, `execute_command`)."
        f"{rules_section}"
        f"{skills_section}\n\n"
        f"Current Environment Context:\n{context_summary}"
    )


def _parse_tool_args(raw_args: Any) -> Dict[str, Any]:
    """Parse tool-call arguments without silently swallowing malformed JSON strings."""
    return OllamaService.parse_tool_arguments(raw_args)


def _build_json_parse_error_observation(fn_name: str, fn_args: Dict[str, Any]) -> Dict[str, Any]:
    parse_err = str(fn_args.get("__parse_error__") or "Invalid JSON")
    raw_args = str(fn_args.get("__raw_args__") or "")
    return {
        "ok": False,
        "error_code": "JSON_PARSE_ERROR",
        "error": (
            f"Tool arguments for '{fn_name}' failed JSON parsing ({parse_err}). "
            "Fix the JSON syntax: use double-quoted keys/strings, escape internal quotes and newlines, "
            "remove trailing commas, and retry with a valid JSON object."
        ),
        "parse_error": parse_err,
        "raw_arguments_preview": raw_args[:300],
    }


def _normalize_tool_error(obs: Dict[str, Any]) -> str:
    err_code = str(obs.get("error_code") or "").strip().upper()
    err_msg = str(obs.get("error") or err_code or "tool error").strip().lower()
    err_msg = re.sub(r"0x[0-9a-f]+", "<hex>", err_msg)
    err_msg = re.sub(r"\bline \d+(?:, column \d+)?", "line <n>", err_msg)
    err_msg = re.sub(r"\s+", " ", err_msg).strip()[:240]
    return f"{err_code}:{err_msg}" if err_code else err_msg


def _format_tool_output_preview(obs: Dict[str, Any], limit: int = 500) -> str:
    if not isinstance(obs, dict):
        return str(obs)[:limit]
    return compact_observation_json(obs, limit=limit)


def _summarize_compacted_messages(msgs: List[Dict[str, Any]], prior_lines: List[str]) -> str:
    lines: List[str] = list(prior_lines)
    tool_logs: List[Dict[str, Any]] = []
    text_turns: List[Dict[str, Any]] = []
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "").strip()
        if role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs:
                names = []
                for tc in tcs[:4]:
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    n = str(fn.get("name") or "").strip()
                    if n:
                        names.append(n)
                if names:
                    lines.append(f"- Called: {', '.join(names)}")
            elif content:
                text_turns.append({"role": role, "content": content})
                lines.append(f"- Assistant: {re.sub(r'\\s+', ' ', content)[:260]}")
        elif role == "tool":
            tname = str(msg.get("name") or "tool").strip()
            detail = ""
            try:
                parsed = json.loads(content) if content else {}
                if isinstance(parsed, dict):
                    tool_logs.append({"tool": tname, "ok": parsed.get("ok"), "observation": parsed})
                    ok = parsed.get("ok")
                    if ok is False:
                        err = parsed.get("error_code") or parsed.get("error") or "failed"
                        detail = f"ok=False ({str(err)[:180]})"
                    else:
                        parts = ["ok=True"]
                        if parsed.get("row_count") is not None:
                            parts.append(f"rows={parsed['row_count']}")
                        summary = parsed.get("summary") or parsed.get("finding") or ""
                        if summary:
                            parts.append(re.sub(r"\s+", " ", str(summary))[:240])
                        detail = ", ".join(parts)
            except Exception:
                detail = re.sub(r"\s+", " ", content)[:240]
            lines.append(f"- {tname}: {detail or content[:200]}")
        elif role in ("user", "system") and content:
            if not content.startswith("[Context Summary]"):
                text_turns.append({"role": role, "content": content})
                lines.append(f"- {role}: {re.sub(r'\\s+', ' ', content)[:260]}")

    facts = _extract_structured_facts(turns=text_turns, executed_tool_logs=tool_logs)
    fact_lines: List[str] = []
    if facts["file_paths"]:
        fact_lines.append(f"- File paths: {', '.join(facts['file_paths'][:10])}")
    if facts["columns"]:
        fact_lines.append(f"- Columns: {', '.join(facts['columns'][:16])}")
    if facts["charts_and_artifacts"]:
        fact_lines.append(f"- Artifacts: {'; '.join(facts['charts_and_artifacts'][:6])}")

    combined = lines[-14:] + [fl for fl in fact_lines if fl not in lines]
    body = "\n".join(combined)
    if len(body) > 2200:
        body = body[-2200:]
    return "[Context Summary]\n" + body


def _compact_messages_if_needed(
    messages: List[Dict[str, Any]],
    keep_recent_turns: int = 4,
    max_chars: int = _MAX_COMPACT_CONTEXT_CHARS,
) -> List[Dict[str, Any]]:
    """Compact older ReAct tool observations into a single [Context Summary] message to fit num_ctx."""
    if not isinstance(messages, list) or len(messages) <= 2:
        return list(messages or [])

    keep = max(1, int(keep_recent_turns or 4))
    start_idx = 0
    system_msg: Optional[Dict[str, Any]] = None
    if isinstance(messages[0], dict) and messages[0].get("role") == "system":
        system_msg = messages[0]
        start_idx = 1

    # Identify initial user goal preceding ReAct turns
    first_react_idx = len(messages)
    for i in range(start_idx, len(messages)):
        m = messages[i]
        if not isinstance(m, dict):
            continue
        if m.get("role") == "tool" or (m.get("role") == "assistant" and m.get("tool_calls")):
            first_react_idx = i
            break

    goal_idx: Optional[int] = None
    for i in range(start_idx, first_react_idx):
        if isinstance(messages[i], dict) and messages[i].get("role") == "user":
            goal_idx = i
    if goal_idx is None:
        for i in range(start_idx, len(messages)):
            if isinstance(messages[i], dict) and messages[i].get("role") == "user":
                goal_idx = i
                break

    prefix_msgs = messages[start_idx:goal_idx] if goal_idx is not None else []
    goal_msg = messages[goal_idx] if goal_idx is not None else None
    react_start = (goal_idx + 1) if goal_idx is not None else start_idx
    react_msgs = messages[react_start:]

    prior_summary_lines: List[str] = []
    turn_groups: List[List[Dict[str, Any]]] = []
    current_group: List[Dict[str, Any]] = []
    for msg in react_msgs:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "system" and str(msg.get("content") or "").startswith("[Context Summary]"):
            raw_lines = str(msg.get("content") or "").splitlines()[1:]
            prior_summary_lines.extend(l for l in raw_lines if l.strip())
            continue
        if msg.get("role") == "assistant":
            if current_group:
                turn_groups.append(current_group)
            current_group = [msg]
        else:
            current_group.append(msg)
    if current_group:
        turn_groups.append(current_group)

    total_chars = sum(len(json.dumps(m, ensure_ascii=False, default=str)) for m in messages)
    if len(turn_groups) <= keep and total_chars <= max_chars:
        return list(messages)
    if len(turn_groups) <= 1 and not prefix_msgs:
        return list(messages)

    keep_count = min(keep, len(turn_groups))
    if total_chars > max_chars and keep_count >= len(turn_groups) and len(turn_groups) > 1:
        keep_count = max(1, len(turn_groups) - 1)

    while keep_count > 1:
        recent_slice = [m for grp in turn_groups[-keep_count:] for m in grp]
        recent_chars = sum(len(json.dumps(m, ensure_ascii=False, default=str)) for m in recent_slice)
        head_chars = (
            (len(json.dumps(system_msg, ensure_ascii=False, default=str)) if system_msg else 0)
            + (len(json.dumps(goal_msg, ensure_ascii=False, default=str)) if goal_msg else 0)
            + 1800
        )
        if head_chars + recent_chars <= max_chars:
            break
        keep_count -= 1

    older_groups = turn_groups[:-keep_count] if keep_count < len(turn_groups) else []
    recent_groups = turn_groups[-keep_count:] if turn_groups else []
    older_msgs = list(prefix_msgs) + [m for grp in older_groups for m in grp]
    recent_msgs = [m for grp in recent_groups for m in grp]

    if not older_msgs and not prior_summary_lines:
        return list(messages)

    summary_text = _summarize_compacted_messages(older_msgs, prior_summary_lines)
    compacted: List[Dict[str, Any]] = []
    if system_msg is not None:
        compacted.append(system_msg)
    if goal_msg is not None:
        compacted.append(goal_msg)
    compacted.append({"role": "system", "content": summary_text})
    compacted.extend(recent_msgs)
    return compacted


def _drain_background_notifications() -> List[Dict[str, Any]]:
    try:
        from backend.agent.background_tasks import background_task_manager
        drain_fn = getattr(background_task_manager, "drain_notifications", None)
        if callable(drain_fn):
            notes = drain_fn()
            if isinstance(notes, (list, tuple)):
                return list(notes)
            if notes is not None:
                return [notes]
    except Exception as exc:
        logger.debug("[copilot] background notification drain skipped: %s", exc)
    return []


def _merge_artifacts(all_artifacts: List[Dict[str, Any]]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for item in all_artifacts:
        if not isinstance(item, dict):
            continue
        for k, v in item.items():
            if v is not None:
                merged[k] = v
    if all_artifacts:
        merged["history"] = [
            {k: v for k, v in item.items() if k != "updated_df"}
            for item in all_artifacts
        ]
    return merged


_VERIFY_TOOLS = frozenset({
    "profile_dataset",
    "query_sql",
    "pivot_table",
    "execute_command",
    "run_python",
    "run_statistical_analysis",
    "get_diff",
    "read_file",
    "read_document",
    "list_directory",
    "get_system_info",
})
_MUTATING_VERIFY_TARGETS = frozenset({
    "clean_nulls",
    "transform_features",
    "connect_dataset",
    "join_datasets",
    "export_dataset",
    "create_file",
    "create_directory",
    "apply_file_patch",
    "ws_edit_file",
    "move_file",
    "delete_file",
    "execute_command",
})
_NON_PARALLEL_TOOLS = frozenset({
    "ask_user_clarification",
    "switch_dataset",
    "connect_dataset",
    "invoke_subagent",
    "manage_steps",
})


class CopilotReActAgent:
    """Autonomous ReAct Copilot Agent powered by native tool calling."""

    MAX_TURNS = MAX_AGENT_TURNS

    def __init__(
        self,
        catalog: Optional[CopilotToolCatalog] = None,
        max_turns: Optional[int] = None,
        max_active_tools: Optional[int] = None,
    ) -> None:
        self.catalog = catalog or copilot_tool_catalog
        self._max_turns_override = max_turns
        self._max_active_tools_override = max_active_tools
        self.max_turns = max_turns if max_turns is not None else MAX_AGENT_TURNS
        self.max_active_tools = max_active_tools if max_active_tools is not None else MAX_ACTIVE_TOOLS

    def run_stream(
        self,
        query: str,
        ctx: Optional[CopilotToolContext] = None,
        *,
        df: Optional[pd.DataFrame] = None,
        dataset_id: Optional[str] = None,
        dataset_name: Optional[str] = None,
        mode: Literal["plan", "act"] = "act",
        model: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
        workspace_path: Optional[str] = None,
        source_authorization: Optional[str] = None,
        approved_tool_calls: Optional[List[Dict[str, Any]]] = None,
        task_id: Optional[str] = None,
        max_turns: Optional[int] = None,
        cancel_check: Optional[Any] = None,
        pause_check: Optional[Callable[[], bool]] = None,
        resume_checkpoint: Optional[Dict[str, Any]] = None,
        export_resume_state: bool = False,
        before_tool_dispatch: Optional[Callable[..., Dict[str, Any]]] = None,
        after_tool_dispatch: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> Iterator[Dict[str, Any]]:
        active_trace_id = get_trace_request_id(default="")
        if active_trace_id == "ephemeral":
            active_trace_id = ""
        clean_task_id = (
            (ctx.task_id if ctx and ctx.task_id else None)
            or task_id
            or active_trace_id
            or f"copilot_{uuid.uuid4().hex[:8]}"
        )
        it = self._run_stream_inner(
            query=query,
            ctx=ctx,
            df=df,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            mode=mode,
            model=model,
            history=history,
            workspace_path=workspace_path,
            source_authorization=source_authorization,
            approved_tool_calls=approved_tool_calls,
            task_id=clean_task_id,
            max_turns=max_turns,
            cancel_check=cancel_check,
            pause_check=pause_check,
            resume_checkpoint=resume_checkpoint,
            export_resume_state=export_resume_state,
            before_tool_dispatch=before_tool_dispatch,
            after_tool_dispatch=after_tool_dispatch,
        )
        try:
            while True:
                with trace_scope(clean_task_id):
                    ev = next(it)
                yield ev
        except StopIteration:
            return
        finally:
            with trace_scope(clean_task_id):
                it.close()

    def _run_stream_inner(
        self,
        query: str,
        ctx: Optional[CopilotToolContext] = None,
        *,
        df: Optional[pd.DataFrame] = None,
        dataset_id: Optional[str] = None,
        dataset_name: Optional[str] = None,
        mode: Literal["plan", "act"] = "act",
        model: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
        workspace_path: Optional[str] = None,
        source_authorization: Optional[str] = None,
        approved_tool_calls: Optional[List[Dict[str, Any]]] = None,
        task_id: Optional[str] = None,
        max_turns: Optional[int] = None,
        cancel_check: Optional[Any] = None,
        pause_check: Optional[Callable[[], bool]] = None,
        resume_checkpoint: Optional[Dict[str, Any]] = None,
        export_resume_state: bool = False,
        before_tool_dispatch: Optional[Callable[..., Dict[str, Any]]] = None,
        after_tool_dispatch: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> Iterator[Dict[str, Any]]:
        start_time = time.time()
        using_ctx_obj = ctx is not None

        raw_query_str = str(query or "")
        stripped_query = raw_query_str.lstrip()
        slash_plan_match = re.match(r"^/plan(?:\s+|$)", stripped_query, flags=re.IGNORECASE)
        effective_query = stripped_query[slash_plan_match.end():].strip() if slash_plan_match else raw_query_str

        raw_mode = ctx.mode if ctx is not None else mode
        clean_mode: Literal["plan", "act"] = (
            "plan"
            if (slash_plan_match or str(raw_mode or "act").strip().lower() == "plan")
            else "act"
        )
        clean_task_id = (ctx.task_id if ctx and ctx.task_id else None) or task_id or f"copilot_{uuid.uuid4().hex[:8]}"

        if approved_tool_calls:
            trusted_approved_calls = _consume_approval_proposal(clean_task_id, approved_tool_calls)
            if trusted_approved_calls is None:
                yield {
                    "type": "error",
                    "error_code": "APPROVAL_BINDING_MISMATCH",
                    "message": "Approved tool calls do not match an unused server proposal.",
                }
                return
            approved_tool_calls = trusted_approved_calls

        active_model = model or ollama_service.get_active_model() or ollama_service.DEFAULT_MODEL
        model_profile = resolve_model_execution_profile(active_model)
        turns_limit = max_turns or self._max_turns_override or int(model_profile.get("max_turns", self.max_turns))
        active_tools_budget = (
            self._max_active_tools_override
            if self._max_active_tools_override is not None
            else int(model_profile.get("max_active_tools", self.max_active_tools))
        )
        history_keep_turns = int(model_profile.get("history_keep_turns", 4))
        model_max_tokens = int(model_profile.get("max_tokens", 1536))

        active_ws = (ctx.workspace_root if ctx else None) or workspace_path
        if not active_ws:
            try:
                active_ws = workspace_registry.get_active_workspace()
            except Exception:
                active_ws = None

        subagent_event_queue: queue.SimpleQueue[Dict[str, Any]] = queue.SimpleQueue()
        cumulative_metrics: Dict[str, Any] = {
            "prompt_eval_count": 0,
            "eval_count": 0,
            "turns": 0,
            "model_used": active_model,
        }

        exec_context: Dict[str, Any] = {
            "task_id": clean_task_id,
            "user_query": effective_query,
            "df": ctx.df if ctx is not None else df,
            "dataset_id": ctx.dataset_id if ctx is not None else dataset_id,
            "dataset_name": (ctx.dataset_name if ctx and ctx.dataset_name else dataset_name) or "active_dataset",
            "workspace_path": active_ws,
            "source_authorization": ctx.source_authorization if ctx is not None else source_authorization,
            "act_approved": clean_mode == "act",
            "model": cumulative_metrics["model_used"],
            "cancel_check": cancel_check,
            "on_subagent_event": subagent_event_queue.put,
        }

        def _execute_tool_with_outcome(
            fn_name: str,
            fn_args: Dict[str, Any],
            call_id: str,
            *,
            effect_class: str,
            context: Dict[str, Any],
        ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            canonical_args_hash = hashlib.sha256(
                json.dumps(
                    {"tool": fn_name, "arguments": fn_args},
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    default=str,
                ).encode("utf-8")
            ).hexdigest()
            idempotency_key = f"{clean_task_id}:{call_id}:{canonical_args_hash}"
            record: Dict[str, Any] = {}
            if callable(before_tool_dispatch):
                record = before_tool_dispatch(
                    tool_call_id=str(call_id),
                    tool_name=fn_name,
                    arguments=fn_args,
                    effect_class=effect_class,
                    idempotency_key=idempotency_key,
                ) or {}
                if record.get("reused") and isinstance(record.get("result"), dict):
                    stored = record["result"]
                    return dict(stored.get("observation") or {}), dict(stored.get("artifacts") or {})
            tool_context = dict(context)
            tool_context.update({
                "run_id": clean_task_id,
                "tool_call_id": str(call_id),
                "canonical_args_hash": canonical_args_hash,
                "idempotency_key": idempotency_key,
            })
            observation, artifacts = validate_and_execute_copilot_tool(fn_name, fn_args, tool_context)
            if callable(after_tool_dispatch):
                after_tool_dispatch(
                    tool_call_id=str(call_id),
                    canonical_args_hash=canonical_args_hash,
                    observation=observation,
                    artifacts=artifacts,
                )
            return observation, artifacts

        yield {"type": "phase", "phase": "context", "mode": clean_mode}

        sanitized_query = _sanitize_for_llm(effective_query)
        context_summary = _build_passive_context_summary(
            df=exec_context.get("df"),
            dataset_id=exec_context.get("dataset_id"),
            dataset_name=exec_context.get("dataset_name"),
            workspace_path=active_ws,
            mode=clean_mode,
            model_profile={
                **model_profile,
                "max_active_tools": active_tools_budget,
            },
        )
        try:
            skills_catalog = skill_registry.format_prompt_catalog()
        except Exception as exc:
            logger.warning("[copilot] failed formatting skills catalog: %s", exc)
            skills_catalog = ""
        system_prompt = _build_system_prompt(
            context_summary,
            skills_catalog=skills_catalog,
            workspace_path=active_ws,
        )
        pinned_refs = getattr(ctx, "context_references", None) or []
        if pinned_refs:
            ref_lines = []
            for ref in pinned_refs[:12]:
                if not isinstance(ref, dict):
                    continue
                ref_type = ref.get("type", "reference")
                disp = ref.get("display_name") or ref.get("column_id") or ref.get("dataset_id") or ""
                extra = {k: v for k, v in ref.items() if k not in {"type", "display_name"} and v is not None}
                ref_lines.append(f"- [{ref_type}] {disp}: {json.dumps(extra, default=str)}")
            if ref_lines:
                system_prompt += (
                    "\n\nUSER-PINNED CONTEXT REFERENCES (ALWAYS use these exact identifiers; "
                    "NEVER guess or rename user-pinned columns/datasets/files/sheets):\n"
                    + "\n".join(ref_lines)
                )

        resume_state = dict(resume_checkpoint or {})
        restored_messages = resume_state.get("messages")
        if restored_messages is not None and not isinstance(restored_messages, list):
            raise ValueError("Resume checkpoint messages are invalid.")
        messages: List[Dict[str, Any]] = (
            [dict(item) for item in restored_messages if isinstance(item, dict)]
            if restored_messages is not None
            else [{"role": "system", "content": system_prompt}]
        )
        if restored_messages is None:
            messages.extend(_fold_structured_history(
                objective=sanitized_query,
                exec_context=exec_context,
                pinned_refs=pinned_refs,
                executed_tool_logs=[],
                collected_artifacts=[],
                history=history,
                keep_turns=history_keep_turns,
            ))
            messages.append({"role": "user", "content": sanitized_query})
        screen_capture_path = (ctx.screen_capture_path if ctx is not None else None) or resume_state.get("screen_capture_path")
        if screen_capture_path and ollama_service.model_supports_vision(active_model):
            image_bytes = Path(str(screen_capture_path)).read_bytes()
            if len(image_bytes) > 10 * 1024 * 1024:
                raise ValueError("Screen capture exceeds the multimodal message limit.")
            image_b64 = base64.b64encode(image_bytes).decode("ascii")
            for message in reversed(messages):
                if message.get("role") == "user":
                    message["images"] = [image_b64]
                    break

        discovered_tools: List[str] = [str(v) for v in resume_state.get("discovered_tools", []) if isinstance(v, str)]
        last_logged_tools: Optional[List[str]] = None

        def _refresh_tool_schemas() -> List[Dict[str, Any]]:
            nonlocal last_logged_tools
            has_dataset = isinstance(exec_context.get("df"), pd.DataFrame)
            has_workspace = bool(active_ws)
            if hasattr(self.catalog, "list_core_specs"):
                specs: List[CopilotToolSpec] = list(
                    self.catalog.list_core_specs(has_dataset=has_dataset, has_workspace=has_workspace)
                )
            else:
                raw_specs = (
                    self.catalog.all_specs()
                    if hasattr(self.catalog, "all_specs")
                    else self.catalog.list_specs()
                )
                specs = [
                    spec
                    for spec in raw_specs
                    if (not getattr(spec, "requires_dataset", False) or has_dataset)
                    and (not getattr(spec, "requires_workspace", False) or has_workspace)
                ]
            seen_names = {spec.name for spec in specs}
            for extra_name in discovered_tools:
                if extra_name not in seen_names and hasattr(self.catalog, "get"):
                    extra_spec = self.catalog.get(extra_name)
                    if (
                        extra_spec is not None
                        and (not getattr(extra_spec, "requires_dataset", False) or has_dataset)
                        and (not getattr(extra_spec, "requires_workspace", False) or has_workspace)
                    ):
                        specs.append(extra_spec)
                        seen_names.add(extra_name)
            schemas = build_ollama_tool_schemas(specs, compact=len(specs) > 16)
            tool_names = [
                str(s.get("function", {}).get("name") or "")
                for s in schemas
                if isinstance(s, dict)
            ]
            if last_logged_tools is None or tool_names != last_logged_tools:
                last_logged_tools = tool_names
                trace_event("agent.tools", selected_count=len(schemas), tools=tool_names)
            return schemas

        tool_schemas = _refresh_tool_schemas()

        executed_tool_logs: List[Dict[str, Any]] = [
            dict(item) for item in resume_state.get("executed_tool_logs", []) if isinstance(item, dict)
        ]
        collected_artifacts: List[Dict[str, Any]] = [
            dict(item) for item in resume_state.get("collected_artifacts", []) if isinstance(item, dict)
        ]
        start_turn = max(1, int(resume_state.get("next_turn", 1)))
        logger.info(
            "[copilot] run_start task_id=%s mode=%s model=%s tier=%s turns_limit=%d tool_budget=%d dataset=%s query=%r",
            clean_task_id,
            clean_mode,
            cumulative_metrics["model_used"],
            model_profile.get("tier"),
            turns_limit,
            active_tools_budget,
            exec_context.get("dataset_name"),
            sanitize_for_trace(sanitized_query, max_len=160),
        )
        repair_mgr = RepairBudgetManager(max_attempts=5)
        last_failed_call: Optional[Dict[str, Any]] = None
        last_failed_sig: Optional[Tuple[str, str]] = None
        consecutive_same_failures = 0
        total_failed_calls = 0
        last_prose_content = ""
        pending_verification = bool(resume_state.get("pending_verification", False))
        mutating_tools_pending: List[str] = [str(v) for v in resume_state.get("mutating_tools_pending", [])]
        verification_nudges = 0
        path_recovery_nudges = 0
        pending_path_recovery = False
        tool_recovery_nudges = 0
        pending_tool_recovery = False
        checklist_used = bool(resume_state.get("checklist_used", False))
        latest_checklist_steps: List[Dict[str, str]] = [
            dict(item) for item in resume_state.get("latest_checklist_steps", []) if isinstance(item, dict)
        ]

        def _drain_subagent_events() -> Iterator[Dict[str, Any]]:
            while True:
                try:
                    ev = subagent_event_queue.get_nowait()
                except queue.Empty:
                    break
                if isinstance(ev, dict):
                    sub_kind = ev.get("type") or ev.get("event") or "subagent_progress"
                    yield {
                        **ev,
                        "event": sub_kind,
                        "subagent_event": sub_kind,
                        "type": "subagent_event",
                    }

        def _handle_post_tool_state(fn_name: str, ok_flag: bool, obs: Dict[str, Any], artifacts: Any) -> None:
            nonlocal tool_schemas, checklist_used, latest_checklist_steps
            if not ok_flag:
                return
            if fn_name == "manage_steps":
                checklist_used = True
                steps_snapshot = (
                    (artifacts.get("steps_updated") if isinstance(artifacts, dict) else None)
                    or (obs.get("steps") if isinstance(obs, dict) else None)
                )
                if isinstance(steps_snapshot, list):
                    latest_checklist_steps = [dict(s) for s in steps_snapshot if isinstance(s, dict)]
                else:
                    try:
                        from backend.agent.task_checklist import task_checklist_manager
                        latest_checklist_steps = task_checklist_manager.get_steps(clean_task_id)
                    except Exception:
                        pass
            elif fn_name == "discover_tools":
                cand_tools: List[Any] = []
                if isinstance(artifacts, dict) and isinstance(artifacts.get("discovered_tools"), list):
                    cand_tools.extend(artifacts["discovered_tools"])
                if isinstance(obs, dict) and isinstance(obs.get("discovered_tools"), list):
                    cand_tools.extend(obs["discovered_tools"])
                added_tool = False
                for t_name in cand_tools:
                    if isinstance(t_name, str) and t_name and t_name not in discovered_tools:
                        discovered_tools.append(t_name)
                        added_tool = True
                if added_tool:
                    tool_schemas = _refresh_tool_schemas()
            elif fn_name in ("connect_dataset", "switch_dataset", "join_datasets"):
                tool_schemas = _refresh_tool_schemas()

        def _update_verification_state(fn_name: str, fn_args: Any, ok_flag: bool) -> None:
            nonlocal pending_verification
            if not ok_flag:
                return
            if pending_verification and fn_name in _VERIFY_TOOLS:
                pending_verification = False
                mutating_tools_pending.clear()
            elif fn_name in _MUTATING_VERIFY_TARGETS or (
                fn_name in {"diagnose_missingness", "audit_pii", "predict_with_model"}
                and is_mutating_tool_call(fn_name, fn_args if isinstance(fn_args, dict) else {})
            ):
                pending_verification = True
                if fn_name not in mutating_tools_pending:
                    mutating_tools_pending.append(fn_name)

        def _check_repair_budget(fn_name: str, obs: Dict[str, Any]) -> Optional[str]:
            nonlocal last_failed_call, last_failed_sig, consecutive_same_failures, total_failed_calls
            if obs.get("ok"):
                last_failed_call = None
                last_failed_sig = None
                consecutive_same_failures = 0
                return None

            total_failed_calls += 1
            norm_err = _normalize_tool_error(obs)
            err_sig = (fn_name, norm_err)
            current_call_sig = {"tool": fn_name, "error": norm_err}
            if err_sig == last_failed_sig:
                consecutive_same_failures += 1
            else:
                consecutive_same_failures = 1

            if consecutive_same_failures >= 2 and last_failed_call is not None:
                repair_err = repair_mgr.check_progress_and_record(
                    original_plan=last_failed_call,
                    proposed_plan=current_call_sig,
                    error_diagnosed=norm_err,
                    adjustment_summary=f"Repeated failure on {fn_name}",
                    success=False,
                )
                repair_msg = repair_err.message if repair_err is not None else f"Repeated failing tool call '{fn_name}': {norm_err}"
                trace_event(
                    "agent.repair",
                    level=logging.WARNING,
                    reason="repeated_tool_failure",
                    tool=fn_name,
                    consecutive=consecutive_same_failures,
                    total_failed=total_failed_calls,
                    code=obs.get("error_code"),
                    msg=repair_msg,
                )
                return repair_msg

            if total_failed_calls > 4:
                repair_msg = f"Repair budget exceeded: {total_failed_calls} failed tool calls in a single run (limit 4)."
                trace_event(
                    "agent.repair",
                    level=logging.WARNING,
                    reason="repair_budget_exceeded",
                    tool=fn_name,
                    consecutive=consecutive_same_failures,
                    total_failed=total_failed_calls,
                    code=obs.get("error_code"),
                    msg=repair_msg,
                )
                return repair_msg

            if last_failed_call is not None:
                repair_mgr.check_progress_and_record(
                    original_plan=last_failed_call,
                    proposed_plan=current_call_sig,
                    error_diagnosed=norm_err,
                    adjustment_summary=f"Switch strategy/retry {fn_name}",
                    success=False,
                )
                trace_event(
                    "agent.repair",
                    level=logging.INFO,
                    reason="tool_strategy_retry",
                    tool=fn_name,
                    consecutive=consecutive_same_failures,
                    total_failed=total_failed_calls,
                    code=obs.get("error_code"),
                    msg=norm_err,
                )
            last_failed_call = current_call_sig
            last_failed_sig = err_sig
            return None

        def _sync_ctx_back() -> None:
            if ctx is None:
                return
            if isinstance(exec_context.get("df"), pd.DataFrame) and exec_context["df"] is not ctx.df:
                ctx.df = exec_context["df"]
                if exec_context.get("dataset_id"):
                    ctx.mutated_dataset_id = exec_context["dataset_id"]
            if exec_context.get("dataset_id") and exec_context["dataset_id"] != ctx.dataset_id:
                ctx.dataset_id = exec_context["dataset_id"]
            if exec_context.get("dataset_name"):
                ctx.dataset_name = exec_context["dataset_name"]

        def _record_artifact(artifacts: Dict[str, Any], tool_name: str) -> Dict[str, Any]:
            collected_artifacts.append(artifacts)
            safe_art = {k: v for k, v in artifacts.items() if k != "updated_df" and v is not None}
            if ctx is not None and safe_art and tool_name != "profile_dataset":
                ctx.artifacts.append(safe_art)
            return safe_art if safe_art else artifacts

        def _format_final(
            *,
            status: str,
            decision_dict: str,
            decision_ctx: str,
            answer_text: str,
            proposed_mutating: Optional[List[Dict[str, Any]]] = None,
            error_code: Optional[str] = None,
            error_msg: Optional[str] = None,
        ) -> Dict[str, Any]:
            clean_answer = _strip_placeholder_markdown_images(answer_text)
            latency_ms = round((time.time() - start_time) * 1000.0, 2)
            metrics_out = {**cumulative_metrics, "latency_ms": latency_ms}
            verification_warning: Optional[str] = None
            if status == "SUCCEEDED" and clean_mode == "act" and pending_verification:
                targets = ", ".join(mutating_tools_pending) or "mutating_tool"
                verification_warning = (
                    f"Unverified state: mutating tool(s) ({targets}) completed without a succeeding verification check."
                )

            checklist_warning: Optional[str] = None
            if status == "SUCCEEDED" and checklist_used:
                steps_to_check = latest_checklist_steps
                if not steps_to_check:
                    try:
                        from backend.agent.task_checklist import task_checklist_manager
                        steps_to_check = task_checklist_manager.get_steps(clean_task_id)
                    except Exception:
                        steps_to_check = []
                unfinished = [
                    f"{str(s.get('title') or 'untitled').strip()} ({str(s.get('status') or '').strip().lower()})"
                    for s in steps_to_check
                    if isinstance(s, dict)
                    and str(s.get("status") or "").strip().lower() in ("in_progress", "pending")
                ]
                if unfinished:
                    checklist_warning = (
                        "Unfinished checklist step(s) remain incomplete: "
                        + ", ".join(unfinished)
                        + "."
                    )
                    verification_warning = (
                        f"{verification_warning} {checklist_warning}"
                        if verification_warning
                        else checklist_warning
                    )

            if using_ctx_obj and ctx is not None:
                payload = {
                    "type": "final",
                    "status": status,
                    "decision": decision_ctx,
                    "response": clean_answer,
                    "answer": clean_answer,
                    "tool_calls": executed_tool_logs,
                    "artifacts": ctx.artifacts,
                    "approval_required": (proposed_mutating[0] if proposed_mutating else None),
                    "proposed_tool_calls": proposed_mutating or [],
                    "mutated_dataset_id": ctx.mutated_dataset_id,
                    "model_used": metrics_out["model_used"],
                    "metrics": metrics_out,
                    "latency_ms": latency_ms,
                }
                if verification_warning:
                    payload["verification_warning"] = verification_warning
                if checklist_warning:
                    payload["checklist_warning"] = checklist_warning
                if error_code:
                    payload["error_code"] = error_code
                    payload["error"] = error_msg
                trace_event(
                    "run.complete",
                    level=(logging.ERROR if status == "FAILED" else logging.INFO),
                    status=status,
                    decision=decision_ctx,
                    turns=cumulative_metrics["turns"],
                    tool_calls=len(executed_tool_logs),
                    failed_calls=total_failed_calls,
                    total_ms=latency_ms,
                )
                return payload

            merged = _merge_artifacts(collected_artifacts)
            if exec_context.get("dataset_id") and "dataset_id" not in merged:
                merged["dataset_id"] = exec_context["dataset_id"]
            payload = {
                "status": status,
                "decision": decision_dict,
                "mode": clean_mode,
                "answer": clean_answer,
                "response": clean_answer,
                "tool_calls": executed_tool_logs,
                "artifacts": merged,
                "model_used": metrics_out["model_used"],
                "metrics": metrics_out,
            }
            if verification_warning:
                payload["verification_warning"] = verification_warning
            if checklist_warning:
                payload["checklist_warning"] = checklist_warning
            if proposed_mutating is not None:
                payload["proposed_tool_calls"] = proposed_mutating
            if error_code:
                payload["error_code"] = error_code
                payload["error"] = error_msg
            trace_event(
                "run.complete",
                level=(logging.ERROR if status == "FAILED" else logging.INFO),
                status=status,
                decision=decision_dict,
                turns=cumulative_metrics["turns"],
                tool_calls=len(executed_tool_logs),
                failed_calls=total_failed_calls,
                total_ms=latency_ms,
            )
            return payload

        def _execute_scoped_tool(
            fn_name: str,
            fn_args: Dict[str, Any],
            call_id: str,
            *,
            effect_class: str,
            context: Dict[str, Any],
        ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            with trace_scope(clean_task_id):
                return _execute_tool_with_outcome(
                    fn_name,
                    fn_args,
                    call_id,
                    effect_class=effect_class,
                    context=context,
                )

        def _log_tool_result(
            turn_val: int,
            call_id: str,
            fn_name: str,
            ok_flag: bool,
            t_ms: float,
            obs: Dict[str, Any],
            artifacts: Any,
        ) -> None:
            has_arts = isinstance(artifacts, dict) and bool(artifacts)
            if (not ok_flag) or has_arts:
                trace_event(
                    "tool.result",
                    level=(logging.INFO if ok_flag else logging.WARNING),
                    turn=turn_val,
                    id=call_id,
                    tool=fn_name,
                    status=("OK" if ok_flag else "ERROR"),
                    duration_ms=t_ms,
                    code=(None if ok_flag else obs.get("error_code")),
                    origin=(None if ok_flag else obs.get("origin")),
                    msg=(None if ok_flag else obs.get("error")),
                    artifacts=(list(artifacts.keys()) if has_arts else None),
                )

        def _wrap_final_event(final_payload: Dict[str, Any]) -> Dict[str, Any]:
            if using_ctx_obj:
                return final_payload
            evt: Dict[str, Any] = {"type": "final", "result": final_payload}
            if final_payload.get("verification_warning"):
                evt["verification_warning"] = final_payload["verification_warning"]
            if final_payload.get("checklist_warning"):
                evt["checklist_warning"] = final_payload["checklist_warning"]
            return evt

        # Execute user-approved tool calls immediately when resuming in ACT mode
        approved_call_ids = {
            str(call.get("id") or "").strip()
            for call in (approved_tool_calls or [])
            if isinstance(call, dict) and str(call.get("id") or "").strip()
        }
        if approved_tool_calls and clean_mode == "act":
            yield {"type": "phase", "phase": "tool_execution", "turn": 0}
            if len(approved_tool_calls) == 1:
                first_name = str(approved_tool_calls[0].get("name") or approved_tool_calls[0].get("tool") or "").strip()
                yield {"type": "focus_updated", "focus": f"Running {first_name}..."}
            else:
                yield {"type": "focus_updated", "focus": f"Running {len(approved_tool_calls)} approved tools..."}
            for idx, approved_call in enumerate(approved_tool_calls):
                if not isinstance(approved_call, dict):
                    logger.warning("[copilot] skipping malformed approved tool call task_id=%s idx=%d", clean_task_id, idx)
                    continue
                fn_name = str(approved_call.get("name") or approved_call.get("tool") or "").strip()
                if not fn_name:
                    logger.warning("[copilot] skipping approved tool call with empty fn_name task_id=%s idx=%d", clean_task_id, idx)
                    continue
                fn_args = _parse_tool_args(approved_call.get("arguments"))
                call_id = approved_call.get("id") or f"approved_{idx + 1}"
                approved_exec_context = dict(exec_context)
                approved_exec_context["bound_approval"] = True
                approved_exec_context["desktop_approval_id"] = f"copilot:{clean_task_id}:{call_id}"
                has_parse_error = isinstance(fn_args, dict) and "__parse_error__" in fn_args
                mutating_approved = False if has_parse_error else is_mutating_tool_call(fn_name, fn_args if isinstance(fn_args, dict) else {})
                yield {
                    "type": "tool_call",
                    "id": call_id,
                    "turn": 0,
                    "tool": fn_name,
                    "arguments": fn_args,
                    "side_effect_level": "read_only" if has_parse_error else ("mutating" if mutating_approved else "read_only"),
                }
                trace_event(
                    "tool.dispatch",
                    turn=0,
                    id=call_id,
                    tool=fn_name,
                    mutating=mutating_approved,
                    args=sanitize_for_trace(fn_args),
                )
                t0 = time.time()
                if has_parse_error:
                    obs, artifacts = _build_json_parse_error_observation(fn_name, fn_args), {}
                elif fn_name == "invoke_subagent":
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="copilot_subagent_wait") as wait_pool:
                        fut = wait_pool.submit(
                            _execute_scoped_tool,
                            fn_name,
                            fn_args,
                            str(call_id),
                            effect_class="consequential" if mutating_approved else "read_only",
                            context=approved_exec_context,
                        )
                        while not fut.done():
                            try:
                                sub_ev = subagent_event_queue.get(timeout=0.02)
                                if isinstance(sub_ev, dict):
                                    sub_kind = sub_ev.get("type") or sub_ev.get("event") or "subagent_progress"
                                    yield {**sub_ev, "event": sub_kind, "subagent_event": sub_kind, "type": "subagent_event"}
                            except queue.Empty:
                                continue
                        obs, artifacts = fut.result()
                else:
                    obs, artifacts = _execute_tool_with_outcome(
                        fn_name,
                        fn_args,
                        str(call_id),
                        effect_class="consequential" if mutating_approved else "read_only",
                        context=approved_exec_context,
                    )
                for sub_ev in _drain_subagent_events():
                    yield sub_ev
                _sync_ctx_back()
                t_ms = round((time.time() - t0) * 1000.0, 2)
                ok_flag = bool(obs.get("ok"))
                logger.info(
                    "[copilot] tool_call task_id=%s turn=0 tool_name=%s ok=%s duration_ms=%.2f",
                    clean_task_id,
                    fn_name,
                    ok_flag,
                    t_ms,
                )
                _log_tool_result(0, str(call_id), fn_name, ok_flag, t_ms, obs, artifacts)
                obs_json = compact_observation_json(obs)
                output_preview = _format_tool_output_preview(obs)
                executed_tool_logs.append({
                    "turn": 0,
                    "id": call_id,
                    "tool": fn_name,
                    "arguments": fn_args,
                    "ok": ok_flag,
                    "observation": obs,
                    "latency_ms": t_ms,
                })
                yield {
                    "type": "tool_result",
                    "id": call_id,
                    "turn": 0,
                    "tool": fn_name,
                    "ok": ok_flag,
                    "observation": obs,
                    "output": output_preview,
                    "latency_ms": t_ms,
                }
                if artifacts:
                    safe_art = _record_artifact(artifacts, fn_name)
                    yield {"type": "artifact", "id": call_id, "tool": fn_name, "artifacts": safe_art}
                    if artifacts.get("steps_updated") is not None:
                        yield {"type": "steps_updated", "steps": artifacts["steps_updated"]}
                _handle_post_tool_state(fn_name, ok_flag, obs, artifacts)
                _update_verification_state(fn_name, fn_args, ok_flag)
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": call_id, "type": "function", "function": {"name": fn_name, "arguments": fn_args}}],
                })
                messages.append({"role": "tool", "name": fn_name, "tool_call_id": call_id, "content": obs_json})

            # Resume approvals are one-shot: the approved calls above have now
            # executed. A later model call must pass policy checks again even
            # if it maliciously reuses an approved call ID with new arguments.
            approved_call_ids.clear()
            tool_schemas = _refresh_tool_schemas()

        for turn in range(start_turn, turns_limit + 1):
            if callable(cancel_check) and cancel_check():
                logger.info("[copilot] run_cancelled task_id=%s turn=%d", clean_task_id, turn)
                trace_event("agent.pause", reason="cancelled", turn=turn)
                final_payload = _format_final(
                    status="CANCELLED",
                    decision_dict="cancelled",
                    decision_ctx="cancelled",
                    answer_text="Execution cancelled by user.",
                )
                yield {"type": "cancelled", "message": "Execution cancelled by user.", "result": final_payload}
                return

            if callable(pause_check) and pause_check():
                logger.info("[copilot] run_paused task_id=%s turn=%d", clean_task_id, turn)
                trace_event("agent.pause", reason="paused", turn=turn, executed_steps=len(executed_tool_logs))
                checkpoint_state = json.loads(json.dumps({
                    "schema_version": 1,
                    "next_turn": turn,
                    "messages": [{k: v for k, v in message.items() if k != "images"} for message in messages],
                    "screen_capture_path": screen_capture_path,
                    "executed_tool_logs": executed_tool_logs,
                    "executed_tool_call_ids": [
                        str(item.get("id")) for item in executed_tool_logs if item.get("id") is not None
                    ],
                    "collected_artifacts": collected_artifacts,
                    "discovered_tools": discovered_tools,
                    "pending_verification": pending_verification,
                    "mutating_tools_pending": mutating_tools_pending,
                    "checklist_used": checklist_used,
                    "latest_checklist_steps": latest_checklist_steps,
                    "model": active_model,
                    "mode": clean_mode,
                }, default=str, ensure_ascii=False))
                yield {
                    "type": "paused",
                    "answer": "Execution paused at safe checkpoint.",
                    "checkpoint": checkpoint_state if export_resume_state else {
                        "turn": turn,
                        "executed_steps": len(executed_tool_logs),
                    },
                }
                return

            bg_notes = _drain_background_notifications()
            if bg_notes:
                summary_lines: List[str] = []
                for note in bg_notes:
                    if isinstance(note, dict):
                        tid = note.get("task_id") or note.get("id") or "task"
                        st = note.get("status") or "finished"
                        exit_code = note.get("exit_code")
                        cmd = note.get("command") or ""
                        tail = note.get("summary") or note.get("output") or ""
                        line = f"- Background task '{tid}' ({st}" + (f", exit_code={exit_code}" if exit_code is not None else "") + ")"
                        if cmd:
                            line += f" cmd={str(cmd)[:80]!r}"
                        if tail:
                            line += f": {str(tail).strip()[:300]}"
                        summary_lines.append(line)
                    else:
                        summary_lines.append(f"- {str(note)[:300]}")
                messages.append({"role": "system", "content": "[Background Task Wakeup]\n" + "\n".join(summary_lines)})
                yield {"type": "background_task_notification", "turn": turn, "notifications": bg_notes}

            messages = _compact_messages_if_needed(messages, keep_recent_turns=history_keep_turns)

            cumulative_metrics["turns"] = turn
            yield {"type": "phase", "phase": "thinking", "turn": turn}

            allow_tools_this_turn = (
                tool_schemas
                if (tool_schemas and (not (turn == turns_limit and executed_tool_logs) or pending_verification or pending_path_recovery or pending_tool_recovery))
                else None
            )
            logger.info(
                "[copilot] turn=%d/%d task_id=%s active_tools=%d",
                turn,
                turns_limit,
                clean_task_id,
                len(allow_tools_this_turn) if allow_tools_this_turn else 0,
            )
            req = OllamaRequest(
                prompt="",
                messages=messages,
                tools=allow_tools_this_turn,
                response_schema=None,
                model=model,
                think=False,
                temperature=0.2,
                top_p=0.9,
                max_tokens=model_max_tokens,
            )

            turn_msg_event: Optional[Dict[str, Any]] = None
            stream_tokens_buf: List[str] = []
            emitted_thought_this_turn = False
            sent_msgs_count = len(messages)
            t_llm_turn = time.time()

            for ev in ollama_service.chat_with_tools_stream(req):
                if callable(cancel_check) and cancel_check():
                    trace_event("agent.pause", reason="cancelled", turn=turn)
                    final_payload = _format_final(
                        status="CANCELLED",
                        decision_dict="cancelled",
                        decision_ctx="cancelled",
                        answer_text="Execution cancelled by user.",
                    )
                    yield {"type": "cancelled", "message": "Execution cancelled by user.", "result": final_payload}
                    return
                ev_type = ev.get("type")
                if ev_type == "error":
                    err_code = ev.get("error_code") or "OLLAMA_UNAVAILABLE"
                    err_msg = ev.get("error_message") or "Ollama generation failed."
                    logger.error(
                        "[copilot] error task_id=%s turn=%d error_code=%s message=%s",
                        clean_task_id,
                        turn,
                        err_code,
                        sanitize_for_trace(err_msg, max_len=240),
                    )
                    trace_event(
                        "llm.error",
                        level=logging.ERROR,
                        turn=f"{turn}/{turns_limit}",
                        model=ev.get("model_used") or cumulative_metrics["model_used"],
                        code=err_code,
                        origin=ev.get("origin") or resolve_origin(target=ollama_service.chat_with_tools_stream),
                        msg=err_msg,
                    )
                    final_payload = _format_final(
                        status="FAILED",
                        decision_dict="error",
                        decision_ctx="error",
                        answer_text=err_msg if using_ctx_obj else "",
                        error_code=err_code,
                        error_msg=err_msg,
                    )
                    yield {
                        **(final_payload if using_ctx_obj else {}),
                        "type": "error",
                        "error_code": err_code,
                        "error_message": err_msg,
                        "result": final_payload,
                    }
                    return
                elif ev_type == "thought_delta":
                    delta = str(ev.get("delta") or ev.get("text") or "")
                    if delta:
                        emitted_thought_this_turn = True
                        yield {"type": "thought_delta", "delta": delta, "turn": turn}
                elif ev_type == "token":
                    tok = ev.get("text", "")
                    if tok:
                        stream_tokens_buf.append(tok)
                        yield {"type": "token", "text": tok, "turn": turn}
                elif ev_type == "message":
                    turn_msg_event = ev

            if turn_msg_event is None:
                err_msg = "Model stream ended without a completion message."
                logger.error(
                    "[copilot] error task_id=%s turn=%d error_code=EMPTY_MODEL_RESPONSE message=%s",
                    clean_task_id,
                    turn,
                    err_msg,
                )
                trace_event(
                    "llm.error",
                    level=logging.ERROR,
                    turn=f"{turn}/{turns_limit}",
                    model=cumulative_metrics["model_used"],
                    code="EMPTY_MODEL_RESPONSE",
                    origin=resolve_origin(target=self.run_stream),
                    msg=err_msg,
                )
                final_payload = _format_final(
                    status="FAILED",
                    decision_dict="error",
                    decision_ctx="error",
                    answer_text=last_prose_content,
                    error_code="EMPTY_MODEL_RESPONSE",
                    error_msg=err_msg,
                )
                yield {"type": "error", "error_code": "EMPTY_MODEL_RESPONSE", "error_message": err_msg, "result": final_payload}
                return

            turn_metrics = turn_msg_event.get("metrics") or {}
            cumulative_metrics["prompt_eval_count"] += int(turn_metrics.get("prompt_eval_count", 0) or 0)
            cumulative_metrics["eval_count"] += int(turn_metrics.get("eval_count", 0) or 0)
            cumulative_metrics["model_used"] = turn_metrics.get("model_used") or cumulative_metrics["model_used"]
            exec_context["model"] = cumulative_metrics["model_used"]

            raw_turn_content = str(turn_msg_event.get("content") or "".join(stream_tokens_buf)).strip()
            inline_thought, content_no_think = OllamaService._extract_think_blocks(raw_turn_content)
            assistant_msg_raw = turn_msg_event.get("message") or {"role": "assistant", "content": content_no_think}
            msg_thinking = str(
                turn_msg_event.get("thinking")
                or (assistant_msg_raw.get("thinking") if isinstance(assistant_msg_raw, dict) else "")
                or ""
            ).strip()
            combined_thought = msg_thinking or inline_thought
            if msg_thinking and inline_thought and inline_thought not in msg_thinking:
                combined_thought = f"{msg_thinking}\n{inline_thought}".strip()
            if combined_thought and not emitted_thought_this_turn:
                yield {"type": "thought_delta", "delta": combined_thought, "turn": turn}

            content = content_no_think.strip()
            cleaned_content = _strip_placeholder_markdown_images(content)
            if cleaned_content:
                last_prose_content = cleaned_content
            assistant_msg = dict(assistant_msg_raw) if isinstance(assistant_msg_raw, dict) else {"role": "assistant", "content": content}
            if "<think>" in str(assistant_msg.get("content") or "").lower():
                assistant_msg["content"] = content
            tool_calls = turn_msg_event.get("tool_calls") or assistant_msg.get("tool_calls") or []
            llm_latency_ms = turn_metrics.get("latency_ms")
            if llm_latency_ms is None:
                llm_latency_ms = round((time.time() - t_llm_turn) * 1000.0, 2)
            trace_event(
                "llm.turn",
                turn=f"{turn}/{turns_limit}",
                model=cumulative_metrics["model_used"],
                msgs=sent_msgs_count,
                tools=(len(allow_tools_this_turn) if allow_tools_this_turn else 0),
                latency_ms=round(float(llm_latency_ms), 2),
                in_tok=int(turn_metrics.get("prompt_eval_count", 0) or 0),
                out_tok=int(turn_metrics.get("eval_count", 0) or 0),
                parsed_calls=len(tool_calls),
                repair_json=bool(turn_metrics.get("tool_json_repair_used", False)),
            )
            messages.append(assistant_msg)

            if not tool_calls:
                if (
                    executed_tool_logs
                    and not bool(executed_tool_logs[-1].get("ok"))
                    and path_recovery_nudges < 1
                    and turn < turns_limit
                ):
                    last_failed = executed_tool_logs[-1]
                    last_obs = last_failed.get("observation") if isinstance(last_failed.get("observation"), dict) else {}
                    last_err_code = str(last_obs.get("error_code") or "")
                    if last_err_code in {"PATH_NOT_FOUND", "FILE_NOT_FOUND", "NOT_A_DIRECTORY"}:
                        raw_suggested = last_obs.get("suggested_paths")
                        if isinstance(raw_suggested, str):
                            suggested_paths = [raw_suggested] if raw_suggested.strip() else []
                        elif isinstance(raw_suggested, (list, tuple)):
                            suggested_paths = [str(p) for p in raw_suggested if str(p or "").strip()]
                        else:
                            suggested_paths = []
                        try:
                            auth_roots = [
                                str(r) for r in (workspace_registry.get_authorized_workspaces() or []) if str(r or "").strip()
                            ]
                        except Exception:
                            auth_roots = []
                        distinct_drives = {
                            ntpath.splitdrive(r)[0].upper()
                            for r in auth_roots
                            if ntpath.splitdrive(r)[0]
                        }
                        last_args = last_failed.get("arguments") if isinstance(last_failed.get("arguments"), dict) else {}
                        attempted_path = str(last_args.get("path") or last_args.get("file_path") or "").strip()

                        if suggested_paths or len(distinct_drives) > 1:
                            path_recovery_nudges += 1
                            pending_path_recovery = True
                            nudge_parts = [
                                f"Path lookup failed ({last_err_code}) for `{attempted_path or 'target'}`."
                            ]
                            if suggested_paths:
                                nudge_parts.append(
                                    "Suggested matching paths: " + ", ".join(f"`{p}`" for p in suggested_paths[:6]) + "."
                                )
                            if auth_roots:
                                nudge_parts.append(
                                    "Authorized roots / drives: " + ", ".join(f"`{r}`" for r in auth_roots[:10]) + "."
                                )
                            nudge_parts.append(
                                "Immediately retry `list_directory` or `search_files` with the corrected path/drive before concluding."
                            )
                            messages.append({"role": "system", "content": " ".join(nudge_parts)})
                            logger.info(
                                "[copilot] path_recovery_nudge task_id=%s turn=%d/%d error_code=%s",
                                clean_task_id,
                                turn,
                                turns_limit,
                                last_err_code,
                            )
                            trace_event(
                                "agent.repair",
                                reason="path_recovery_nudge",
                                turn=f"{turn}/{turns_limit}",
                                error_code=last_err_code,
                                suggested_count=len(suggested_paths),
                            )
                            continue
                if (
                    executed_tool_logs
                    and not bool(executed_tool_logs[-1].get("ok"))
                    and tool_recovery_nudges < 1
                    and turn < turns_limit
                ):
                    last_failed = executed_tool_logs[-1]
                    last_obs = last_failed.get("observation") if isinstance(last_failed.get("observation"), dict) else {}
                    last_err_code = str(last_obs.get("error_code") or "").strip().upper()
                    if last_err_code in {
                        "COLUMN_NOT_FOUND",
                        "UNKNOWN_COLUMN",
                        "SQL_EXECUTION_ERROR",
                        "BINDER_ERROR",
                        "SQL_FAILED",
                        "INVALID_SQL",
                        "PARSE_ERROR",
                    }:
                        raw_sim = last_obs.get("similar_columns")
                        similar_cols = (
                            [str(c) for c in raw_sim if str(c or "").strip()]
                            if isinstance(raw_sim, (list, tuple))
                            else []
                        )
                        raw_avail = last_obs.get("available_columns")
                        avail_cols = (
                            [str(c) for c in raw_avail if str(c or "").strip()]
                            if isinstance(raw_avail, (list, tuple))
                            else []
                        )
                        hint_text = str(last_obs.get("hint") or "").strip()
                        if similar_cols or avail_cols or hint_text:
                            tool_recovery_nudges += 1
                            pending_tool_recovery = True
                            failed_tool = str(last_failed.get("tool") or "tool")
                            nudge_parts = [f"Tool `{failed_tool}` failed ({last_err_code})."]
                            if similar_cols:
                                nudge_parts.append(
                                    "Closest matching columns: "
                                    + ", ".join(f"`{c}`" for c in similar_cols[:8])
                                    + "."
                                )
                            if avail_cols:
                                nudge_parts.append(
                                    "Available columns: "
                                    + ", ".join(f"`{c}`" for c in avail_cols[:25])
                                    + "."
                                )
                            if hint_text:
                                nudge_parts.append(hint_text)
                            nudge_parts.append(
                                f"Immediately retry `{failed_tool}` with corrected columns/hint before concluding."
                            )
                            messages.append({"role": "system", "content": " ".join(nudge_parts)})
                            logger.info(
                                "[copilot] tool_recovery_nudge task_id=%s turn=%d/%d tool=%s error_code=%s",
                                clean_task_id,
                                turn,
                                turns_limit,
                                failed_tool,
                                last_err_code,
                            )
                            trace_event(
                                "agent.repair",
                                reason="tool_recovery_nudge",
                                turn=f"{turn}/{turns_limit}",
                                tool=failed_tool,
                                error_code=last_err_code,
                                similar_count=len(similar_cols),
                            )
                            continue
                if clean_mode == "act" and pending_verification and verification_nudges < 1 and turn < turns_limit:
                    verification_nudges += 1
                    messages.append({
                        "role": "system",
                        "content": (
                            "Verification gate: verify your recent mutation with an appropriate read or test tool "
                            "(e.g., profile_dataset, query_sql, run_statistical_analysis, read_file, get_diff, or execute_command) "
                            "before finalizing."
                        ),
                    })
                    logger.info(
                        "[copilot] verification_nudge task_id=%s turn=%d/%d",
                        clean_task_id,
                        turn,
                        turns_limit,
                    )
                    trace_event("agent.repair", reason="verification_nudge", turn=f"{turn}/{turns_limit}")
                    continue

                final_answer = cleaned_content or _strip_placeholder_markdown_images(last_prose_content)
                # Placeholder-only output (e.g. a fake chart link) legitimately strips to
                # empty text; only a genuinely empty model reply is an error.
                if not final_answer.strip() and not content and (not executed_tool_logs or bool(executed_tool_logs[-1].get("ok"))):
                    err_msg = "Model returned an empty final answer."
                    logger.error(
                        "[copilot] error task_id=%s turn=%d error_code=EMPTY_MODEL_RESPONSE message=%s",
                        clean_task_id,
                        turn,
                        err_msg,
                    )
                    trace_event(
                        "llm.error",
                        level=logging.ERROR,
                        turn=f"{turn}/{turns_limit}",
                        model=cumulative_metrics["model_used"],
                        code="EMPTY_MODEL_RESPONSE",
                        origin=resolve_origin(target=self.run_stream),
                        msg=err_msg,
                    )
                    final_payload = _format_final(
                        status="FAILED",
                        decision_dict="error",
                        decision_ctx="error",
                        answer_text="",
                        error_code="EMPTY_MODEL_RESPONSE",
                        error_msg=err_msg,
                    )
                    yield {"type": "error", "error_code": "EMPTY_MODEL_RESPONSE", "error_message": err_msg, "result": final_payload}
                    return
                if executed_tool_logs and not bool(executed_tool_logs[-1].get("ok")):
                    failed_obs = executed_tool_logs[-1].get("observation") or {}
                    error_code = str(failed_obs.get("error_code") or "TOOL_EXECUTION_FAILED")
                    error_msg = str(failed_obs.get("error") or "The requested tool action failed.")
                    final_payload = _format_final(
                        status="FAILED",
                        decision_dict="error",
                        decision_ctx="error",
                        answer_text=final_answer or error_msg,
                        error_code=error_code,
                        error_msg=error_msg,
                    )
                    logger.error(
                        "[copilot] run_failed task_id=%s tool=%s error_code=%s message=%s",
                        clean_task_id,
                        executed_tool_logs[-1].get("tool"),
                        error_code,
                        sanitize_for_trace(error_msg, max_len=160),
                    )
                    yield _wrap_final_event(final_payload)
                    return
                final_payload = _format_final(
                    status="SUCCEEDED",
                    decision_dict="tool_execution" if executed_tool_logs else "converse",
                    decision_ctx="execute" if executed_tool_logs else "converse",
                    answer_text=final_answer,
                )
                logger.info(
                    "[copilot] run_complete task_id=%s status=SUCCEEDED turns=%d tool_calls=%d duration_ms=%.2f",
                    clean_task_id,
                    cumulative_metrics["turns"],
                    len(executed_tool_logs),
                    final_payload["metrics"]["latency_ms"],
                )
                yield _wrap_final_event(final_payload)
                return

            yield {"type": "phase", "phase": "tool_execution", "turn": turn}
            stop_for_approval = False
            proposed_mutating: List[Dict[str, Any]] = []
            stop_for_repair_limit = False
            repair_limit_message = ""
            executable_calls: List[Dict[str, Any]] = []

            for idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    logger.warning(
                        "[copilot] skipping malformed tool_call task_id=%s turn=%d idx=%d type=%s",
                        clean_task_id,
                        turn,
                        idx,
                        type(tc).__name__,
                    )
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                fn_name = str(fn.get("name") or "").strip() if isinstance(fn, dict) else ""
                if not fn_name:
                    logger.warning(
                        "[copilot] skipping tool_call with empty fn_name task_id=%s turn=%d idx=%d call_id=%s",
                        clean_task_id,
                        turn,
                        idx,
                        tc.get("id"),
                    )
                    trace_event(
                        "tool.skipped",
                        level=logging.WARNING,
                        turn=turn,
                        id=tc.get("id") or f"call_{turn}_{idx + 1}",
                        reason="empty_tool_name",
                    )
                    continue
                fn_args = _parse_tool_args(fn.get("arguments"))
                call_id = tc.get("id") or f"call_{turn}_{idx + 1}"
                has_parse_error = isinstance(fn_args, dict) and "__parse_error__" in fn_args
                mutating = False if has_parse_error else is_mutating_tool_call(fn_name, fn_args if isinstance(fn_args, dict) else {})
                destructive = (
                    False
                    if has_parse_error or call_id in approved_call_ids
                    else is_destructive_tool_call(fn_name)
                )
                policy_requires_approval = (
                    call_id not in approved_call_ids
                    and _policy_requires_approval(
                        fn_name,
                        fn_args if isinstance(fn_args, dict) else {},
                        mutating=mutating,
                    )
                )

                if (clean_mode == "plan" and mutating) or destructive or policy_requires_approval:
                    proposed_mutating.append({
                        "id": call_id,
                        "name": fn_name,
                        "arguments": fn_args,
                        "side_effect_level": "mutating" if mutating else "read_only",
                        "destructive": destructive,
                        "policy": workspace_registry.get_policy().value,
                    })
                    stop_for_approval = True
                    continue

                executable_calls.append({
                    "id": call_id,
                    "name": fn_name,
                    "arguments": fn_args,
                    "has_parse_error": has_parse_error,
                    "mutating": mutating,
                })

            if isinstance(assistant_msg.get("tool_calls"), list):
                valid_tcs = [
                    item for item in assistant_msg["tool_calls"]
                    if isinstance(item, dict)
                    and str(
                        ((item.get("function") if isinstance(item.get("function"), dict) else item) or {}).get("name")
                        or ""
                    ).strip()
                ]
                if valid_tcs:
                    assistant_msg["tool_calls"] = valid_tcs
                else:
                    assistant_msg.pop("tool_calls", None)

            if not executable_calls and not stop_for_approval and not stop_for_repair_limit and turn < turns_limit:
                messages.append({
                    "role": "system",
                    "content": "The previous tool call had an empty tool name and was skipped. Call a valid declared tool or answer directly.",
                })

            if executable_calls:
                pending_path_recovery = False
                pending_tool_recovery = False
                can_run_parallel = (
                    len(executable_calls) > 1
                    and not stop_for_approval
                    and all(
                        item["has_parse_error"] or (not item["mutating"] and item["name"] not in _NON_PARALLEL_TOOLS)
                        for item in executable_calls
                    )
                )

                if can_run_parallel:
                    yield {"type": "focus_updated", "focus": f"Running {len(executable_calls)} tools in parallel..."}
                    for item in executable_calls:
                        yield {
                            "type": "tool_call",
                            "id": item["id"],
                            "turn": turn,
                            "tool": item["name"],
                            "arguments": item["arguments"],
                            "side_effect_level": "read_only",
                        }
                        trace_event(
                            "tool.dispatch",
                            turn=turn,
                            id=item["id"],
                            tool=item["name"],
                            mutating=False,
                            args=sanitize_for_trace(item["arguments"]),
                        )

                    def _exec_parallel_item(item_spec: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
                        with trace_scope(clean_task_id):
                            t_start = time.time()
                            if item_spec["has_parse_error"]:
                                res_obs = _build_json_parse_error_observation(item_spec["name"], item_spec["arguments"])
                                res_art: Dict[str, Any] = {}
                            else:
                                res_obs, res_art = _execute_tool_with_outcome(
                                    item_spec["name"],
                                    item_spec["arguments"],
                                    str(item_spec["id"]),
                                    effect_class="read_only",
                                    context=dict(exec_context),
                                )
                            return res_obs, res_art, round((time.time() - t_start) * 1000.0, 2)

                    batch_results: List[Tuple[Dict[str, Any], Dict[str, Any], float]] = []
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=min(4, len(executable_calls)),
                        thread_name_prefix="copilot_tool_batch",
                    ) as batch_pool:
                        futures = [batch_pool.submit(_exec_parallel_item, item) for item in executable_calls]
                        for fut in futures:
                            batch_results.append(fut.result())

                    for sub_ev in _drain_subagent_events():
                        yield sub_ev

                    for item, (obs, artifacts, t_ms) in zip(executable_calls, batch_results):
                        fn_name = item["name"]
                        fn_args = item["arguments"]
                        call_id = item["id"]
                        ok_flag = bool(obs.get("ok"))
                        logger.info(
                            "[copilot] tool_call task_id=%s turn=%d tool_name=%s ok=%s duration_ms=%.2f%s",
                            clean_task_id,
                            turn,
                            fn_name,
                            ok_flag,
                            t_ms,
                            f" error={obs.get('error_code') or sanitize_for_trace(str(obs.get('error') or ''), max_len=120)}" if not ok_flag else "",
                        )
                        _log_tool_result(turn, str(call_id), fn_name, ok_flag, t_ms, obs, artifacts)
                        obs_json = compact_observation_json(obs)
                        output_preview = _format_tool_output_preview(obs)
                        executed_tool_logs.append({
                            "turn": turn,
                            "id": call_id,
                            "tool": fn_name,
                            "arguments": fn_args,
                            "ok": ok_flag,
                            "observation": obs,
                            "latency_ms": t_ms,
                        })
                        yield {
                            "type": "tool_result",
                            "id": call_id,
                            "turn": turn,
                            "tool": fn_name,
                            "ok": ok_flag,
                            "observation": obs,
                            "output": output_preview,
                            "latency_ms": t_ms,
                        }
                        if artifacts:
                            safe_art = _record_artifact(artifacts, fn_name)
                            yield {"type": "artifact", "id": call_id, "tool": fn_name, "artifacts": safe_art}
                            if artifacts.get("steps_updated") is not None:
                                yield {"type": "steps_updated", "steps": artifacts["steps_updated"]}

                        messages.append({
                            "role": "tool",
                            "name": fn_name,
                            "tool_call_id": call_id,
                            "content": obs_json,
                        })
                        _update_verification_state(fn_name, fn_args, ok_flag)
                        _handle_post_tool_state(fn_name, ok_flag, obs, artifacts)
                        repair_msg = _check_repair_budget(fn_name, obs)
                        if repair_msg is not None:
                            stop_for_repair_limit = True
                            repair_limit_message = repair_msg
                            break
                else:
                    for item in executable_calls:
                        fn_name = item["name"]
                        fn_args = item["arguments"]
                        call_id = item["id"]
                        has_parse_error = item["has_parse_error"]
                        mutating = item["mutating"]

                        yield {"type": "focus_updated", "focus": f"Running {fn_name}..."}
                        yield {
                            "type": "tool_call",
                            "id": call_id,
                            "turn": turn,
                            "tool": fn_name,
                            "arguments": fn_args,
                            "side_effect_level": "mutating" if mutating else "read_only",
                        }
                        trace_event(
                            "tool.dispatch",
                            turn=turn,
                            id=call_id,
                            tool=fn_name,
                            mutating=mutating,
                            args=sanitize_for_trace(fn_args),
                        )

                        t0 = time.time()
                        if has_parse_error:
                            obs, artifacts = _build_json_parse_error_observation(fn_name, fn_args), {}
                        elif fn_name == "invoke_subagent":
                            with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="copilot_subagent_wait") as wait_pool:
                                fut = wait_pool.submit(
                                    _execute_scoped_tool,
                                    fn_name,
                                    fn_args,
                                    str(call_id),
                                    effect_class="consequential" if mutating else "read_only",
                                    context=exec_context,
                                )
                                while not fut.done():
                                    try:
                                        sub_ev = subagent_event_queue.get(timeout=0.02)
                                        if isinstance(sub_ev, dict):
                                            sub_kind = sub_ev.get("type") or sub_ev.get("event") or "subagent_progress"
                                            yield {**sub_ev, "event": sub_kind, "subagent_event": sub_kind, "type": "subagent_event"}
                                    except queue.Empty:
                                        continue
                                obs, artifacts = fut.result()
                        else:
                            obs, artifacts = _execute_tool_with_outcome(
                                fn_name,
                                fn_args,
                                str(call_id),
                                effect_class="consequential" if mutating else "read_only",
                                context=exec_context,
                            )
                        for sub_ev in _drain_subagent_events():
                            yield sub_ev
                        _sync_ctx_back()
                        t_ms = round((time.time() - t0) * 1000.0, 2)
                        ok_flag = bool(obs.get("ok"))
                        logger.info(
                            "[copilot] tool_call task_id=%s turn=%d tool_name=%s ok=%s duration_ms=%.2f%s",
                            clean_task_id,
                            turn,
                            fn_name,
                            ok_flag,
                            t_ms,
                            f" error={obs.get('error_code') or sanitize_for_trace(str(obs.get('error') or ''), max_len=120)}" if not ok_flag else "",
                        )
                        _log_tool_result(turn, str(call_id), fn_name, ok_flag, t_ms, obs, artifacts)
                        obs_json = compact_observation_json(obs)
                        output_preview = _format_tool_output_preview(obs)

                        executed_tool_logs.append({
                            "turn": turn,
                            "id": call_id,
                            "tool": fn_name,
                            "arguments": fn_args,
                            "ok": ok_flag,
                            "observation": obs,
                            "latency_ms": t_ms,
                        })
                        yield {
                            "type": "tool_result",
                            "id": call_id,
                            "turn": turn,
                            "tool": fn_name,
                            "ok": ok_flag,
                            "observation": obs,
                            "output": output_preview,
                            "latency_ms": t_ms,
                        }
                        if artifacts:
                            safe_art = _record_artifact(artifacts, fn_name)
                            yield {"type": "artifact", "id": call_id, "tool": fn_name, "artifacts": safe_art}
                            if artifacts.get("steps_updated") is not None:
                                yield {"type": "steps_updated", "steps": artifacts["steps_updated"]}

                        messages.append({
                            "role": "tool",
                            "name": fn_name,
                            "tool_call_id": call_id,
                            "content": obs_json,
                        })

                        if fn_name == "ask_user_clarification" and ok_flag and isinstance(artifacts, dict) and isinstance(artifacts.get("clarification"), dict):
                            clarif_info = dict(artifacts["clarification"])
                            yield {"type": "clarification", **clarif_info}
                            clarif_prompt = str(clarif_info.get("prompt") or cleaned_content or "Clarification required.")
                            final_payload = _format_final(
                                status="NEEDS_CLARIFICATION",
                                decision_dict="clarify",
                                decision_ctx="clarify",
                                answer_text=clarif_prompt,
                            )
                            final_payload["clarification"] = clarif_info
                            logger.info(
                                "[copilot] clarification_pause task_id=%s turn=%d question=%r",
                                clean_task_id,
                                turn,
                                sanitize_for_trace(clarif_prompt, max_len=140),
                            )
                            trace_event(
                                "agent.pause",
                                reason="clarification",
                                turn=turn,
                                question=sanitize_for_trace(clarif_prompt, max_len=140),
                            )
                            yield _wrap_final_event(final_payload)
                            return

                        _update_verification_state(fn_name, fn_args, ok_flag)
                        _handle_post_tool_state(fn_name, ok_flag, obs, artifacts)

                        repair_msg = _check_repair_budget(fn_name, obs)
                        if repair_msg is not None:
                            stop_for_repair_limit = True
                            repair_limit_message = repair_msg
                            break

            if stop_for_approval:
                logger.info(
                    "[copilot] approval_required task_id=%s turn=%d proposed=%d",
                    clean_task_id,
                    turn,
                    len(proposed_mutating),
                )
                trace_event(
                    "agent.pause",
                    reason="approval_required",
                    turn=turn,
                    proposed=len(proposed_mutating),
                    tools=[p.get("name") for p in proposed_mutating],
                )
                yield {"type": "phase", "phase": "approval_gate", "turn": turn}
                approval_msg = (
                    cleaned_content
                    or "Proposed mutating action requires confirmation before execution in Plan mode."
                )
                _remember_approval_proposal(clean_task_id, proposed_mutating)
                yield {
                    "type": "approval_required",
                    "proposed_tool_calls": proposed_mutating,
                    "message": approval_msg,
                }
                final_payload = _format_final(
                    status="AWAITING_APPROVAL",
                    decision_dict="approval_required",
                    decision_ctx="plan_proposal",
                    answer_text=approval_msg,
                    proposed_mutating=proposed_mutating,
                )
                yield _wrap_final_event(final_payload)
                return

            if stop_for_repair_limit:
                last_err = executed_tool_logs[-1]["observation"].get("error") if executed_tool_logs else repair_limit_message
                err_text = f"Stopped after repeated failing tool call: {last_err}"
                logger.error(
                    "[copilot] error task_id=%s turn=%d error_code=REPAIR_BUDGET_EXCEEDED message=%s",
                    clean_task_id,
                    turn,
                    sanitize_for_trace(repair_limit_message, max_len=240),
                )
                final_payload = _format_final(
                    status="FAILED",
                    decision_dict="error",
                    decision_ctx="error",
                    answer_text=err_text,
                    error_code="REPAIR_BUDGET_EXCEEDED",
                    error_msg=repair_limit_message,
                )
                yield {"type": "error", "error_code": "REPAIR_BUDGET_EXCEEDED", "error_message": repair_limit_message, "result": final_payload}
                return

        if executed_tool_logs and not bool(executed_tool_logs[-1].get("ok")):
            failed_obs = executed_tool_logs[-1].get("observation") or {}
            error_code = str(failed_obs.get("error_code") or "TOOL_EXECUTION_FAILED")
            error_msg = str(failed_obs.get("error") or "The requested tool action failed.")
            final_payload = _format_final(
                status="FAILED",
                decision_dict="error",
                decision_ctx="error",
                answer_text=error_msg,
                error_code=error_code,
                error_msg=error_msg,
            )
            logger.error(
                "[copilot] run_failed task_id=%s tool=%s error_code=%s message=%s",
                clean_task_id,
                executed_tool_logs[-1].get("tool"),
                error_code,
                sanitize_for_trace(error_msg, max_len=160),
            )
            yield _wrap_final_event(final_payload)
            return

        fallback_summary = _strip_placeholder_markdown_images(last_prose_content) or (
            str(executed_tool_logs[-1]["observation"].get("summary") or "Completed requested tool steps.")
            if executed_tool_logs
            else "Completed."
        )
        final_payload = _format_final(
            status="SUCCEEDED",
            decision_dict="tool_execution" if executed_tool_logs else "converse",
            decision_ctx="execute" if executed_tool_logs else "converse",
            answer_text=fallback_summary,
        )
        logger.info(
            "[copilot] run_complete task_id=%s status=SUCCEEDED turns=%d tool_calls=%d duration_ms=%.2f",
            clean_task_id,
            cumulative_metrics["turns"],
            len(executed_tool_logs),
            final_payload["metrics"]["latency_ms"],
        )
        yield _wrap_final_event(final_payload)

    def run(
        self,
        query: str = "",
        ctx: Optional[CopilotToolContext] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Synchronous buffered execution wrapper returning final agent result."""
        active_trace_id = get_trace_request_id(default="")
        if active_trace_id == "ephemeral":
            active_trace_id = ""
        clean_task_id = (
            (ctx.task_id if ctx and ctx.task_id else None)
            or kwargs.get("task_id")
            or active_trace_id
            or f"copilot_{uuid.uuid4().hex[:8]}"
        )
        if not kwargs.get("task_id") and not (ctx and ctx.task_id):
            kwargs = {**kwargs, "task_id": clean_task_id}

        last_result: Optional[Dict[str, Any]] = None
        streamed_tokens: List[str] = []
        with trace_scope(clean_task_id):
            for event in self.run_stream(query=query, ctx=ctx, **kwargs):
                ev_type = event.get("type")
                if ev_type == "token" and event.get("text"):
                    streamed_tokens.append(event["text"])
                elif ev_type == "final":
                    last_result = event if ctx is not None else event.get("result")
                elif ev_type == "paused":
                    last_result = {
                        "status": "PAUSED",
                        "decision": "paused",
                        "answer": event.get("answer") or "Execution paused at safe checkpoint.",
                        "response": event.get("answer") or "Execution paused at safe checkpoint.",
                        "checkpoint": event.get("checkpoint") or {},
                        "tool_calls": [],
                        "artifacts": ctx.artifacts if ctx is not None else {},
                        "metrics": {},
                    }
                elif ev_type == "error":
                    last_result = event.get("result") or event

        if last_result is None:
            return {
                "status": "FAILED",
                "decision": "error",
                "answer": "",
                "response": "",
                "error_code": "NO_FINAL_EVENT",
                "error": "CopilotReActAgent stream ended without a final result.",
                "tool_calls": [],
                "artifacts": ctx.artifacts if ctx is not None else {},
                "metrics": {},
            }
        if not last_result.get("answer") and streamed_tokens:
            joined = _strip_placeholder_markdown_images("".join(streamed_tokens).strip())
            last_result["answer"] = joined
            last_result["response"] = joined
        return last_result


copilot_agent = CopilotReActAgent()
copilot_react_agent = copilot_agent
