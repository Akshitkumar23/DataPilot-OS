"""
DataPilot OS — Isolated Parallel Subagent Runner & Model-Tier Capability Scaling.
Provides dynamic model execution budget scaling (compact / standard / deep) and
thread-safe isolated worker execution over CopilotReActAgent with strict Plan/Act
and non-overlapping mutation scope enforcement.
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.agent.security import (
    SecurityContainmentError,
    _check_containment_normalized,
    clean_windows_path,
    is_path_contained,
    redact_secrets,
    resolve_canonical_path,
)
from backend.agent.windows_native import run_trusted_helper

logger = logging.getLogger(__name__)

HARD_MAX_WORKERS = 4
_DEFAULT_CAPABILITIES_PATH = Path(__file__).resolve().parents[2] / "model_capabilities.yaml"

_TIER_BUDGETS: Dict[str, Dict[str, Any]] = {
    "compact": {
        "tier": "compact",
        "max_turns": 10,
        # Small local models become unreliable when Ollama receives a large
        # native-tool catalog (qwen2.5:3b returns a blank completion at 14).
        # Capability discovery lets the agent load additional tools later.
        "max_active_tools": 8,
        "max_parallel_workers": 2,
        "history_keep_turns": 6,
        "max_tokens": 1536,
        "allow_small_model_arg_overrides": True,
    },
    "standard": {
        "tier": "standard",
        "max_turns": 16,
        "max_active_tools": 16,
        "max_parallel_workers": 3,
        "history_keep_turns": 10,
        "max_tokens": 4096,
        "allow_small_model_arg_overrides": False,
    },
    "deep": {
        "tier": "deep",
        "max_turns": 24,
        "max_active_tools": 28,
        "max_parallel_workers": 4,
        "history_keep_turns": 12,
        "max_tokens": 8192,
        "allow_small_model_arg_overrides": False,
    },
}

_TIER_TO_YAML_PROFILE: Dict[str, str] = {
    "compact": "fast_coder",
    "standard": "standard",
    "deep": "reasoning",
}

_MOE_PARAM_RE = re.compile(r"(?:^|[:\-_/\s])(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)\s*b(?=$|[:\-_/\s.])", re.IGNORECASE)
_PARAM_B_RE = re.compile(r"(?:^|[:\-_/\s])e?(\d+(?:\.\d+)?)\s*b(?=$|[:\-_/\s.])", re.IGNORECASE)
_PARAM_M_RE = re.compile(r"(?:^|[:\-_/\s])(\d+(?:\.\d+)?)\s*m(?=$|[:\-_/\s.])", re.IGNORECASE)

_DEEP_MARKER_RE = re.compile(
    r"(?:^|[^a-z0-9])(pro|opus|sonnet|gpt(?:\d+[a-z]*)?|o1|o3|o4|deepseek[-_]r1|deepseek[-_]reasoner|deepseek[-_]v3|qwq|reasoning|thinking|large|ultra|max|flagship)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_STANDARD_MARKER_RE = re.compile(
    r"(?:^|[^a-z0-9])(flash|haiku|medium|standard|turbo|mistral|command-r|claude|gemini|phi4)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_COMPACT_MARKER_RE = re.compile(
    r"(?:^|[^a-z0-9])(mini|tiny|nano|small|lite|micro|smollm|phi3|gemma|llama3\.2)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)

_YAML_CACHE_LOCK = threading.Lock()
_YAML_CACHE: Dict[str, Tuple[int, Dict[str, Any]]] = {}


def _load_model_capabilities(capabilities_path: Optional[Union[str, Path]] = None) -> Tuple[Dict[str, Any], bool]:
    path = Path(capabilities_path) if capabilities_path is not None else _DEFAULT_CAPABILITIES_PATH
    try:
        if not path.is_file():
            return {}, False
        stat = path.stat()
        key = str(path.resolve())
        with _YAML_CACHE_LOCK:
            cached = _YAML_CACHE.get(key)
            if cached and cached[0] == stat.st_mtime_ns:
                return cached[1], True
        raw_text = path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text)
        if parsed is None:
            data, loaded = {}, True
        elif isinstance(parsed, dict):
            data, loaded = parsed, True
        else:
            logger.warning("Ignoring non-mapping model capabilities YAML at '%s'", path)
            return {}, False
        with _YAML_CACHE_LOCK:
            _YAML_CACHE[key] = (stat.st_mtime_ns, data)
        return data, loaded
    except Exception as exc:
        logger.warning("Failed to load model_capabilities.yaml at '%s': %s", path, exc)
        return {}, False


def _extract_parameter_billions(model_name: str) -> Optional[float]:
    if not model_name:
        return None
    candidates: List[float] = []
    for m in _MOE_PARAM_RE.finditer(model_name):
        try:
            candidates.append(float(m.group(1)) * float(m.group(2)))
        except ValueError:
            pass
    for m in _PARAM_B_RE.finditer(model_name):
        try:
            candidates.append(float(m.group(1)))
        except ValueError:
            pass
    if candidates:
        return max(candidates)
    m_small = _PARAM_M_RE.search(model_name)
    if m_small:
        try:
            return round(float(m_small.group(1)) / 1000.0, 4)
        except ValueError:
            return None
    return None


def _is_cloud_gateway_provider() -> bool:
    try:
        from backend.intelligence.model_gateway import ProviderType, model_gateway
        active = model_gateway.config.active_provider
        if active in {ProviderType.OPENAI_COMPATIBLE, ProviderType.ANTHROPIC}:
            return True
        if active == ProviderType.OLLAMA:
            env_provider = os.getenv("DATAPILOT_LLM_PROVIDER", "").strip().lower()
            if env_provider:
                try:
                    return ProviderType(env_provider) in {ProviderType.OPENAI_COMPATIBLE, ProviderType.ANTHROPIC}
                except ValueError:
                    return False
    except Exception as exc:
        logger.debug("Cloud gateway provider check skipped: %s", exc)
    return False


def _parse_positive_int_env(var_name: str) -> Optional[int]:
    raw = os.getenv(var_name)
    if raw is None or not raw.strip():
        return None
    try:
        val = int(raw.strip())
        if val >= 1:
            return val
        logger.warning("Ignoring non-positive %s=%r", var_name, raw)
        return None
    except ValueError:
        logger.warning("Ignoring invalid integer %s=%r", var_name, raw)
        return None


def resolve_model_execution_profile(
    model_name: Optional[str] = None,
    *,
    capabilities_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Dynamically resolve runtime budgets (turns, active tools, worker concurrency,
    history window, token budget) from model name, parameter scale, optional
    model_capabilities.yaml metadata, and environment overrides.
    """
    resolved_name = str(model_name or "").strip()
    if not resolved_name:
        try:
            from backend.intelligence.ollama_service import ollama_service
            resolved_name = str(ollama_service.get_active_model() or ollama_service.DEFAULT_MODEL or "").strip()
        except Exception:
            resolved_name = ""

    caps_data, yaml_loaded = _load_model_capabilities(capabilities_path)
    lower_name = resolved_name.lower()
    param_b = _extract_parameter_billions(lower_name)

    # Optional explicit YAML override table if an operator adds `execution_tiers` or `models`
    yaml_tier_override: Optional[str] = None
    for section_key in ("models", "execution_tiers"):
        section = caps_data.get(section_key)
        if isinstance(section, dict):
            entry = section.get(resolved_name) or section.get(lower_name)
            if isinstance(entry, dict) and entry.get("tier") in _TIER_BUDGETS:
                yaml_tier_override = str(entry["tier"])
                break
            elif isinstance(entry, str) and entry in _TIER_BUDGETS:
                yaml_tier_override = entry
                break

    if yaml_tier_override:
        tier = yaml_tier_override
    elif param_b is not None:
        if param_b <= 4.5:
            tier = "compact"
        elif param_b < 20.0:
            tier = "standard"
        else:
            tier = "deep"
    elif _DEEP_MARKER_RE.search(lower_name):
        tier = "deep"
    elif _STANDARD_MARKER_RE.search(lower_name):
        tier = "standard"
    elif _is_cloud_gateway_provider():
        tier = "standard"
    elif _COMPACT_MARKER_RE.search(lower_name):
        tier = "compact"
    else:
        tier = "compact"

    profile = dict(_TIER_BUDGETS[tier])
    yaml_profile_name = _TIER_TO_YAML_PROFILE[tier]
    yaml_profiles = caps_data.get("profiles") if isinstance(caps_data.get("profiles"), dict) else {}
    yaml_prof = yaml_profiles.get(yaml_profile_name) if isinstance(yaml_profiles.get(yaml_profile_name), dict) else {}

    # Honor optional explicit numeric budget overrides inside YAML profile if present
    for int_key in ("max_turns", "max_active_tools", "max_parallel_workers", "history_keep_turns", "max_tokens"):
        if isinstance(yaml_prof.get(int_key), int) and yaml_prof[int_key] >= 1:
            profile[int_key] = yaml_prof[int_key]

    env_max_turns = _parse_positive_int_env("COPILOT_MAX_TURNS")
    if env_max_turns is not None:
        profile["max_turns"] = env_max_turns

    env_max_tools = _parse_positive_int_env("COPILOT_MAX_ACTIVE_TOOLS")
    if env_max_tools is not None:
        profile["max_active_tools"] = env_max_tools

    profile["model_name"] = resolved_name or "default"
    profile["parameter_billions"] = param_b
    profile["yaml_loaded"] = yaml_loaded
    profile["capability_profile"] = yaml_profile_name
    profile["speed_tier"] = yaml_prof.get("speed_tier") or ("fast" if tier == "compact" else ("reasoning" if tier == "deep" else "standard"))
    profile["thinking_mode"] = bool(yaml_prof.get("thinking_mode", tier == "deep"))
    profile["long_context"] = bool(yaml_prof.get("long_context", tier != "compact"))
    return profile


class SubagentTaskSpec(BaseModel):
    """Specification for an isolated parallel Copilot worker."""

    model_config = ConfigDict(extra="forbid")

    worker_id: Optional[str] = None
    role: str = Field(default="analyst", min_length=1)
    objective: str = Field(min_length=1)
    allow_mutations: bool = False
    workspace_path: Optional[str] = None
    scoped_paths: List[str] = Field(default_factory=list)
    dataset_id: Optional[str] = None
    task_scope: Optional[str] = None
    max_turns: Optional[int] = Field(default=None, ge=1, le=32)
    isolation: Literal["inherit", "worktree"] = "inherit"

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        if "scoped_workspace_path" in copied and "workspace_path" not in copied:
            copied["workspace_path"] = copied.pop("scoped_workspace_path")
        if "target_paths" in copied and "scoped_paths" not in copied:
            copied["scoped_paths"] = copied.pop("target_paths")
        if "worker_isolation" in copied and "isolation" not in copied:
            copied["isolation"] = copied.pop("worker_isolation")
        return copied

    @field_validator("isolation", mode="before")
    @classmethod
    def _normalize_isolation(cls, val: Any) -> str:
        text = str(val or "inherit").strip().lower()
        if text not in {"inherit", "worktree"}:
            raise ValueError("isolation must be 'inherit' or 'worktree'.")
        return text

    @field_validator("role", "objective", mode="before")
    @classmethod
    def _strip_required_str(cls, val: Any) -> str:
        if val is None or not str(val).strip():
            raise ValueError("Field must be a non-empty string.")
        return str(val).strip()

    @field_validator("worker_id", "workspace_path", "dataset_id", "task_scope", mode="before")
    @classmethod
    def _strip_optional_str(cls, val: Any) -> Optional[str]:
        if val is None:
            return None
        text = str(val).strip()
        return text if text else None

    @field_validator("scoped_paths", mode="before")
    @classmethod
    def _normalize_scoped_paths(cls, val: Any) -> List[str]:
        if val is None:
            return []
        if isinstance(val, str):
            val = [val]
        if not isinstance(val, (list, tuple)):
            raise ValueError("scoped_paths must be a list of path strings.")
        cleaned = [str(p).strip() for p in val if p is not None and str(p).strip()]
        return cleaned


@dataclass
class _PreparedWorker:
    index: int
    worker_id: str
    role: str
    objective: str
    effective_mode: Literal["plan", "act"]
    allow_mutations_requested: bool
    worker_workspace: Optional[str]
    scoped_paths: List[str]
    worker_dataset_id: Optional[str]
    task_scope: Optional[str]
    max_turns: int
    sanitized: bool = False
    isolation: Literal["inherit", "worktree"] = "inherit"


class _WorktreeError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _git(args: Sequence[str], cwd: str, *, input_text: Optional[str] = None, timeout: int = 60):
    return run_trusted_helper(
        ["git", *args],
        cwd=cwd,
        text=True,
        input=input_text,
        timeout=timeout,
        check=False,
    )


def _require_git_repo(workspace: Optional[str]) -> str:
    if not workspace:
        raise _WorktreeError("WORKTREE_NO_WORKSPACE", "Worktree isolation requires an authorized workspace path.")
    if shutil.which("git") is None:
        raise _WorktreeError("WORKTREE_GIT_MISSING", "git is not installed; worktree isolation is unavailable.")
    probe = _git(["rev-parse", "--show-toplevel"], workspace)
    if probe.returncode != 0:
        raise _WorktreeError("WORKTREE_NOT_A_REPO", f"Workspace '{workspace}' is not inside a git repository.")
    return probe.stdout.strip()


def _create_worker_worktree(workspace: str, worker_id: str) -> Dict[str, str]:
    repo_root = _require_git_repo(workspace)
    head = _git(["rev-parse", "HEAD"], repo_root)
    if head.returncode != 0:
        raise _WorktreeError("WORKTREE_NO_HEAD", "Repository has no commit to branch a worktree from.")
    base = head.stdout.strip()
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "-", worker_id)[:40] or "worker"
    suffix = uuid.uuid4().hex[:8]
    branch = f"datapilot-subagent-{safe_id}-{suffix}"
    path = os.path.join(tempfile.gettempdir(), "datapilot-worktrees", f"{safe_id}-{suffix}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    add = _git(["worktree", "add", "-b", branch, path, base], repo_root)
    if add.returncode != 0:
        raise _WorktreeError("WORKTREE_CREATE_FAILED", add.stderr.strip() or "git worktree add failed.")

    workspace_rel = os.path.relpath(workspace, repo_root)
    effective = path
    if not workspace_rel.startswith(".."):
        effective = os.path.join(path, workspace_rel)
        os.makedirs(effective, exist_ok=True)
    return {"path": path, "repo_root": repo_root, "base": base, "branch": branch, "workspace": effective}


def _worktree_patch(info: Dict[str, str]) -> str:
    staged = _git(["add", "-A"], info["path"])
    if staged.returncode != 0:
        raise _WorktreeError("WORKTREE_DIFF_FAILED", staged.stderr.strip() or "git add failed inside worktree.")
    diff = _git(["diff", "--cached", "--binary", info["base"], "--"], info["path"], timeout=120)
    if diff.returncode != 0:
        raise _WorktreeError("WORKTREE_DIFF_FAILED", diff.stderr.strip() or "git diff failed inside worktree.")
    return diff.stdout


def _apply_worktree_patch(info: Dict[str, str], patch: str) -> Tuple[bool, str]:
    if not patch.strip():
        return True, "no changes"
    check = _git(["apply", "--check", "--binary", "--whitespace=nowarn", "-"], info["repo_root"], input_text=patch)
    if check.returncode != 0:
        return False, check.stderr.strip() or "patch does not apply cleanly"
    applied = _git(["apply", "--binary", "--whitespace=nowarn", "-"], info["repo_root"], input_text=patch)
    if applied.returncode != 0:
        return False, applied.stderr.strip() or "git apply failed"
    return True, "applied"


def _remove_worktree(info: Dict[str, str]) -> None:
    _git(["worktree", "remove", "--force", info["path"]], info["repo_root"])
    _git(["branch", "-D", info["branch"]], info["repo_root"])


def _sanitize_for_llm(text: str, *, field: str = "subagent_dispatch") -> str:
    """Defense-in-depth sanitization of worker instructions before LLM dispatch."""
    if not text:
        return ""
    from backend.governance.pii_sanitizer import pii_vault

    secret_safe = redact_secrets(str(text))
    sanitized, _ = pii_vault.tokenize_text(secret_safe, field=field)
    return sanitized


def _normalize_candidate_path(path_str: str, base_dir: Optional[str] = None) -> str:
    clean = clean_windows_path(path_str)
    if not clean:
        raise SecurityContainmentError("INVALID_PATH", "Path cannot be empty.", clean)
    p = Path(clean)
    if not p.is_absolute():
        anchor = clean_windows_path(base_dir) if base_dir else str(Path.cwd())
        p = Path(anchor) / p
    if p.exists():
        return resolve_canonical_path(str(p))
    ancestor = p
    tail_parts: List[str] = []
    while not ancestor.exists():
        tail_parts.append(ancestor.name)
        parent = ancestor.parent
        if parent == ancestor:
            return os.path.normpath(os.path.abspath(str(p)))
        ancestor = parent
    canon_ancestor = resolve_canonical_path(str(ancestor))
    tail_parts.reverse()
    return os.path.normpath(os.path.join(canon_ancestor, *tail_parts))


def _is_contained_allowing_virtual(target: str, root: str) -> bool:
    if os.path.exists(root):
        return is_path_contained(target, root)
    norm_target = _normalize_candidate_path(target)
    norm_root = _normalize_candidate_path(root)
    return _check_containment_normalized(norm_target, norm_root)


def _paths_overlap(path_a: str, path_b: str) -> bool:
    norm_a = _normalize_candidate_path(path_a)
    norm_b = _normalize_candidate_path(path_b)
    return _check_containment_normalized(norm_a, norm_b) or _check_containment_normalized(norm_b, norm_a)


def _clone_dataframe_for_worker(df: Optional[pd.DataFrame], *, mutating: bool) -> Optional[pd.DataFrame]:
    if not isinstance(df, pd.DataFrame):
        return None
    if mutating:
        return df.copy(deep=True)
    # Read-only workers only need an isolated pandas wrapper.  A deep copy here
    # duplicated every column before the worker had selected what it needed.
    return df.copy(deep=False)


def _summarize_artifacts(raw_artifacts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    for idx, art in enumerate(raw_artifacts):
        if not isinstance(art, dict):
            continue
        item: Dict[str, Any] = {
            "index": idx,
            "keys": sorted(k for k in art.keys() if k != "updated_df" and art[k] is not None),
        }
        if art.get("title"):
            item["title"] = str(art["title"])[:160]
        if art.get("type"):
            item["type"] = str(art["type"])
        table = art.get("table")
        if isinstance(table, dict):
            item["table_rows"] = table.get("row_count") or len(table.get("rows") or [])
            item["table_columns"] = list(table.get("columns") or [])[:20]
        if isinstance(art.get("chart"), dict):
            item["has_chart"] = True
        if isinstance(art.get("code"), str):
            item["code_lines"] = len(art["code"].splitlines())
        if art.get("receipt_id"):
            item["receipt_id"] = art["receipt_id"]
        if art.get("report_url"):
            item["report_url"] = art["report_url"]
        summaries.append(item)
    return summaries


def _build_worker_prompt(w: _PreparedWorker) -> str:
    safe_role = w.role if w.sanitized else _sanitize_for_llm(w.role, field="subagent_role")
    safe_objective = w.objective if w.sanitized else _sanitize_for_llm(w.objective, field="subagent_objective")
    safe_scope = w.task_scope if (w.sanitized or not w.task_scope) else _sanitize_for_llm(w.task_scope, field="subagent_scope")
    lines = [
        f"Subagent Role: {safe_role}",
        f"Worker ID: {w.worker_id}",
        f"Execution Mode: {w.effective_mode.upper()} ({'read-only analysis' if w.effective_mode == 'plan' else 'authorized scoped execution'})",
    ]
    if w.worker_workspace:
        lines.append(f"Authorized Workspace Scope: {w.worker_workspace}")
    if w.scoped_paths:
        lines.append("Scoped Target Paths: " + ", ".join(w.scoped_paths))
    if safe_scope:
        lines.append(f"Task Scope: {safe_scope}")
    lines.append(f"Objective: {safe_objective}")
    lines.append("Stay strictly within your assigned scope and return concise findings grounded only in observed tool outputs.")
    return "\n".join(lines)


def _build_batch_summary(workers: List[Dict[str, Any]], errors: List[str]) -> str:
    if not workers and errors:
        return "; ".join(errors)
    lines: List[str] = []
    for w in workers:
        wid = w.get("worker_id", "worker")
        role = w.get("role", "analyst")
        status = w.get("status", "UNKNOWN")
        if w.get("ok"):
            snippet = str(w.get("answer") or "").strip().replace("\n", " ")[:220]
            if not snippet:
                snippet = f"Completed with {w.get('tool_calls_count', 0)} tool call(s)."
            lines.append(f"[{wid} | {role} | {status}] {snippet}")
        else:
            err = str(w.get("error") or w.get("error_code") or "Failed").strip()
            lines.append(f"[{wid} | {role} | {status}] ERROR: {err}")
    return "\n".join(lines)


class SubagentRunner:
    """Executes 1..4 isolated CopilotReActAgent workers in parallel with strict safety scoping."""

    def __init__(self, catalog: Optional[Any] = None) -> None:
        self.catalog = catalog
        self._runs_lock = threading.Lock()
        self._runs: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _serialize_run(run: Dict[str, Any]) -> Dict[str, Any]:
        workers_dict = run.get("workers") or {}
        return {
            "run_id": run["run_id"],
            "parent_task_id": run.get("parent_task_id"),
            "mode": run.get("mode"),
            "model": run.get("model"),
            "status": run.get("status"),
            "cancel_requested": bool(run.get("cancel_requested", False)),
            "started_at": run.get("started_at"),
            "finished_at": run.get("finished_at"),
            "latency_ms": run.get("latency_ms"),
            "workers_count": len(workers_dict),
            "workers": [dict(w) for w in workers_dict.values()],
            "summary": run.get("summary") or "",
            "errors": list(run.get("errors") or []),
        }

    def list_runs(self, *, include_completed: bool = True) -> List[Dict[str, Any]]:
        """List active (and optionally completed/cancelled) subagent runs."""
        with self._runs_lock:
            runs = [
                self._serialize_run(r)
                for r in self._runs.values()
                if include_completed or r.get("status") == "running"
            ]
        return runs

    def get_run_status(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Return serialized status snapshot for a tracked subagent run."""
        if not isinstance(run_id, str) or not run_id.strip():
            return None
        key = run_id.strip()
        with self._runs_lock:
            run = self._runs.get(key)
            return self._serialize_run(run) if run is not None else None

    def cancel_run(self, run_id: str) -> Dict[str, Any]:
        """Signal cooperative cancellation for a running subagent batch."""
        if not isinstance(run_id, str) or not run_id.strip():
            return {
                "ok": False,
                "error_code": "SUBAGENT_RUN_NOT_FOUND",
                "error": "run_id must be a non-empty string.",
            }
        key = run_id.strip()
        with self._runs_lock:
            run = self._runs.get(key)
            if run is None:
                return {
                    "ok": False,
                    "error_code": "SUBAGENT_RUN_NOT_FOUND",
                    "error": f"Subagent run '{key}' not found.",
                }
            if run.get("status") != "running":
                return {
                    "ok": True,
                    "already_finished": True,
                    **self._serialize_run(run),
                }
            run["cancel_requested"] = True
            cancel_ev = run.get("cancel_event")
            if isinstance(cancel_ev, threading.Event):
                cancel_ev.set()
            summary = self._serialize_run(run)
        return {
            "ok": True,
            "cancel_requested": True,
            **summary,
        }

    def send_message(self, run_id: str, message: str) -> Dict[str, Any]:
        """Thread-safely queue a steering/context message for a tracked subagent run."""
        if not isinstance(run_id, str) or not run_id.strip():
            return {
                "ok": False,
                "error_code": "SUBAGENT_RUN_NOT_FOUND",
                "error": "run_id must be a non-empty string.",
            }
        if not isinstance(message, str) or not message.strip():
            return {
                "ok": False,
                "error_code": "INVALID_ARGUMENTS",
                "error": "message must be a non-empty string.",
            }
        key = run_id.strip()
        clean_msg = redact_secrets(message.strip())[:4000]
        entry: Dict[str, Any] = {
            "message_id": f"msg_{uuid.uuid4().hex[:10]}",
            "run_id": key,
            "message": clean_msg,
            "sent_at": self._utc_now_iso(),
        }
        with self._runs_lock:
            run = self._runs.get(key)
            if run is None:
                return {
                    "ok": False,
                    "error_code": "SUBAGENT_RUN_NOT_FOUND",
                    "error": f"Subagent run '{key}' not found.",
                }
            inbox = run.setdefault("messages", [])
            if len(inbox) >= 100:
                return {
                    "ok": False,
                    "error_code": "MESSAGE_QUEUE_FULL",
                    "error": f"Subagent run '{key}' message queue reached capacity (100).",
                }
            inbox.append(entry)
            pending_count = len(inbox)
            run_status = run.get("status")
        return {
            "ok": True,
            "action": "send_message",
            "run_id": key,
            "run_status": run_status,
            "already_finished": run_status != "running",
            "queued": True,
            "pending_messages": pending_count,
            "message": dict(entry),
        }

    def drain_messages(self, run_id: str) -> List[Dict[str, Any]]:
        """Atomically drain and return all queued messages for a subagent run."""
        if not isinstance(run_id, str) or not run_id.strip():
            return []
        key = run_id.strip()
        with self._runs_lock:
            run = self._runs.get(key)
            if run is None:
                return []
            inbox = run.get("messages")
            if not inbox:
                return []
            drained = [dict(m) for m in inbox]
            inbox.clear()
        return drained

    def _prepare_workers(
        self,
        tasks: Sequence[Union[SubagentTaskSpec, Dict[str, Any]]],
        *,
        parent_mode: Literal["plan", "act"],
        parent_workspace: Optional[str],
        parent_dataset_id: Optional[str],
        profile: Dict[str, Any],
        max_turns_per_worker: Optional[int],
    ) -> Tuple[List[_PreparedWorker], Optional[Dict[str, Any]]]:
        if not isinstance(tasks, (list, tuple)):
            return [], {
                "ok": False,
                "status": "FAILED",
                "error_code": "INVALID_TASK_BATCH",
                "workers": [],
                "summary": "tasks must be a sequence of SubagentTaskSpec items.",
                "errors": ["tasks must be a sequence of SubagentTaskSpec items."],
            }

        if len(tasks) == 0:
            msg = "At least 1 subagent task is required (max 4)."
            return [], {
                "ok": False,
                "status": "FAILED",
                "error_code": "EMPTY_TASKS",
                "workers": [],
                "summary": msg,
                "errors": [msg],
            }

        if len(tasks) > HARD_MAX_WORKERS:
            msg = f"Requested {len(tasks)} parallel workers, exceeding hard limit of {HARD_MAX_WORKERS}."
            return [], {
                "ok": False,
                "status": "FAILED",
                "error_code": "TOO_MANY_WORKERS",
                "workers": [],
                "summary": msg,
                "errors": [msg],
            }

        specs: List[SubagentTaskSpec] = []
        for idx, raw_task in enumerate(tasks):
            try:
                spec = raw_task if isinstance(raw_task, SubagentTaskSpec) else SubagentTaskSpec.model_validate(raw_task)
                specs.append(spec)
            except Exception as exc:
                msg = f"Invalid SubagentTaskSpec at index {idx}: {exc}"
                return [], {
                    "ok": False,
                    "status": "FAILED",
                    "error_code": "INVALID_TASK_SPEC",
                    "workers": [],
                    "summary": msg,
                    "errors": [msg],
                }

        seen_ids: set[str] = set()
        prepared: List[_PreparedWorker] = []
        tier_turn_cap = int(profile["max_turns"])
        if max_turns_per_worker is not None:
            tier_turn_cap = min(tier_turn_cap, max(1, int(max_turns_per_worker)))

        canon_parent_ws: Optional[str] = None
        if parent_workspace:
            try:
                canon_parent_ws = _normalize_candidate_path(parent_workspace)
            except SecurityContainmentError as exc:
                return [], {
                    "ok": False,
                    "status": "FAILED",
                    "error_code": exc.code,
                    "workers": [],
                    "summary": exc.message,
                    "errors": [exc.message],
                }

        for idx, spec in enumerate(specs):
            wid = spec.worker_id or f"worker_{idx + 1}"
            if wid in seen_ids:
                msg = f"Duplicate worker_id '{wid}' in subagent batch."
                return [], {
                    "ok": False,
                    "status": "FAILED",
                    "error_code": "DUPLICATE_WORKER_ID",
                    "workers": [],
                    "summary": msg,
                    "errors": [msg],
                }
            seen_ids.add(wid)

            effective_mode: Literal["plan", "act"] = (
                "act" if (parent_mode == "act" and spec.allow_mutations) else "plan"
            )

            worker_ws = canon_parent_ws
            if spec.workspace_path:
                try:
                    candidate_ws = _normalize_candidate_path(spec.workspace_path, base_dir=canon_parent_ws)
                except SecurityContainmentError as exc:
                    return [], {
                        "ok": False,
                        "status": "FAILED",
                        "error_code": exc.code,
                        "workers": [],
                        "summary": exc.message,
                        "errors": [exc.message],
                    }
                if canon_parent_ws and not _is_contained_allowing_virtual(candidate_ws, canon_parent_ws):
                    msg = f"Worker '{wid}' workspace '{spec.workspace_path}' escapes authorized parent workspace."
                    return [], {
                        "ok": False,
                        "status": "FAILED",
                        "error_code": "WORKSPACE_ESCAPE",
                        "workers": [],
                        "summary": msg,
                        "errors": [msg],
                    }
                worker_ws = candidate_ws

            resolved_scoped_paths: List[str] = []
            for sp in spec.scoped_paths:
                try:
                    resolved_sp = _normalize_candidate_path(sp, base_dir=worker_ws)
                except SecurityContainmentError as exc:
                    return [], {
                        "ok": False,
                        "status": "FAILED",
                        "error_code": exc.code,
                        "workers": [],
                        "summary": exc.message,
                        "errors": [exc.message],
                    }
                if worker_ws and not _is_contained_allowing_virtual(resolved_sp, worker_ws):
                    msg = f"Worker '{wid}' scoped path '{sp}' escapes worker workspace boundary."
                    return [], {
                        "ok": False,
                        "status": "FAILED",
                        "error_code": "WORKSPACE_ESCAPE",
                        "workers": [],
                        "summary": msg,
                        "errors": [msg],
                    }
                resolved_scoped_paths.append(resolved_sp)

            worker_turns = min(tier_turn_cap, spec.max_turns) if spec.max_turns is not None else tier_turn_cap
            if spec.isolation == "worktree":
                try:
                    _require_git_repo(worker_ws or canon_parent_ws)
                except _WorktreeError as exc:
                    msg = f"Worker '{wid}': {exc.message}"
                    return [], {
                        "ok": False,
                        "status": "FAILED",
                        "error_code": exc.code,
                        "workers": [],
                        "summary": msg,
                        "errors": [msg],
                    }
            safe_role = _sanitize_for_llm(spec.role, field="subagent_role")
            safe_objective = _sanitize_for_llm(spec.objective, field="subagent_objective")
            safe_scope = _sanitize_for_llm(spec.task_scope, field="subagent_scope") if spec.task_scope else None
            prepared.append(
                _PreparedWorker(
                    index=idx,
                    worker_id=wid,
                    role=safe_role,
                    objective=safe_objective,
                    effective_mode=effective_mode,
                    allow_mutations_requested=spec.allow_mutations,
                    worker_workspace=worker_ws,
                    scoped_paths=resolved_scoped_paths,
                    worker_dataset_id=spec.dataset_id or parent_dataset_id,
                    task_scope=safe_scope,
                    max_turns=max(1, worker_turns),
                    sanitized=True,
                    isolation=spec.isolation,
                )
            )

        # Safety invariant: when multiple mutating ACT workers run concurrently,
        # reject overlapping workspace paths or unscoped shared dataset mutations.
        mutating_workers = [w for w in prepared if w.effective_mode == "act"]
        if len(mutating_workers) >= 2:
            for i in range(len(mutating_workers)):
                wa = mutating_workers[i]
                paths_a = wa.scoped_paths if wa.scoped_paths else ([wa.worker_workspace] if wa.worker_workspace else [])
                for j in range(i + 1, len(mutating_workers)):
                    wb = mutating_workers[j]
                    paths_b = wb.scoped_paths if wb.scoped_paths else ([wb.worker_workspace] if wb.worker_workspace else [])

                    if paths_a and paths_b:
                        both_isolated = wa.isolation == "worktree" and wb.isolation == "worktree"
                        for pa in paths_a:
                            for pb in paths_b:
                                if _paths_overlap(pa, pb) and not both_isolated:
                                    msg = (
                                        f"Mutating workers '{wa.worker_id}' and '{wb.worker_id}' have overlapping "
                                        f"workspace scopes ('{pa}' vs '{pb}'). Only non-overlapping paths, scoped tasks, "
                                        f"or worktree isolation are permitted."
                                    )
                                    return [], {
                                        "ok": False,
                                        "status": "FAILED",
                                        "error_code": "OVERLAPPING_MUTATION_SCOPE",
                                        "workers": [],
                                        "summary": msg,
                                        "errors": [msg],
                                    }
                    elif not paths_a and not paths_b and wa.worker_dataset_id == wb.worker_dataset_id:
                        scopes_distinct = bool(wa.task_scope and wb.task_scope and wa.task_scope != wb.task_scope)
                        if not scopes_distinct:
                            msg = (
                                f"Mutating workers '{wa.worker_id}' and '{wb.worker_id}' target the same unscoped "
                                f"dataset '{wa.worker_dataset_id or 'active_dataset'}'. Provide distinct task_scope or dataset_id."
                            )
                            return [], {
                                "ok": False,
                                "status": "FAILED",
                                "error_code": "OVERLAPPING_MUTATION_SCOPE",
                                "workers": [],
                                "summary": msg,
                                "errors": [msg],
                            }

        return prepared, None

    def _execute_single_worker(
        self,
        w: _PreparedWorker,
        *,
        df: Optional[pd.DataFrame],
        dataset_name: Optional[str],
        source_authorization: Optional[str],
        model: Optional[str],
        profile: Dict[str, Any],
        cancel_check: Optional[Callable[[], bool]],
        emit_event: Callable[[Dict[str, Any]], None],
        context_references: Optional[List[Dict[str, Any]]],
        parent_task_id: Optional[str],
    ) -> Dict[str, Any]:
        from backend.agent.copilot_agent import CopilotReActAgent
        from backend.agent.copilot_tools import CopilotToolContext

        t0 = time.time()
        if callable(cancel_check) and cancel_check():
            emit_event({
                "type": "subagent_failed",
                "worker_id": w.worker_id,
                "role": w.role,
                "status": "CANCELLED",
                "mode": w.effective_mode,
                "error_code": "CANCELLED",
                "error": "Execution cancelled before worker start.",
            })
            return {
                "worker_id": w.worker_id,
                "role": w.role,
                "objective": w.objective,
                "mode": w.effective_mode,
                "ok": False,
                "status": "CANCELLED",
                "decision": "cancelled",
                "answer": "",
                "response": "",
                "workspace_path": w.worker_workspace,
                "scoped_paths": list(w.scoped_paths),
                "dataset_id": w.worker_dataset_id,
                "mutated_dataset_id": None,
                "tool_calls": [],
                "tool_calls_count": 0,
                "artifacts": [],
                "artifact_summaries": [],
                "proposed_tool_calls": [],
                "model_used": profile["model_name"],
                "metrics": {},
                "latency_ms": 0.0,
                "error_code": "CANCELLED",
                "error": "Execution cancelled before worker start.",
            }

        emit_event({
            "type": "subagent_started",
            "worker_id": w.worker_id,
            "role": w.role,
            "objective": w.objective,
            "mode": w.effective_mode,
            "workspace_path": w.worker_workspace,
            "max_turns": w.max_turns,
        })

        worktree_info: Optional[Dict[str, str]] = None
        try:
            cloned_df = _clone_dataframe_for_worker(df, mutating=(w.effective_mode == "act"))
            worker_task_id = f"{parent_task_id or 'subagent'}_{w.worker_id}_{uuid.uuid4().hex[:6]}"
            from backend.core.session_context import use_session
            from backend.agent.permissions import workspace_registry

            effective_workspace = w.worker_workspace
            effective_scoped = list(w.scoped_paths)
            if w.isolation == "worktree":
                worktree_info = _create_worker_worktree(w.worker_workspace, w.worker_id)
                effective_workspace = worktree_info["workspace"]
                effective_scoped = []
                for sp in w.scoped_paths:
                    rel = os.path.relpath(sp, w.worker_workspace) if w.worker_workspace else None
                    effective_scoped.append(
                        os.path.join(effective_workspace, rel) if rel and not rel.startswith("..") else effective_workspace
                    )

            worker_ctx = CopilotToolContext(
                mode=w.effective_mode,
                dataset_id=w.worker_dataset_id,
                df=cloned_df,
                dataset_name=dataset_name,
                workspace_root=effective_workspace,
                source_authorization=source_authorization,
                task_id=worker_task_id,
                context_references=list(context_references or []),
            )
            worker_agent = CopilotReActAgent(
                catalog=self.catalog,
                max_turns=w.max_turns,
                max_active_tools=int(profile["max_active_tools"]),
            )
            prompt_worker = replace(w, worker_workspace=effective_workspace, scoped_paths=effective_scoped) if worktree_info else w
            worker_prompt = _build_worker_prompt(prompt_worker)
            # Isolate each concurrent worker's active workspace/dataset so parallel
            # subagents never clobber the shared registry singletons.
            with use_session(f"subagent:{worker_task_id}"):
                try:
                    if effective_workspace:
                        workspace_registry.authorize_workspace(effective_workspace)
                        workspace_registry.set_active_workspace(effective_workspace)
                except Exception:
                    logger.debug("[subagent_runner] worker workspace activation skipped for %s", w.worker_id)
                raw_res = worker_agent.run(
                    query=worker_prompt,
                    ctx=worker_ctx,
                    model=model,
                    max_turns=w.max_turns,
                    cancel_check=cancel_check,
                )

            latency_ms = round((time.time() - t0) * 1000.0, 2)
            status = str(raw_res.get("status") or "FAILED").upper()
            err_code = raw_res.get("error_code")
            err_msg = raw_res.get("error")
            if err_code == "NO_FINAL_EVENT" and callable(cancel_check) and cancel_check():
                status = "CANCELLED"
                err_code = "CANCELLED"
                err_msg = "Execution cancelled by user."

            worker_ok = status in {"SUCCEEDED", "AWAITING_APPROVAL"}
            tool_logs = list(raw_res.get("tool_calls") or [])
            raw_artifacts = list(raw_res.get("artifacts") if isinstance(raw_res.get("artifacts"), list) else (worker_ctx.artifacts or []))
            art_summaries = _summarize_artifacts(raw_artifacts)
            answer = str(raw_res.get("answer") or raw_res.get("response") or "").strip()

            result_entry: Dict[str, Any] = {
                "worker_id": w.worker_id,
                "role": w.role,
                "objective": w.objective,
                "mode": w.effective_mode,
                "ok": worker_ok,
                "status": status,
                "decision": raw_res.get("decision") or ("execute" if worker_ok else "error"),
                "answer": answer,
                "response": answer,
                "workspace_path": w.worker_workspace,
                "scoped_paths": list(w.scoped_paths),
                "isolation": w.isolation,
                "worktree": worktree_info,
                "dataset_id": w.worker_dataset_id,
                "mutated_dataset_id": raw_res.get("mutated_dataset_id") or worker_ctx.mutated_dataset_id,
                "tool_calls": tool_logs,
                "tool_calls_count": len(tool_logs),
                "artifacts": raw_artifacts,
                "artifact_summaries": art_summaries,
                "proposed_tool_calls": list(raw_res.get("proposed_tool_calls") or []),
                "model_used": raw_res.get("model_used") or profile["model_name"],
                "metrics": raw_res.get("metrics") or {},
                "latency_ms": raw_res.get("latency_ms") or latency_ms,
                "error_code": err_code,
                "error": err_msg,
            }

            if worker_ok:
                emit_event({
                    "type": "subagent_completed",
                    "worker_id": w.worker_id,
                    "role": w.role,
                    "status": status,
                    "mode": w.effective_mode,
                    "tool_calls_count": len(tool_logs),
                    "artifacts_count": len(art_summaries),
                    "latency_ms": result_entry["latency_ms"],
                })
            else:
                emit_event({
                    "type": "subagent_failed",
                    "worker_id": w.worker_id,
                    "role": w.role,
                    "status": status,
                    "mode": w.effective_mode,
                    "error_code": err_code or "WORKER_FAILED",
                    "error": err_msg or "Subagent worker failed.",
                    "latency_ms": result_entry["latency_ms"],
                })
            return result_entry

        except _WorktreeError as exc:
            if worktree_info:
                _remove_worktree(worktree_info)
            emit_event({
                "type": "subagent_failed",
                "worker_id": w.worker_id,
                "role": w.role,
                "status": "FAILED",
                "mode": w.effective_mode,
                "error_code": exc.code,
                "error": exc.message,
            })
            return {
                "worker_id": w.worker_id,
                "role": w.role,
                "objective": w.objective,
                "mode": w.effective_mode,
                "ok": False,
                "status": "FAILED",
                "decision": "error",
                "answer": "",
                "response": "",
                "workspace_path": w.worker_workspace,
                "scoped_paths": list(w.scoped_paths),
                "isolation": w.isolation,
                "dataset_id": w.worker_dataset_id,
                "mutated_dataset_id": None,
                "tool_calls": [],
                "tool_calls_count": 0,
                "artifacts": [],
                "artifact_summaries": [],
                "proposed_tool_calls": [],
                "model_used": profile["model_name"],
                "metrics": {},
                "latency_ms": round((time.time() - t0) * 1000.0, 2),
                "error_code": exc.code,
                "error": exc.message,
            }

        except Exception as exc:
            if worktree_info:
                _remove_worktree(worktree_info)
            latency_ms = round((time.time() - t0) * 1000.0, 2)
            logger.exception("[subagent_runner] worker=%s failed with unhandled exception", w.worker_id)
            err_msg = str(exc) or type(exc).__name__
            emit_event({
                "type": "subagent_failed",
                "worker_id": w.worker_id,
                "role": w.role,
                "status": "FAILED",
                "mode": w.effective_mode,
                "error_code": "WORKER_EXCEPTION",
                "error": err_msg,
                "latency_ms": latency_ms,
            })
            return {
                "worker_id": w.worker_id,
                "role": w.role,
                "objective": w.objective,
                "mode": w.effective_mode,
                "ok": False,
                "status": "FAILED",
                "decision": "error",
                "answer": "",
                "response": "",
                "workspace_path": w.worker_workspace,
                "scoped_paths": list(w.scoped_paths),
                "dataset_id": w.worker_dataset_id,
                "mutated_dataset_id": None,
                "tool_calls": [],
                "tool_calls_count": 0,
                "artifacts": [],
                "artifact_summaries": [],
                "proposed_tool_calls": [],
                "model_used": profile["model_name"],
                "metrics": {},
                "latency_ms": latency_ms,
                "error_code": "WORKER_EXCEPTION",
                "error": err_msg,
            }

    def run_parallel(
        self,
        tasks: Sequence[Union[SubagentTaskSpec, Dict[str, Any]]],
        *,
        parent_mode: Literal["plan", "act"] = "plan",
        mode: Optional[str] = None,
        df: Optional[pd.DataFrame] = None,
        dataset_id: Optional[str] = None,
        dataset_name: Optional[str] = None,
        workspace_path: Optional[str] = None,
        source_authorization: Optional[str] = None,
        model: Optional[str] = None,
        max_turns_per_worker: Optional[int] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        on_worker_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        context_references: Optional[List[Dict[str, Any]]] = None,
        parent_task_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute 1..4 isolated worker agents concurrently in fresh contexts."""
        start_time = time.time()
        raw_parent_mode = mode if mode is not None else parent_mode
        normalized_parent_mode: Literal["plan", "act"] = (
            "act" if str(raw_parent_mode or "plan").strip().lower() == "act" else "plan"
        )

        if callable(cancel_check) and cancel_check():
            return {
                "ok": False,
                "status": "CANCELLED",
                "error_code": "CANCELLED",
                "workers": [],
                "summary": "Subagent execution cancelled before start.",
                "errors": ["Execution cancelled before start."],
            }

        profile = resolve_model_execution_profile(model)
        prepared, err_payload = self._prepare_workers(
            tasks,
            parent_mode=normalized_parent_mode,
            parent_workspace=workspace_path,
            parent_dataset_id=dataset_id,
            profile=profile,
            max_turns_per_worker=max_turns_per_worker,
        )
        if err_payload is not None:
            err_payload["model_profile"] = profile
            return err_payload

        run_id = f"sub_{uuid.uuid4().hex[:10]}"
        cancel_event = threading.Event()
        run_record: Dict[str, Any] = {
            "run_id": run_id,
            "parent_task_id": parent_task_id,
            "mode": normalized_parent_mode,
            "model": profile["model_name"],
            "status": "running",
            "cancel_requested": False,
            "cancel_event": cancel_event,
            "started_at": self._utc_now_iso(),
            "finished_at": None,
            "latency_ms": None,
            "summary": "",
            "errors": [],
            "messages": [],
            "workers": {
                w.worker_id: {
                    "worker_id": w.worker_id,
                    "role": w.role,
                    "objective": w.objective,
                    "mode": w.effective_mode,
                    "status": "pending",
                    "workspace_path": w.worker_workspace,
                    "scoped_paths": list(w.scoped_paths),
                    "max_turns": w.max_turns,
                    "tool_calls_count": 0,
                    "started_at": None,
                    "finished_at": None,
                    "error_code": None,
                    "error": None,
                }
                for w in prepared
            },
        }
        with self._runs_lock:
            if len(self._runs) >= 100:
                completed_keys = [k for k, v in self._runs.items() if v.get("status") != "running"]
                for k in completed_keys[: max(1, len(self._runs) - 99)]:
                    self._runs.pop(k, None)
            self._runs[run_id] = run_record

        def _combined_cancel_check() -> bool:
            if cancel_event.is_set():
                return True
            return bool(callable(cancel_check) and cancel_check())

        event_lock = threading.Lock()

        def _emit(ev: Dict[str, Any]) -> None:
            wid = ev.get("worker_id")
            ev_type = ev.get("type")
            if wid:
                with self._runs_lock:
                    w_state = run_record["workers"].get(wid)
                    if w_state is not None:
                        if ev_type == "subagent_started":
                            w_state["status"] = "running"
                            w_state["started_at"] = self._utc_now_iso()
                        elif ev_type == "subagent_completed":
                            w_state["status"] = str(ev.get("status") or "SUCCEEDED")
                            w_state["tool_calls_count"] = int(ev.get("tool_calls_count", 0) or 0)
                            w_state["finished_at"] = self._utc_now_iso()
                        elif ev_type == "subagent_failed":
                            w_state["status"] = str(ev.get("status") or "FAILED")
                            w_state["error_code"] = ev.get("error_code")
                            w_state["error"] = ev.get("error")
                            w_state["finished_at"] = self._utc_now_iso()
            if not callable(on_worker_event):
                return
            payload = {**ev, "run_id": run_id, "timestamp": time.time()}
            with event_lock:
                try:
                    on_worker_event(payload)
                except Exception as cb_exc:
                    logger.warning("[subagent_runner] on_worker_event callback error: %s", cb_exc)

        pool_size = max(1, min(len(prepared), int(profile["max_parallel_workers"]), HARD_MAX_WORKERS))
        results_by_idx: Dict[int, Dict[str, Any]] = {}
        final_status = "FAILED"
        summary = ""
        errors: List[str] = []

        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=pool_size,
                thread_name_prefix="datapilot_subagent",
            ) as executor:
                future_to_worker = {
                    executor.submit(
                        self._execute_single_worker,
                        w,
                        df=df,
                        dataset_name=dataset_name,
                        source_authorization=source_authorization,
                        model=model,
                        profile=profile,
                        cancel_check=_combined_cancel_check,
                        emit_event=_emit,
                        context_references=context_references,
                        parent_task_id=parent_task_id,
                    ): w
                    for w in prepared
                }
                for fut in concurrent.futures.as_completed(future_to_worker):
                    w = future_to_worker[fut]
                    try:
                        results_by_idx[w.index] = fut.result()
                    except Exception as exc:
                        results_by_idx[w.index] = {
                            "worker_id": w.worker_id,
                            "role": w.role,
                            "objective": w.objective,
                            "mode": w.effective_mode,
                            "ok": False,
                            "status": "FAILED",
                            "decision": "error",
                            "answer": "",
                            "response": "",
                            "tool_calls": [],
                            "tool_calls_count": 0,
                            "artifacts": [],
                            "artifact_summaries": [],
                            "error_code": "FUTURE_FAILURE",
                            "error": str(exc),
                        }

            ordered_workers = [results_by_idx[i] for i in range(len(prepared))]
            # Isolated workers merge back only after the whole wave completes:
            # a clean, ordered patch apply preserves deterministic semantics.
            for w_res in ordered_workers:
                wt = w_res.get("worktree")
                if not wt:
                    continue
                if not w_res.get("ok"):
                    _remove_worktree(wt)
                    w_res.pop("worktree", None)
                    w_res["merge_status"] = "discarded"
                    continue
                try:
                    patch = _worktree_patch(wt)
                    applied, detail = _apply_worktree_patch(wt, patch)
                except _WorktreeError as exc:
                    applied, detail = False, exc.message
                if applied:
                    _remove_worktree(wt)
                    w_res.pop("worktree", None)
                    w_res["merge_status"] = "applied" if patch.strip() else "no_changes"
                else:
                    w_res["ok"] = False
                    w_res["status"] = "FAILED"
                    w_res["error_code"] = "MERGE_CONFLICT"
                    w_res["error"] = (
                        f"Isolated worktree changes could not be merged into the workspace: {detail}. "
                        f"Isolated copy preserved at {wt['path']}."
                    )
                    w_res["merge_status"] = "conflict"
                    w_res["worktree_path"] = wt["path"]
                    emit_event({
                        "type": "subagent_failed",
                        "worker_id": w_res["worker_id"],
                        "role": w_res["role"],
                        "status": "FAILED",
                        "mode": w_res["mode"],
                        "error_code": "MERGE_CONFLICT",
                        "error": w_res["error"],
                    })

            for w_res in ordered_workers:
                if not w_res.get("ok"):
                    err_detail = w_res.get("error") or w_res.get("error_code") or "Worker failed"
                    errors.append(f"[{w_res['worker_id']}] {err_detail}")

            total_latency_ms = round((time.time() - start_time) * 1000.0, 2)
            summary = _build_batch_summary(ordered_workers, errors)
            all_cancelled = bool(ordered_workers) and all(w.get("status") == "CANCELLED" for w in ordered_workers)
            if cancel_event.is_set() and all_cancelled:
                final_status = "CANCELLED"
            elif not errors:
                final_status = "SUCCEEDED"
            elif any(w.get("ok") for w in ordered_workers):
                final_status = "PARTIAL"
            else:
                final_status = "FAILED"

            with self._runs_lock:
                run_record["status"] = final_status
                run_record["finished_at"] = self._utc_now_iso()
                run_record["latency_ms"] = total_latency_ms
                run_record["summary"] = summary
                run_record["errors"] = list(errors)
                for w_res in ordered_workers:
                    w_state = run_record["workers"].get(w_res["worker_id"])
                    if w_state is not None:
                        w_state["status"] = w_res.get("status")
                        w_state["tool_calls_count"] = int(w_res.get("tool_calls_count", 0) or 0)
                        w_state["error_code"] = w_res.get("error_code")
                        w_state["error"] = w_res.get("error")
                        if not w_state["finished_at"]:
                            w_state["finished_at"] = run_record["finished_at"]

            return {
                "run_id": run_id,
                "ok": len(errors) == 0,
                "status": final_status,
                "workers": ordered_workers,
                "summary": summary,
                "errors": errors,
                "model_profile": profile,
                "latency_ms": total_latency_ms,
            }
        finally:
            with self._runs_lock:
                if run_record.get("status") == "running":
                    run_record["status"] = "CANCELLED" if cancel_event.is_set() else "FAILED"
                    run_record["finished_at"] = self._utc_now_iso()
                    run_record["latency_ms"] = round((time.time() - start_time) * 1000.0, 2)


subagent_runner = SubagentRunner()
