"""Auto-verification: run the project's detected test suite after Copilot edits.

The runner is chosen deterministically from files on disk (never invented by the
model). Verification failures are reported as data on the tool observation; they
never rewrite the mutation result.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

_PY_SUFFIXES = {".py", ".pyi"}
_JS_SUFFIXES = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".vue", ".svelte"}
_MAX_TIMEOUT_SECONDS = 300
_DEFAULT_TIMEOUT_SECONDS = 180
_MAX_SUMMARY_CHARS = 1200
_SKIP_WALK_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}


def _targeted_test_files(workspace: str, changed_paths: Optional[List[str]]) -> List[str]:
    """Find test files whose stem matches an edited module, so verification stays fast."""
    targets: List[str] = []
    for raw in changed_paths or []:
        path = str(raw)
        if os.path.splitext(path)[1].lower() not in _PY_SUFFIXES:
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        candidates = {f"test_{stem.lstrip('test_')}.py", f"{stem}_test.py"}
        if stem.startswith("test_"):
            candidates.add(f"{stem}.py")
        for root, dirs, files in os.walk(workspace):
            dirs[:] = [d for d in dirs if d not in _SKIP_WALK_DIRS]
            for name in files:
                if name in candidates:
                    rel = os.path.relpath(os.path.join(root, name), workspace)
                    targets.append(rel.replace("\\", "/"))
    seen: set[str] = set()
    unique = [t for t in targets if not (t in seen or seen.add(t))]
    return unique[:5]


def _auto_verify_enabled() -> bool:
    return str(os.getenv("DATAPILOT_AUTO_VERIFY", "1")).strip().lower() not in {"0", "false", "off", "no"}


def _detect_pytest(workspace: str) -> Optional[Dict[str, str]]:
    markers = ("pytest.ini", "tox.ini", "conftest.py")
    if any(os.path.isfile(os.path.join(workspace, marker)) for marker in markers):
        detected = True
    elif os.path.isfile(os.path.join(workspace, "pyproject.toml")):
        try:
            with open(os.path.join(workspace, "pyproject.toml"), "r", encoding="utf-8", errors="replace") as fh:
                detected = "pytest" in fh.read().lower()
        except OSError:
            detected = False
    else:
        tests_dir = os.path.join(workspace, "tests")
        detected = os.path.isdir(tests_dir) and any(
            name.startswith("test_") and name.endswith(".py")
            for name in os.listdir(tests_dir)
        )
    if not detected:
        return None
    return {"runner": "pytest", "command": f'"{sys.executable}" -m pytest -q'}


def _detect_npm(workspace: str) -> Optional[Dict[str, str]]:
    package_path = os.path.join(workspace, "package.json")
    if not os.path.isfile(package_path):
        return None
    try:
        with open(package_path, "r", encoding="utf-8", errors="replace") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    script = str(((payload.get("scripts") or {}).get("test")) or "").strip()
    if not script or "watch" in script.lower():
        return None
    return {"runner": "npm", "command": "npm test --silent"}


def detect_test_command(workspace: Optional[str], changed_paths: Optional[List[str]] = None) -> Optional[Dict[str, str]]:
    if not workspace or not os.path.isdir(workspace):
        return None
    suffixes = {os.path.splitext(str(p))[1].lower() for p in (changed_paths or []) if p}
    prefers_python = not suffixes or bool(suffixes & _PY_SUFFIXES)
    prefers_js = bool(suffixes & _JS_SUFFIXES)
    if prefers_python:
        detected = _detect_pytest(workspace)
        if detected:
            return detected
    if prefers_js or not suffixes:
        return _detect_npm(workspace)
    return None


def run_auto_verification(
    workspace: Optional[str],
    changed_paths: Optional[List[str]],
    run_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not _auto_verify_enabled():
        return None
    detected = detect_test_command(workspace, changed_paths)
    if not detected or not workspace:
        return None
    if detected["runner"] == "pytest":
        targeted = _targeted_test_files(workspace, changed_paths)
        if targeted:
            quoted = " ".join(f'"{target}"' for target in targeted)
            detected = {"runner": "pytest", "command": f'"{sys.executable}" -m pytest -q -x {quoted}'}

    try:
        timeout_seconds = int(os.getenv("DATAPILOT_AUTO_VERIFY_TIMEOUT", str(_DEFAULT_TIMEOUT_SECONDS)))
    except ValueError:
        timeout_seconds = _DEFAULT_TIMEOUT_SECONDS
    timeout_seconds = max(5, min(timeout_seconds, _MAX_TIMEOUT_SECONDS))

    from backend.agent import tools as agent_tools
    from backend.agent.permissions import workspace_registry

    token = f"autoverify_{run_id or 'run'}_{int(time.time() * 1000)}"
    workspace_registry.register_approval_token(token)
    started = time.time()
    result: Dict[str, Any] = {
        "auto": True,
        "runner": detected["runner"],
        "command": detected["command"],
    }
    try:
        res = agent_tools.execute_command(
            command=detected["command"],
            cwd=workspace,
            approval_token=token,
            timeout_seconds=timeout_seconds,
        )
    except Exception as exc:  # trust boundary: report, never hide
        result.update({
            "passed": False,
            "exit_code": None,
            "error": f"{type(exc).__name__}: {exc}",
            "duration_ms": round((time.time() - started) * 1000, 1),
        })
        return result

    exit_code = getattr(res, "exit_code", None)
    if exit_code is None and isinstance(getattr(res, "output", None), dict):
        exit_code = res.output.get("exit_code")
    output = getattr(res, "output", None)
    if isinstance(output, dict):
        combined = str(output.get("output") or output.get("stdout") or output.get("stderr") or "")
    else:
        combined = str(output or "")
    combined = combined.strip()

    result.update({
        "passed": bool(res.success) and exit_code == 0,
        "exit_code": exit_code,
        "duration_ms": round((time.time() - started) * 1000, 1),
        "summary": combined[-_MAX_SUMMARY_CHARS:] if combined else "",
    })
    error = getattr(res, "error", None)
    error_code = getattr(res, "error_code", None)
    if not res.success and (error or error_code):
        result["error"] = str(error or error_code)
    return result
