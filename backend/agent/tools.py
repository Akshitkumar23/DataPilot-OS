"""
DataPilot OS — Reusable Filesystem & Process Tool Layer.
Provides typed, production-grade tools with fail-closed authorization,
atomic writes, concurrent modification guards, tree-kill process execution, and secret redaction.
"""

from __future__ import annotations

import difflib
import fnmatch
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from pydantic import BaseModel, Field

from backend.agent.audit import agent_audit
from backend.agent.command_broker import SandboxUnavailableError, command_broker
from backend.agent.command_manifest import CommandLimits, CommandManifest
from backend.agent.effect_journal import EffectJournal
from backend.agent.file_effects import DurableInverseUnavailable, FileEffectCoordinator
from backend.agent.file_content import (
    inspect_binary,
    read_text_chunk,
    file_fingerprint,
    SYNC_HASH_MAX_BYTES,
    TEXT_CHUNK_BYTES,
)
from backend.agent.permissions import (
    AgentAction,
    AgentPolicy,
    PermissionDeniedError,
    authorize_tool_call,
    enforce_operation_permission,
    workspace_registry,
)
from backend.agent.quarantine import QuarantineError, QuarantineManager
from backend.agent.security import (
    DEFAULT_EXCLUDED_DIRS,
    SecurityContainmentError,
    clean_windows_path,
    is_excluded_directory,
    is_full_access_enabled,
    is_path_contained,
    redact_secrets,
    resolve_canonical_path,
    revalidate_path_containment,
)


class ToolResult(BaseModel):
    success: bool
    tool_name: str
    path: Optional[str] = None
    output: Any = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


def _file_effect_coordinator(workspace_root: str) -> FileEffectCoordinator:
    return FileEffectCoordinator(Path(workspace_root) / ".datapilot")


def _effect_workspace_root(target_path: str, explicit_workspace: Optional[str]) -> str:
    if explicit_workspace:
        return explicit_workspace
    target_abs = os.path.normcase(os.path.abspath(target_path))
    containing: List[str] = []
    for root in workspace_registry.get_authorized_workspaces():
        try:
            root_abs = os.path.normcase(os.path.abspath(root))
            if os.path.commonpath([target_abs, root_abs]) == root_abs:
                containing.append(root)
        except ValueError:
            continue
    if not containing:
        raise DurableInverseUnavailable("No authorized workspace can own the durable effect journal.")
    return max(containing, key=len)


def _args_hash(tool_name: str, arguments: Dict[str, Any]) -> str:
    payload = json.dumps({"tool": tool_name, "arguments": arguments}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_sha256(content_bytes: bytes) -> str:
    return hashlib.sha256(content_bytes).hexdigest()


def is_binary_file(file_path: str, sample_size: int = 8192) -> bool:
    """Classify binary-looking input without mistaking ordinary UTF text for bytes."""
    try:
        with open(file_path, "rb") as f:
            chunk = f.read(sample_size)
        if not chunk:
            return False
        if chunk.startswith((b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")):
            return False
        if b"\x00" in chunk:
            return True

        controls = sum(byte < 32 and byte not in {9, 10, 12, 13} for byte in chunk)
        if controls / len(chunk) > 0.10:
            return True
        try:
            decoded = chunk.decode("utf-8")
        except UnicodeDecodeError:
            decoded = ""
        if decoded:
            printable = sum(char.isprintable() or char in "\t\r\n" for char in decoded)
            return printable / max(1, len(decoded)) < 0.85

        text_suffixes = {".txt", ".md", ".py", ".json", ".csv", ".tsv", ".log", ".yaml", ".yml", ".xml", ".html", ".css", ".js", ".jsx", ".ts", ".tsx", ".sql", ".rtf"}
        ascii_text = sum(byte in {9, 10, 12, 13} or 32 <= byte < 127 for byte in chunk)
        high_bytes = sum(byte >= 128 for byte in chunk)
        if Path(file_path).suffix.lower() in text_suffixes and controls == 0:
            return False
        return high_bytes / len(chunk) > 0.30 and ascii_text / len(chunk) < 0.60
    except Exception:
        return False


def detect_encoding_and_read(file_path: str, max_bytes: int = 1048576) -> Tuple[str, str, str]:
    """Reads file text attempting UTF-8, then UTF-16, then Latin-1.
    Returns (content_text, detected_encoding, sha256_hash).
    """
    with open(file_path, "rb") as f:
        raw_bytes = f.read(max_bytes)
        file_hash = compute_sha256(raw_bytes)

    encodings = ["utf-8", "utf-8-sig", "utf-16", "latin-1"]
    for enc in encodings:
        try:
            text = raw_bytes.decode(enc)
            return text, enc, file_hash
        except UnicodeDecodeError:
            continue

    # Fallback with replacement
    return raw_bytes.decode("utf-8", errors="replace"), "utf-8-replace", file_hash


def _resolve_workspace_scoped_path(
    raw_path: str,
    workspace_path: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Anchor relative paths to workspace_path (or active workspace) and validate explicit workspace scope."""
    canon_ws: Optional[str] = None
    if workspace_path is not None:
        clean_ws = clean_windows_path(str(workspace_path))
        if not clean_ws:
            raise PermissionDeniedError(
                code="INVALID_PATH",
                message="Workspace path cannot be empty.",
                path=str(workspace_path),
            )
        try:
            canon_ws = revalidate_path_containment(clean_ws, workspace_registry.get_authorized_workspaces())
        except SecurityContainmentError as sc_err:
            raise PermissionDeniedError(
                code=sc_err.code,
                message=sc_err.message,
                path=clean_ws,
            ) from sc_err

    clean_raw = clean_windows_path(str(raw_path or ""))
    if not clean_raw:
        return "", canon_ws
    if clean_raw == "~" or clean_raw.startswith(("~/", "~\\")):
        clean_raw = os.path.normpath(os.path.expanduser(clean_raw))

    anchor = canon_ws or workspace_registry.get_active_workspace()
    if anchor:
        drive, _ = os.path.splitdrive(anchor)
        if drive and not re.match(r"^[A-Za-z]:", clean_raw) and clean_raw.startswith(("\\", "/")):
            drive_candidate = os.path.normpath(os.path.join(drive + os.sep, clean_raw.lstrip("\\/")))
            try:
                if os.path.commonpath([os.path.normcase(anchor), os.path.normcase(drive_candidate)]) == os.path.normcase(anchor):
                    return drive_candidate, canon_ws
            except ValueError:
                pass

    bare_drive_match = re.fullmatch(r"([A-Za-z]):", clean_raw)
    shorthand_drive_match = re.match(r"^([A-Za-z])[\\/](.*)$", clean_raw)
    if bare_drive_match or shorthand_drive_match:
        letter = (bare_drive_match or shorthand_drive_match).group(1).upper()
        rest = "" if bare_drive_match else shorthand_drive_match.group(2).lstrip("\\/")
        drive_root = f"{letter}:\\"
        # Keep workspace-relative behavior intact if a real relative folder (e.g. "d/") exists in workspace.
        if shorthand_drive_match and anchor:
            rel_candidate = os.path.join(anchor, clean_raw)
            if os.path.exists(rel_candidate):
                return os.path.normpath(rel_candidate), canon_ws
            if os.path.isdir(os.path.join(anchor, clean_raw[0])) and not (
                rest and os.path.exists(os.path.join(drive_root, rest))
            ):
                return os.path.normpath(rel_candidate), canon_ws
        drive_prefix = os.path.normcase(f"{letter}:")
        drive_authorized = any(
            os.path.normcase(os.path.splitdrive(r)[0]) == drive_prefix
            for r in workspace_registry.get_authorized_workspaces()
        )
        if os.path.isdir(drive_root) or drive_authorized:
            return (os.path.normpath(os.path.join(drive_root, rest)) if rest else drive_root), canon_ws

    if not os.path.isabs(clean_raw) and anchor:
        return os.path.normpath(os.path.join(anchor, clean_raw)), canon_ws
    return os.path.normpath(clean_raw), canon_ws


def _suggest_authorized_paths(
    missing_path: str,
    max_suggestions: int = 5,
    *,
    expect_dir: Optional[bool] = None,
) -> Tuple[List[str], List[str]]:
    """Bounded cross-root lookup returning (authorized_roots, matching_authorized_paths)."""
    authorized_roots = workspace_registry.get_authorized_workspaces()
    raw = str(missing_path or "").strip()
    if not raw or "\x00" in raw or not authorized_roots:
        return authorized_roots, []

    leaf = os.path.basename(os.path.normpath(raw)).strip()
    if not leaf or leaf in (".", ".."):
        return authorized_roots, []

    candidate_bases: List[str] = []
    active_ws = workspace_registry.get_active_workspace()
    if active_ws:
        candidate_bases.append(active_ws)
        for std_name in ("Desktop", "Documents", "Downloads"):
            std_ws = os.path.join(active_ws, std_name)
            if os.path.isdir(std_ws):
                candidate_bases.append(std_ws)
    try:
        home_dir = Path.home()
    except Exception:
        home_dir = Path(os.path.expanduser("~"))
    if str(home_dir):
        for std_name in ("Desktop", "Documents", "Downloads"):
            std_home = home_dir / std_name
            try:
                if std_home.is_dir():
                    candidate_bases.append(str(std_home))
            except OSError:
                continue
        candidate_bases.append(str(home_dir))
    candidate_bases.extend(authorized_roots)

    search_bases: List[str] = []
    seen_bases: set[str] = set()
    for base in candidate_bases:
        if not base or "\x00" in str(base):
            continue
        try:
            if not os.path.isdir(base):
                continue
            if workspace_registry.is_explicitly_denied(base)[0]:
                continue
            if not any(is_path_contained(base, r) for r in authorized_roots):
                continue
            canon_base = resolve_canonical_path(base)
        except (OSError, ValueError, SecurityContainmentError):
            continue
        key = os.path.normcase(canon_base)
        if key not in seen_bases:
            seen_bases.add(key)
            search_bases.append(canon_base)

    suggestions: List[str] = []
    seen_suggestions: set[str] = set()
    leaf_cf = leaf.casefold()
    max_total_entries = 400
    scanned = 0
    deadline = time.monotonic() + 0.15

    def _try_add_candidate(cand_path: str) -> None:
        if len(suggestions) >= max_suggestions or "\x00" in cand_path:
            return
        try:
            if not os.path.exists(cand_path):
                return
            if expect_dir is True and not os.path.isdir(cand_path):
                return
            if expect_dir is False and not os.path.isfile(cand_path):
                return
            if workspace_registry.is_explicitly_denied(cand_path)[0]:
                return
            if not any(is_path_contained(cand_path, r) for r in authorized_roots):
                return
            canon = resolve_canonical_path(cand_path)
        except (OSError, ValueError, SecurityContainmentError):
            return
        key = os.path.normcase(canon)
        if key not in seen_suggestions:
            seen_suggestions.add(key)
            suggestions.append(canon)

    # 1. O(1) direct probe across every authorized/standard search base first
    for base in search_bases:
        if len(suggestions) >= max_suggestions or time.monotonic() >= deadline:
            break
        _try_add_candidate(os.path.join(base, leaf))

    # 2. Fair bounded depth-1 scan across search bases to find case variants and depth-2 parents
    depth2_parents: List[str] = []
    seen_parents: set[str] = set(seen_bases)
    per_base_cap = max(40, max_total_entries // max(1, len(search_bases)))
    skip_system_dirs = {"$recycle.bin", "system volume information", "recovery", "perflogs"}
    for base in search_bases:
        if len(suggestions) >= max_suggestions or scanned >= max_total_entries or time.monotonic() >= deadline:
            break
        base_scanned = 0
        try:
            with os.scandir(base) as it:
                for entry in it:
                    if len(suggestions) >= max_suggestions or scanned >= max_total_entries or base_scanned >= per_base_cap or time.monotonic() >= deadline:
                        break
                    scanned += 1
                    base_scanned += 1
                    name = entry.name
                    if name.startswith(".") and not leaf.startswith("."):
                        continue
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if name.casefold() == leaf_cf:
                        _try_add_candidate(entry.path)
                    if is_dir and not is_excluded_directory(name) and name.casefold() not in skip_system_dirs:
                        p_key = os.path.normcase(entry.path)
                        if p_key not in seen_parents and not workspace_registry.is_explicitly_denied(entry.path)[0]:
                            seen_parents.add(p_key)
                            depth2_parents.append(entry.path)
        except OSError:
            continue

    # 3. Depth-2 O(1) probe on collected subdirectories, then bounded scandir if budget remains
    for parent in depth2_parents:
        if len(suggestions) >= max_suggestions or scanned >= max_total_entries or time.monotonic() >= deadline:
            break
        scanned += 1
        _try_add_candidate(os.path.join(parent, leaf))

    if len(suggestions) < max_suggestions and scanned < max_total_entries and time.monotonic() < deadline:
        for parent in depth2_parents:
            if len(suggestions) >= max_suggestions or scanned >= max_total_entries or time.monotonic() >= deadline:
                break
            parent_scanned = 0
            try:
                with os.scandir(parent) as it:
                    for entry in it:
                        if len(suggestions) >= max_suggestions or scanned >= max_total_entries or parent_scanned >= 25 or time.monotonic() >= deadline:
                            break
                        scanned += 1
                        parent_scanned += 1
                        if entry.name.casefold() == leaf_cf:
                            _try_add_candidate(entry.path)
            except OSError:
                continue

    return authorized_roots, suggestions


def _build_not_found_details(resolved_path: str, *, expect_dir: bool) -> Tuple[str, Dict[str, Any]]:
    roots, suggestions = _suggest_authorized_paths(resolved_path, expect_dir=expect_dir)
    suffix_parts: List[str] = []
    if roots:
        suffix_parts.append(f"Authorized roots: {', '.join(roots[:12])}")
    if suggestions:
        kind = "folder(s)" if expect_dir else "file(s)"
        suffix_parts.append(f"Matching {kind} found: {', '.join(suggestions)}")
    suffix = (". " + ". ".join(suffix_parts)) if suffix_parts else ""
    return suffix, {"authorized_roots": roots[:12], "suggested_paths": suggestions}


def _assert_scoped_containment(
    resolved_path: Optional[str],
    canon_ws: Optional[str],
    raw_path: str,
) -> None:
    """Enforce strict containment within explicit workspace_path when provided."""
    if canon_ws and resolved_path and not is_path_contained(resolved_path, canon_ws):
        # Full access widens containment to the explicitly enumerated local
        # roots; it never disables canonicalization or explicit deny rules.
        if workspace_registry.get_full_access() and any(
            is_path_contained(resolved_path, root)
            for root in workspace_registry.get_authorized_workspaces()
        ):
            return
        raise PermissionDeniedError(
            code="PATH_NOT_AUTHORIZED",
            message=f"Path '{raw_path}' escapes scoped workspace '{canon_ws}'.",
            path=resolved_path,
        )


# ─────────────────────────────────────────────────────────────────────────────
# 1. Directory Listing
# ─────────────────────────────────────────────────────────────────────────────

def list_directory(
    path: Optional[str] = None,
    recursive: bool = False,
    max_depth: int = 2,
    include_hidden: bool = False,
    limit: int = 500,
    workspace_path: Optional[str] = None,
    approval_token: Optional[str] = None,
) -> ToolResult:
    """Lists files and folders within an authorized path with bounded traversal and disclosures."""
    try:
        raw_target = path if path is not None else (workspace_path if workspace_path is not None else workspace_registry.get_active_workspace())
        if not raw_target or not str(raw_target).strip():
            return ToolResult(
                success=False,
                tool_name="list_directory",
                error="Path cannot be empty and no active workspace set.",
                error_code="INVALID_PATH",
            )
        target_path, canon_ws = _resolve_workspace_scoped_path(str(raw_target), workspace_path=workspace_path)
        _assert_scoped_containment(target_path, canon_ws, str(raw_target))
        decision = enforce_operation_permission(AgentAction.LIST_DIR, target_path=target_path, approval_token=approval_token)
        resolved_path = decision.resolved_path
        _assert_scoped_containment(resolved_path, canon_ws, str(raw_target))

        if not os.path.exists(resolved_path):
            suffix, meta = _build_not_found_details(resolved_path, expect_dir=True)
            return ToolResult(
                success=False,
                tool_name="list_directory",
                path=target_path,
                error=f"Directory does not exist: {target_path}{suffix}",
                error_code="PATH_NOT_FOUND",
                metadata=meta,
            )

        if not os.path.isdir(resolved_path):
            return ToolResult(
                success=False,
                tool_name="list_directory",
                path=path,
                error=f"Path is not a directory: {path}",
                error_code="NOT_A_DIRECTORY",
            )

        entries = []
        disclosed_exclusions = set()
        count = 0

        if not recursive:
            with os.scandir(resolved_path) as it:
                for entry in it:
                    if count >= limit:
                        break
                    is_hidden = entry.name.startswith(".")
                    if is_hidden and not include_hidden:
                        continue
                    if entry.is_dir() and is_excluded_directory(entry.name):
                        disclosed_exclusions.add(entry.name)
                        continue

                    try:
                        stat = entry.stat()
                        entries.append({
                            "name": entry.name,
                            "path": clean_windows_path(entry.path),
                            "is_dir": entry.is_dir(),
                            "size": stat.st_size if entry.is_file() else None,
                            "mtime": stat.st_mtime,
                        })
                        count += 1
                    except OSError:
                        continue
        else:
            base_depth = len(Path(resolved_path).parts)
            for root, dirs, files in os.walk(resolved_path):
                current_depth = len(Path(root).parts) - base_depth
                if current_depth >= max_depth:
                    dirs.clear()
                    continue

                # Filter excluded dirs in-place to prevent traversing them
                excluded_in_root = [d for d in dirs if is_excluded_directory(d) or (d.startswith(".") and not include_hidden)]
                for d in excluded_in_root:
                    disclosed_exclusions.add(d)
                    dirs.remove(d)

                for name in dirs + files:
                    if count >= limit:
                        break
                    full_p = os.path.join(root, name)
                    try:
                        stat = os.stat(full_p)
                        is_dir = os.path.isdir(full_p)
                        entries.append({
                            "name": name,
                            "path": clean_windows_path(full_p),
                            "is_dir": is_dir,
                            "size": stat.st_size if not is_dir else None,
                            "mtime": stat.st_mtime,
                            "depth": current_depth + 1,
                        })
                        count += 1
                    except OSError:
                        continue

        # Sort entries: directories first, then alphabetical
        entries.sort(key=lambda x: (not x["is_dir"], x["name"].lower()))
        dir_count = sum(1 for e in entries if e.get("is_dir"))
        file_count = sum(1 for e in entries if not e.get("is_dir"))

        return ToolResult(
            success=True,
            tool_name="list_directory",
            path=resolved_path,
            output=entries,
            metadata={
                "total_count": len(entries),
                "dir_count": dir_count,
                "file_count": file_count,
                "is_truncated": count >= limit,
                "disclosed_exclusions": sorted(list(disclosed_exclusions)),
            },
        )
    except PermissionDeniedError as pde:
        return ToolResult(success=False, tool_name="list_directory", path=path, error=pde.message, error_code=pde.code)
    except Exception as exc:
        return ToolResult(success=False, tool_name="list_directory", path=path, error=str(exc), error_code="LIST_DIR_ERROR")


# ─────────────────────────────────────────────────────────────────────────────
# 2. File Metadata Inspection
# ─────────────────────────────────────────────────────────────────────────────

def get_file_metadata(
    path: str,
    workspace_path: Optional[str] = None,
    approval_token: Optional[str] = None,
) -> ToolResult:
    """Inspects detailed filesystem metadata for an authorized file."""
    try:
        target_path, canon_ws = _resolve_workspace_scoped_path(path, workspace_path=workspace_path)
        _assert_scoped_containment(target_path, canon_ws, path)
        decision = enforce_operation_permission(AgentAction.READ, target_path=target_path, approval_token=approval_token)
        resolved_path = decision.resolved_path
        _assert_scoped_containment(resolved_path, canon_ws, path)

        if not os.path.exists(resolved_path):
            suffix, meta = _build_not_found_details(resolved_path, expect_dir=False)
            return ToolResult(
                success=False,
                tool_name="get_file_metadata",
                path=path,
                error=f"File does not exist: {path}{suffix}",
                error_code="FILE_NOT_FOUND",
                metadata=meta,
            )

        stat = os.stat(resolved_path)
        is_dir = os.path.isdir(resolved_path)
        is_binary = False
        line_count = None
        sha256 = None
        hash_status = "not_applicable" if is_dir else "pending"

        if not is_dir:
            is_binary = is_binary_file(resolved_path)
            if not is_binary and stat.st_size <= 2 * 1024 * 1024:
                try:
                    chunk = read_text_chunk(resolved_path, max_bytes=min(TEXT_CHUNK_BYTES, max(1, stat.st_size)))
                    line_count = len(str(chunk.get("content") or "").splitlines())
                    sha256 = chunk.get("sha256")
                    hash_status = str(chunk.get("hash_status") or "pending")
                except Exception:
                    pass
            elif stat.st_size <= SYNC_HASH_MAX_BYTES:
                digest = hashlib.sha256()
                with open(resolved_path, "rb") as f:
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(block)
                sha256 = digest.hexdigest()
                hash_status = "complete"

        meta = {
            "name": os.path.basename(resolved_path),
            "path": clean_windows_path(resolved_path),
            "is_dir": is_dir,
            "size_bytes": stat.st_size,
            "mtime": stat.st_mtime,
            "ctime": stat.st_ctime,
            "extension": os.path.splitext(resolved_path)[1].lower(),
            "is_binary": is_binary,
            "line_count": line_count,
            "sha256": sha256,
            "hash_status": hash_status,
            "fingerprint": file_fingerprint(resolved_path) if not is_dir else None,
        }

        return ToolResult(success=True, tool_name="get_file_metadata", path=resolved_path, output=meta)
    except PermissionDeniedError as pde:
        return ToolResult(success=False, tool_name="get_file_metadata", path=path, error=pde.message, error_code=pde.code)
    except Exception as exc:
        return ToolResult(success=False, tool_name="get_file_metadata", path=path, error=str(exc), error_code="METADATA_ERROR")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Read File
# ─────────────────────────────────────────────────────────────────────────────

def read_file(
    path: str,
    line_start: Optional[int] = None,
    line_end: Optional[int] = None,
    max_bytes: int = TEXT_CHUNK_BYTES,
    cursor: Optional[int] = None,
    workspace_path: Optional[str] = None,
    approval_token: Optional[str] = None,
) -> ToolResult:
    """Reads a text file with binary detection, line range slicing, and encoding detection."""
    try:
        target_path, canon_ws = _resolve_workspace_scoped_path(path, workspace_path=workspace_path)
        _assert_scoped_containment(target_path, canon_ws, path)
        decision = enforce_operation_permission(AgentAction.READ, target_path=target_path, approval_token=approval_token)
        resolved_path = decision.resolved_path
        _assert_scoped_containment(resolved_path, canon_ws, path)

        if not os.path.exists(resolved_path):
            suffix, meta = _build_not_found_details(resolved_path, expect_dir=False)
            return ToolResult(
                success=False,
                tool_name="read_file",
                path=path,
                error=f"File not found: {path}{suffix}",
                error_code="FILE_NOT_FOUND",
                metadata=meta,
            )

        if os.path.isdir(resolved_path):
            return ToolResult(
                success=False,
                tool_name="read_file",
                path=path,
                error=f"Path is a directory, not a file: {path}",
                error_code="IS_A_DIRECTORY",
            )

        if is_binary_file(resolved_path):
            binary = inspect_binary(resolved_path)
            img_meta = binary.get("image_metadata")
            if isinstance(img_meta, dict):
                fmt = img_meta.get("format") or str(binary.get("extension") or "").lstrip(".").upper() or "IMAGE"
                binary["summary"] = (
                    f"Image file ({fmt}, {img_meta.get('width')}x{img_meta.get('height')}, "
                    f"mode={img_meta.get('mode')}, {binary.get('size_bytes', 0)} bytes, "
                    f"{binary.get('mime_type', 'application/octet-stream')})"
                )
            return ToolResult(
                success=True,
                tool_name="read_file",
                path=resolved_path,
                output=binary,
                metadata={**binary, "is_binary": True},
            )

        offset = int(cursor or 0)
        chunk = read_text_chunk(resolved_path, offset=offset, max_bytes=max_bytes)
        full_text = str(chunk.get("content") or "")
        lines = full_text.splitlines(keepends=True)
        total_lines = len(lines)

        start = max(1, line_start) if line_start is not None else 1
        end = min(total_lines, line_end) if line_end is not None else total_lines

        if start > total_lines:
            sliced_text = ""
        else:
            sliced_lines = lines[start - 1 : end]
            sliced_text = "".join(sliced_lines)

        return ToolResult(
            success=True,
            tool_name="read_file",
            path=resolved_path,
            output=sliced_text,
            metadata={
                "encoding": chunk.get("encoding"),
                "sha256": chunk.get("sha256"),
                "hash_status": chunk.get("hash_status"),
                "fingerprint": chunk.get("fingerprint"),
                "offset": chunk.get("offset"),
                "bytes_read": chunk.get("bytes_read"),
                "size_bytes": chunk.get("size_bytes"),
                "truncated": chunk.get("truncated"),
                "next_cursor": chunk.get("next_cursor"),
                "total_lines": total_lines,
                "line_start": start,
                "line_end": end,
                "is_binary": False,
            },
        )
    except PermissionDeniedError as pde:
        return ToolResult(success=False, tool_name="read_file", path=path, error=pde.message, error_code=pde.code)
    except Exception as exc:
        return ToolResult(success=False, tool_name="read_file", path=path, error=str(exc), error_code="READ_ERROR")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Search Files & Contents
# ─────────────────────────────────────────────────────────────────────────────

def search_files(
    workspace_path: Optional[str] = None,
    pattern: str = "*",
    max_results: int = 100,
    approval_token: Optional[str] = None,
    path: Optional[str] = None,
) -> ToolResult:
    """Searches for files matching a filename wildcard or substring within an authorized workspace or directory."""
    try:
        raw_target = path if (path is not None and str(path).strip()) else (workspace_path if workspace_path is not None else workspace_registry.get_active_workspace())
        if not raw_target or not str(raw_target).strip():
            return ToolResult(
                success=False,
                tool_name="search_files",
                error="No authorized workspace set.",
                error_code="NO_WORKSPACE",
            )
        target_dir, canon_ws = _resolve_workspace_scoped_path(str(raw_target), workspace_path=workspace_path)
        _assert_scoped_containment(target_dir, canon_ws, str(raw_target))
        decision = enforce_operation_permission(AgentAction.READ, target_path=target_dir, approval_token=approval_token)
        resolved_root = decision.resolved_path
        _assert_scoped_containment(resolved_root, canon_ws, str(raw_target))
        if not os.path.exists(resolved_root):
            suffix, meta = _build_not_found_details(resolved_root, expect_dir=True)
            return ToolResult(
                success=False,
                tool_name="search_files",
                path=target_dir,
                error=f"Directory does not exist: {target_dir}{suffix}",
                error_code="PATH_NOT_FOUND",
                metadata=meta,
            )

        matches = []
        pattern_norm = pattern.strip().lower()
        has_wildcard = any(c in pattern_norm for c in ("*", "?", "["))

        for root, dirs, files in os.walk(resolved_root):
            # Prune excluded directories
            dirs[:] = [d for d in dirs if not is_excluded_directory(d) and not d.startswith(".")]

            for fname in files:
                fname_lower = fname.lower()
                is_match = fnmatch.fnmatch(fname_lower, pattern_norm) if has_wildcard else (pattern_norm in fname_lower)
                if is_match:
                    full_p = os.path.join(root, fname)
                    matches.append({
                        "name": fname,
                        "path": clean_windows_path(full_p),
                        "relative_path": clean_windows_path(os.path.relpath(full_p, resolved_root)).replace("\\", "/"),
                    })
                    if len(matches) >= max_results:
                        break
            if len(matches) >= max_results:
                break

        return ToolResult(
            success=True,
            tool_name="search_files",
            path=resolved_root,
            output=matches,
            metadata={"match_count": len(matches), "pattern": pattern},
        )
    except PermissionDeniedError as pde:
        return ToolResult(success=False, tool_name="search_files", path=path or workspace_path, error=pde.message, error_code=pde.code)
    except FileNotFoundError as fnf:
        return ToolResult(success=False, tool_name="search_files", path=path or workspace_path, error=str(fnf), error_code="PATH_NOT_FOUND")
    except Exception as exc:
        return ToolResult(success=False, tool_name="search_files", path=path or workspace_path, error=str(exc), error_code="SEARCH_ERROR")


def search_file_contents(
    workspace_path: Optional[str] = None,
    query: str = "",
    max_results: int = 100,
    max_file_size: int = 524288,
    approval_token: Optional[str] = None,
) -> ToolResult:
    """Searches text contents across workspace files with line numbers and matched snippets."""
    try:
        if not query or not str(query).strip():
            return ToolResult(
                success=False,
                tool_name="search_file_contents",
                path=workspace_path,
                error="Search query cannot be empty or whitespace.",
                error_code="EMPTY_QUERY",
            )

        target_ws = workspace_path or workspace_registry.get_active_workspace()
        if not target_ws:
            return ToolResult(
                success=False,
                tool_name="search_file_contents",
                error="No authorized workspace set.",
                error_code="NO_WORKSPACE",
            )
        decision = enforce_operation_permission(AgentAction.READ, target_path=target_ws, approval_token=approval_token)
        resolved_root = decision.resolved_path

        matches = []
        query_norm = query.strip()
        query_lower = query_norm.lower()
        files_seen = 0
        files_scanned = 0
        skipped_oversize = 0
        skipped_binary = 0
        error_count = 0
        truncated_by_results = False

        for root, dirs, files in os.walk(resolved_root):
            dirs[:] = [d for d in dirs if not is_excluded_directory(d) and not d.startswith(".")]

            for fname in files:
                full_p = os.path.join(root, fname)
                files_seen += 1
                try:
                    if os.path.getsize(full_p) > max_file_size:
                        skipped_oversize += 1
                        continue
                    if is_binary_file(full_p):
                        skipped_binary += 1
                        continue
                    text, _, _ = detect_encoding_and_read(full_p, max_bytes=max_file_size)
                    files_scanned += 1
                    for idx, line in enumerate(text.splitlines(), start=1):
                        if query_lower in line.lower():
                            matches.append({
                                "file": clean_windows_path(full_p),
                                "relative_path": clean_windows_path(os.path.relpath(full_p, resolved_root)).replace("\\", "/"),
                                "line_number": idx,
                                "matched_snippet": line.strip()[:200],
                            })
                            if len(matches) >= max_results:
                                truncated_by_results = True
                                break
                except Exception:
                    error_count += 1
                    continue

                if len(matches) >= max_results:
                    break
            if len(matches) >= max_results:
                break

        return ToolResult(
            success=True,
            tool_name="search_file_contents",
            path=resolved_root,
            output=matches,
            metadata={
                "match_count": len(matches),
                "query": query,
                "files_seen": files_seen,
                "files_scanned": files_scanned,
                "skipped_count": skipped_oversize + skipped_binary,
                "skipped_oversize_count": skipped_oversize,
                "skipped_binary_count": skipped_binary,
                "error_count": error_count,
                "truncated_by_results": truncated_by_results,
            },
        )
    except PermissionDeniedError as pde:
        return ToolResult(success=False, tool_name="search_file_contents", path=workspace_path, error=pde.message, error_code=pde.code)
    except Exception as exc:
        return ToolResult(success=False, tool_name="search_file_contents", path=workspace_path, error=str(exc), error_code="SEARCH_ERROR")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Directory & File Creation
# ─────────────────────────────────────────────────────────────────────────────

def create_directory(
    path: str,
    approval_token: Optional[str] = None,
    workspace_path: Optional[str] = None,
) -> ToolResult:
    """Creates a directory at an exact path within an authorized workspace."""
    try:
        target_path, canon_ws = _resolve_workspace_scoped_path(path, workspace_path=workspace_path)
        _assert_scoped_containment(target_path, canon_ws, path)
        decision = enforce_operation_permission(
            AgentAction.CREATE, target_path=target_path, approval_token=approval_token
        )
        resolved_path = decision.resolved_path
        _assert_scoped_containment(resolved_path, canon_ws, path)

        # TOCTOU pre-operation revalidation
        revalidate_path_containment(resolved_path, workspace_registry.get_authorized_workspaces())

        os.makedirs(resolved_path, exist_ok=True)

        agent_audit.log(
            task_id="tool_exec",
            operation="create_directory",
            path=resolved_path,
            status="SUCCESS",
        )

        return ToolResult(
            success=True,
            tool_name="create_directory",
            path=resolved_path,
            output=f"Directory created: {resolved_path}",
        )
    except PermissionDeniedError as pde:
        return ToolResult(
            success=False,
            tool_name="create_directory",
            path=path,
            error=pde.message,
            error_code=pde.code,
            metadata={"requires_approval": pde.requires_approval},
        )
    except Exception as exc:
        return ToolResult(success=False, tool_name="create_directory", path=path, error=str(exc), error_code="MKDIR_ERROR")


def create_file(
    path: str,
    content: str,
    overwrite: bool = False,
    approval_token: Optional[str] = None,
    workspace_path: Optional[str] = None,
    task_id: Optional[str] = None,
    tool_call_id: Optional[str] = None,
    canonical_args_hash: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> ToolResult:
    """Safely creates a new file at an exact path with atomic replacement and read-back verification."""
    try:
        target_path, canon_ws = _resolve_workspace_scoped_path(path, workspace_path=workspace_path)
        _assert_scoped_containment(target_path, canon_ws, path)
        exists_target = bool(target_path and os.path.exists(target_path))
        decision = enforce_operation_permission(
            AgentAction.CREATE if not exists_target else AgentAction.WRITE,
            target_path=target_path,
            approval_token=approval_token,
        )
        resolved_path = decision.resolved_path
        _assert_scoped_containment(resolved_path, canon_ws, path)

        # TOCTOU revalidation
        revalidate_path_containment(resolved_path, workspace_registry.get_authorized_workspaces())

        parent_dir = os.path.dirname(resolved_path)

        if os.path.exists(resolved_path) and not overwrite:
            return ToolResult(
                success=False,
                tool_name="create_file",
                path=resolved_path,
                error=f"File already exists: '{resolved_path}'. Specify overwrite=True to replace.",
                error_code="FILE_ALREADY_EXISTS",
            )

        coordinator = _file_effect_coordinator(_effect_workspace_root(resolved_path, canon_ws))
        operation = "overwrite" if os.path.exists(resolved_path) else "create"
        prepared = coordinator.prepare(
            operation, resolved_path, run_id=task_id, tool_call_id=tool_call_id,
            canonical_args_hash=canonical_args_hash or _args_hash("create_file", {"path": resolved_path, "content_sha256": compute_sha256(content.encode("utf-8")), "overwrite": overwrite}),
            idempotency_key=idempotency_key, approval_id=approval_token,
        )
        tmp_path: Optional[str] = None
        try:
            os.makedirs(parent_dir, exist_ok=True)

            # Atomic write: write to temporary file in the EXACT same parent directory
            tmp_name = f".tmp_{uuid.uuid4().hex}_{os.path.basename(resolved_path)}"
            tmp_path = os.path.join(parent_dir, tmp_name)

            content_bytes = content.encode("utf-8")
            with open(tmp_path, "wb") as f:
                f.write(content_bytes)
                f.flush()
                os.fsync(f.fileno())

            # Atomic replacement
            os.replace(tmp_path, resolved_path)

            # Read-back verification
            verified_text, _, saved_hash = detect_encoding_and_read(resolved_path)
            expected_hash = compute_sha256(content_bytes)

            if saved_hash != expected_hash:
                raise DurableInverseUnavailable("Read-back checksum verification failed after write.")
            coordinator.commit(prepared)
        except Exception as exc:
            cleanup_error: Optional[Exception] = None
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                    tmp_path = None
                except Exception as cleanup_exc:
                    cleanup_error = cleanup_exc
            if cleanup_error is not None:
                coordinator.mark_needs_attention(
                    prepared, str(exc), cleanup_error=str(cleanup_error)
                )
            else:
                coordinator.abort_uncommitted(
                    prepared, str(exc),
                    authorized_roots=workspace_registry.get_authorized_workspaces(),
                )
            raise
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

        agent_audit.log(
            task_id="tool_exec",
            operation="create_file",
            path=resolved_path,
            status="SUCCESS",
            details={"sha256": saved_hash, "bytes": len(content_bytes)},
        )

        return ToolResult(
            success=True,
            tool_name="create_file",
            path=resolved_path,
            output=f"File created successfully: {resolved_path}",
            metadata={"sha256": saved_hash, "bytes": len(content_bytes), "effect_id": prepared.effect_id, "undo_available": True},
        )
    except PermissionDeniedError as pde:
        return ToolResult(
            success=False,
            tool_name="create_file",
            path=path,
            error=pde.message,
            error_code=pde.code,
            metadata={"requires_approval": pde.requires_approval},
        )
    except DurableInverseUnavailable as exc:
        return ToolResult(success=False, tool_name="create_file", path=path, error=str(exc), error_code=exc.code)
    except Exception as exc:
        return ToolResult(success=False, tool_name="create_file", path=path, error=str(exc), error_code="WRITE_ERROR")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Apply File Patch / Edit
# ─────────────────────────────────────────────────────────────────────────────

def get_diff(path: str, new_content: str, workspace_path: Optional[str] = None) -> ToolResult:
    """Generates unified diff between existing file and proposed content without writing to disk."""
    try:
        target_path, canon_ws = _resolve_workspace_scoped_path(path, workspace_path=workspace_path)
        decision = enforce_operation_permission(AgentAction.READ, target_path=target_path)
        resolved_path = decision.resolved_path
        _assert_scoped_containment(resolved_path, canon_ws, path)

        orig_lines = []
        if os.path.exists(resolved_path):
            orig_text, _, _ = detect_encoding_and_read(resolved_path)
            orig_lines = orig_text.splitlines(keepends=True)

        new_lines = new_content.splitlines(keepends=True)
        diff = list(difflib.unified_diff(
            orig_lines,
            new_lines,
            fromfile=f"a/{os.path.basename(resolved_path)}",
            tofile=f"b/{os.path.basename(resolved_path)}",
            lineterm="",
        ))

        return ToolResult(
            success=True,
            tool_name="get_diff",
            path=resolved_path,
            output="\n".join(diff),
            metadata={"has_changes": len(diff) > 0},
        )
    except PermissionDeniedError as pde:
        return ToolResult(success=False, tool_name="get_diff", path=path, error=pde.message, error_code=pde.code)
    except Exception as exc:
        return ToolResult(success=False, tool_name="get_diff", path=path, error=str(exc), error_code="DIFF_ERROR")


def apply_file_patch(
    path: str,
    new_content: str,
    expected_hash: Optional[str] = None,
    approval_token: Optional[str] = None,
    workspace_path: Optional[str] = None,
    task_id: Optional[str] = None,
    tool_call_id: Optional[str] = None,
    canonical_args_hash: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> ToolResult:
    """Applies an update to an existing file with concurrent modification check, atomic replacement, and read-back verification."""
    try:
        target_path, canon_ws = _resolve_workspace_scoped_path(path, workspace_path=workspace_path)
        _assert_scoped_containment(target_path, canon_ws, path)
        decision = enforce_operation_permission(
            AgentAction.PATCH, target_path=target_path, approval_token=approval_token
        )
        resolved_path = decision.resolved_path
        _assert_scoped_containment(resolved_path, canon_ws, path)

        # TOCTOU revalidation
        revalidate_path_containment(resolved_path, workspace_registry.get_authorized_workspaces())

        if not os.path.exists(resolved_path):
            return ToolResult(
                success=False,
                tool_name="apply_file_patch",
                path=path,
                error=f"Target file does not exist to patch: {path}",
                error_code="FILE_NOT_FOUND",
            )

        orig_text, orig_encoding, current_hash = detect_encoding_and_read(resolved_path)

        # Concurrent modification guard
        if expected_hash is not None:
            if not isinstance(expected_hash, str):
                return ToolResult(
                    success=False,
                    tool_name="apply_file_patch",
                    path=resolved_path,
                    error=f"Invalid expected_hash: expected string, got {type(expected_hash).__name__}.",
                    error_code="INVALID_HASH_FORMAT",
                    metadata={"expected_hash": str(expected_hash)},
                )
            clean_expected = expected_hash.strip().lower()
            import re
            if not re.fullmatch(r"^[0-9a-f]{64}$", clean_expected):
                return ToolResult(
                    success=False,
                    tool_name="apply_file_patch",
                    path=resolved_path,
                    error=(
                        f"Malformed expected_hash '{expected_hash}'. "
                        "Expected a 64-character SHA-256 hexadecimal digest string."
                    ),
                    error_code="INVALID_HASH_FORMAT",
                    metadata={"expected_hash": expected_hash},
                )
            if current_hash.lower() != clean_expected:
                return ToolResult(
                    success=False,
                    tool_name="apply_file_patch",
                    path=resolved_path,
                    error=(
                        f"Concurrent modification detected on '{resolved_path}'. "
                        f"Expected hash '{clean_expected[:8]}...' but found '{current_hash[:8]}...'. "
                        "File was changed externally. Reconcile before saving."
                    ),
                    error_code="CONCURRENT_MODIFICATION",
                    metadata={"current_hash": current_hash, "expected_hash": clean_expected},
                )

        # Detect original line ending convention
        crlf = "\r\n" in orig_text
        target_linesep = "\r\n" if crlf else "\n"
        normalized_content = "\n".join(new_content.splitlines())
        if crlf:
            normalized_content = normalized_content.replace("\n", "\r\n")
        if (new_content.endswith("\n") or new_content.endswith("\r\n")) and not normalized_content.endswith(target_linesep):
            normalized_content += target_linesep

        # Generate unified diff
        diff_res = get_diff(resolved_path, normalized_content, workspace_path=workspace_path)
        diff_text = diff_res.output if diff_res.success else ""

        # Atomic write
        parent_dir = os.path.dirname(resolved_path)
        tmp_name = f".tmp_{uuid.uuid4().hex}_{os.path.basename(resolved_path)}"
        tmp_path = os.path.join(parent_dir, tmp_name)

        content_bytes = normalized_content.encode(orig_encoding if "replace" not in orig_encoding else "utf-8")
        coordinator = _file_effect_coordinator(_effect_workspace_root(resolved_path, canon_ws))
        prepared = coordinator.prepare(
            "patch", resolved_path, run_id=task_id, tool_call_id=tool_call_id,
            canonical_args_hash=canonical_args_hash or _args_hash("apply_file_patch", {"path": resolved_path, "new_sha256": compute_sha256(content_bytes), "expected_hash": expected_hash}),
            idempotency_key=idempotency_key, approval_id=approval_token,
        )
        try:
            with open(tmp_path, "wb") as f:
                f.write(content_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, resolved_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        # Read-back verification
        verified_text, _, new_hash = detect_encoding_and_read(resolved_path)
        expected_saved_hash = compute_sha256(content_bytes)

        if new_hash != expected_saved_hash:
            return ToolResult(
                success=False,
                tool_name="apply_file_patch",
                path=resolved_path,
                error="Read-back hash verification failed after patching.",
                error_code="VERIFICATION_FAILED",
            )
        coordinator.commit(prepared)

        agent_audit.log(
            task_id="tool_exec",
            operation="apply_file_patch",
            path=resolved_path,
            status="SUCCESS",
            details={"old_hash": current_hash, "new_hash": new_hash},
        )

        return ToolResult(
            success=True,
            tool_name="apply_file_patch",
            path=resolved_path,
            output=diff_text,
            metadata={"new_hash": new_hash, "old_hash": current_hash, "effect_id": prepared.effect_id, "undo_available": True},
        )
    except PermissionDeniedError as pde:
        return ToolResult(
            success=False,
            tool_name="apply_file_patch",
            path=path,
            error=pde.message,
            error_code=pde.code,
            metadata={"requires_approval": pde.requires_approval},
        )
    except DurableInverseUnavailable as exc:
        return ToolResult(success=False, tool_name="apply_file_patch", path=path, error=str(exc), error_code=exc.code)
    except Exception as exc:
        return ToolResult(success=False, tool_name="apply_file_patch", path=path, error=str(exc), error_code="PATCH_ERROR")


def edit_file(
    path: str,
    target: str,
    replacement: str,
    workspace_path: Optional[str] = None,
    approval_token: Optional[str] = None,
    task_id: Optional[str] = None,
    tool_call_id: Optional[str] = None,
    canonical_args_hash: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> ToolResult:
    """Surgically replaces one exact unique target snippet in an authorized file with atomic write verification."""
    try:
        if not isinstance(target, str) or not target:
            return ToolResult(
                success=False,
                tool_name="edit_file",
                path=path,
                error="Target snippet to replace cannot be empty.",
                error_code="EMPTY_TARGET",
            )
        if not isinstance(replacement, str):
            return ToolResult(
                success=False,
                tool_name="edit_file",
                path=path,
                error="Replacement must be a string.",
                error_code="INVALID_ARGUMENTS",
            )

        target_path, canon_ws = _resolve_workspace_scoped_path(path, workspace_path=workspace_path)
        _assert_scoped_containment(target_path, canon_ws, path)
        decision = enforce_operation_permission(
            AgentAction.PATCH, target_path=target_path, approval_token=approval_token
        )
        resolved_path = decision.resolved_path
        _assert_scoped_containment(resolved_path, canon_ws, path)
        revalidate_path_containment(resolved_path, workspace_registry.get_authorized_workspaces())

        if not os.path.exists(resolved_path):
            return ToolResult(
                success=False,
                tool_name="edit_file",
                path=path,
                error=f"Target file does not exist to edit: {path}",
                error_code="FILE_NOT_FOUND",
            )
        if os.path.isdir(resolved_path):
            return ToolResult(
                success=False,
                tool_name="edit_file",
                path=resolved_path,
                error=f"Path is a directory, not a file: {path}",
                error_code="IS_A_DIRECTORY",
            )
        if is_binary_file(resolved_path):
            return ToolResult(
                success=False,
                tool_name="edit_file",
                path=resolved_path,
                error=f"Cannot perform text edit on binary file: {resolved_path}",
                error_code="BINARY_FILE_NOT_EDITABLE",
            )

        orig_text, orig_encoding, current_hash = detect_encoding_and_read(resolved_path)
        orig_lf = orig_text.replace("\r\n", "\n")
        target_lf = target.replace("\r\n", "\n")
        rep_lf = replacement.replace("\r\n", "\n")

        raw_count = orig_text.count(target)
        if raw_count == 1:
            match_idx = orig_text.index(target)
            before_lf = orig_text[:match_idx].replace("\r\n", "\n")
            new_content = orig_text.replace(target, replacement, 1)
        elif raw_count > 1:
            occ_lines = [orig_text[: m.start()].count("\n") + 1 for m in re.finditer(re.escape(target), orig_text)]
            return ToolResult(
                success=False,
                tool_name="edit_file",
                path=resolved_path,
                error=(
                    f"Target snippet matched {raw_count} times in '{resolved_path}' (at lines {occ_lines[:10]}). "
                    "Include more surrounding context in 'target' so it matches uniquely once."
                ),
                error_code="AMBIGUOUS_TARGET",
                metadata={"match_count": raw_count, "lines": occ_lines[:10]},
            )
        else:
            lf_count = orig_lf.count(target_lf)
            if lf_count == 1:
                match_idx = orig_lf.index(target_lf)
                before_lf = orig_lf[:match_idx]
                new_lf = orig_lf.replace(target_lf, rep_lf, 1)
                new_content = new_lf.replace("\n", "\r\n") if "\r\n" in orig_text else new_lf
            elif lf_count > 1:
                occ_lines = [orig_lf[: m.start()].count("\n") + 1 for m in re.finditer(re.escape(target_lf), orig_lf)]
                return ToolResult(
                    success=False,
                    tool_name="edit_file",
                    path=resolved_path,
                    error=(
                        f"Target snippet matched {lf_count} times in '{resolved_path}' (at lines {occ_lines[:10]}). "
                        "Include more surrounding context in 'target' so it matches uniquely once."
                    ),
                    error_code="AMBIGUOUS_TARGET",
                    metadata={"match_count": lf_count, "lines": occ_lines[:10]},
                )
            else:
                orig_lines = orig_lf.splitlines()
                first_target_line = next((ln.strip() for ln in target_lf.splitlines() if ln.strip()), target_lf.strip())
                hint_parts: List[str] = []
                if first_target_line:
                    stripped_hits = [
                        (i + 1, ln)
                        for i, ln in enumerate(orig_lines)
                        if first_target_line in ln or ln.strip() == first_target_line
                    ]
                    if stripped_hits:
                        hint_parts.append(
                            "Possible near matches (check whitespace/indentation): "
                            + "; ".join(f"L{ln_no}: {ln_txt.strip()[:80]}" for ln_no, ln_txt in stripped_hits[:3])
                        )
                    else:
                        close = difflib.get_close_matches(
                            first_target_line,
                            [ln.strip() for ln in orig_lines if ln.strip()],
                            n=2,
                            cutoff=0.5,
                        )
                        if close:
                            hint_parts.append("Closest lines: " + "; ".join(repr(c[:80]) for c in close))
                hint_suffix = (" " + " ".join(hint_parts)) if hint_parts else ""
                return ToolResult(
                    success=False,
                    tool_name="edit_file",
                    path=resolved_path,
                    error=(
                        f"Target snippet not found in '{resolved_path}' ({len(orig_lines)} lines). "
                        f"Verify exact text and indentation with read_file before editing.{hint_suffix}"
                    ),
                    error_code="TARGET_NOT_FOUND",
                    metadata={"total_lines": len(orig_lines)},
                )

        if new_content == orig_text:
            return ToolResult(
                success=True,
                tool_name="edit_file",
                path=resolved_path,
                output="",
                metadata={
                    "old_hash": current_hash,
                    "new_hash": current_hash,
                    "has_changes": False,
                    "replacements": 0,
                    "total_lines": len(orig_lf.splitlines()),
                },
            )

        edit_line_start = before_lf.count("\n") + 1
        edit_line_end = edit_line_start + max(0, len(rep_lf.splitlines()) - 1)

        diff_lines = list(difflib.unified_diff(
            orig_text.splitlines(keepends=True),
            new_content.splitlines(keepends=True),
            fromfile=f"a/{os.path.basename(resolved_path)}",
            tofile=f"b/{os.path.basename(resolved_path)}",
            lineterm="",
        ))
        diff_text = "\n".join(diff_lines)

        parent_dir = os.path.dirname(resolved_path)
        tmp_name = f".tmp_{uuid.uuid4().hex}_{os.path.basename(resolved_path)}"
        tmp_path = os.path.join(parent_dir, tmp_name)
        write_encoding = orig_encoding if "replace" not in orig_encoding else "utf-8"
        content_bytes = new_content.encode(write_encoding)

        coordinator = _file_effect_coordinator(_effect_workspace_root(resolved_path, canon_ws))
        prepared = coordinator.prepare(
            "edit", resolved_path, run_id=task_id, tool_call_id=tool_call_id,
            canonical_args_hash=canonical_args_hash or _args_hash("edit_file", {"path": resolved_path, "target_sha256": compute_sha256(target.encode("utf-8")), "replacement_sha256": compute_sha256(replacement.encode("utf-8"))}),
            idempotency_key=idempotency_key, approval_id=approval_token,
        )

        try:
            with open(tmp_path, "wb") as f:
                f.write(content_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, resolved_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        _, _, new_hash = detect_encoding_and_read(resolved_path)
        expected_saved_hash = compute_sha256(content_bytes)
        if new_hash != expected_saved_hash:
            return ToolResult(
                success=False,
                tool_name="edit_file",
                path=resolved_path,
                error="Read-back hash verification failed after editing.",
                error_code="VERIFICATION_FAILED",
            )
        coordinator.commit(prepared)

        agent_audit.log(
            task_id="tool_exec",
            operation="edit_file",
            path=resolved_path,
            status="SUCCESS",
            details={
                "old_hash": current_hash,
                "new_hash": new_hash,
                "line_start": edit_line_start,
                "line_end": edit_line_end,
            },
        )

        return ToolResult(
            success=True,
            tool_name="edit_file",
            path=resolved_path,
            output=diff_text,
            metadata={
                "old_hash": current_hash,
                "new_hash": new_hash,
                "line_start": edit_line_start,
                "line_end": edit_line_end,
                "total_lines": len(new_content.replace("\r\n", "\n").splitlines()),
                "replacements": 1,
                "has_changes": True,
                "effect_id": prepared.effect_id,
                "undo_available": True,
            },
        )
    except PermissionDeniedError as pde:
        return ToolResult(
            success=False,
            tool_name="edit_file",
            path=path,
            error=pde.message,
            error_code=pde.code,
            metadata={"requires_approval": pde.requires_approval},
        )
    except SecurityContainmentError as sce:
        return ToolResult(
            success=False,
            tool_name="edit_file",
            path=path,
            error=sce.message,
            error_code=sce.code,
        )
    except DurableInverseUnavailable as exc:
        return ToolResult(success=False, tool_name="edit_file", path=path, error=str(exc), error_code=exc.code)
    except Exception as exc:
        return ToolResult(success=False, tool_name="edit_file", path=path, error=str(exc), error_code="EDIT_ERROR")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Move & Delete File
# ─────────────────────────────────────────────────────────────────────────────

def move_file(
    source_path: str,
    target_path: str,
    overwrite: bool = False,
    approval_token: Optional[str] = None,
    workspace_path: Optional[str] = None,
    task_id: Optional[str] = None,
    tool_call_id: Optional[str] = None,
    canonical_args_hash: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> ToolResult:
    """Moves or renames a file/directory within authorized workspace roots."""
    try:
        src_target, canon_ws = _resolve_workspace_scoped_path(source_path, workspace_path=workspace_path)
        dst_target, _ = _resolve_workspace_scoped_path(target_path, workspace_path=workspace_path)
        _assert_scoped_containment(src_target, canon_ws, source_path)
        _assert_scoped_containment(dst_target, canon_ws, target_path)
        # Enforce read on source and write on target
        read_token = approval_token
        write_token = approval_token
        if workspace_registry.get_policy() == AgentPolicy.REVIEW:
            if not workspace_registry.consume_approval_token(approval_token):
                raise PermissionDeniedError(
                    code="INVALID_APPROVAL",
                    message="Move approval is missing, unknown, or already consumed.",
                    requires_approval=True,
                )
            read_token = f"move_read_{uuid.uuid4().hex}"
            write_token = f"move_write_{uuid.uuid4().hex}"
            workspace_registry.register_approval_token(read_token)
            workspace_registry.register_approval_token(write_token)
        decision_src = enforce_operation_permission(AgentAction.READ, target_path=src_target, approval_token=read_token)
        decision_dst = enforce_operation_permission(AgentAction.WRITE, target_path=dst_target, approval_token=write_token)

        src_resolved = decision_src.resolved_path
        dst_resolved = decision_dst.resolved_path
        _assert_scoped_containment(src_resolved, canon_ws, source_path)
        _assert_scoped_containment(dst_resolved, canon_ws, target_path)

        if not os.path.exists(src_resolved):
            return ToolResult(success=False, tool_name="move_file", path=source_path, error=f"Source does not exist: {source_path}", error_code="FILE_NOT_FOUND")

        if os.path.exists(dst_resolved) and not overwrite:
            return ToolResult(success=False, tool_name="move_file", path=target_path, error=f"Destination already exists: {target_path}", error_code="DESTINATION_EXISTS")

        if os.path.splitdrive(src_resolved)[0].lower() != os.path.splitdrive(dst_resolved)[0].lower():
            raise DurableInverseUnavailable("Cross-volume move cannot guarantee an atomic durable inverse.")
        coordinator = _file_effect_coordinator(_effect_workspace_root(src_resolved, canon_ws))
        prepared = coordinator.prepare(
            "move", src_resolved, target=dst_resolved, run_id=task_id, tool_call_id=tool_call_id,
            canonical_args_hash=canonical_args_hash or _args_hash("move_file", {"source_path": src_resolved, "target_path": dst_resolved, "overwrite": overwrite}),
            idempotency_key=idempotency_key, approval_id=approval_token,
        )
        try:
            os.makedirs(os.path.dirname(dst_resolved), exist_ok=True)
            shutil.move(src_resolved, dst_resolved)
            coordinator.commit(prepared)
        except Exception as exc:
            coordinator.abort_uncommitted(
                prepared, str(exc),
                authorized_roots=workspace_registry.get_authorized_workspaces(),
            )
            raise

        agent_audit.log(task_id="tool_exec", operation="move_file", path=dst_resolved, status="SUCCESS", details={"from": src_resolved})

        return ToolResult(
            success=True,
            tool_name="move_file",
            path=dst_resolved,
            output=f"Moved '{src_resolved}' to '{dst_resolved}'",
            metadata={"effect_id": prepared.effect_id, "undo_available": True},
        )
    except PermissionDeniedError as pde:
        return ToolResult(success=False, tool_name="move_file", path=source_path, error=pde.message, error_code=pde.code, metadata={"requires_approval": pde.requires_approval})
    except DurableInverseUnavailable as exc:
        return ToolResult(success=False, tool_name="move_file", path=source_path, error=str(exc), error_code=exc.code)
    except Exception as exc:
        return ToolResult(success=False, tool_name="move_file", path=source_path, error=str(exc), error_code="MOVE_ERROR")


def delete_file(
    path: str,
    explicit_confirmed: bool = False,
    approval_token: Optional[str] = None,
    workspace_path: Optional[str] = None,
    run_id: Optional[str] = None,
    tool_call_id: Optional[str] = None,
    canonical_args_hash: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> ToolResult:
    """Deletes a file or directory strictly upon explicit confirmation and approval."""
    try:
        target_path, canon_ws = _resolve_workspace_scoped_path(path, workspace_path=workspace_path)
        _assert_scoped_containment(target_path, canon_ws, path)
        decision = enforce_operation_permission(
            AgentAction.DELETE,
            target_path=target_path,
            approval_token=approval_token,
            explicit_confirmed=explicit_confirmed,
        )
        resolved_path = decision.resolved_path
        _assert_scoped_containment(resolved_path, canon_ws, path)

        # TOCTOU revalidation
        revalidate_path_containment(resolved_path, workspace_registry.get_authorized_workspaces())

        if not os.path.exists(resolved_path):
            return ToolResult(success=False, tool_name="delete_file", path=path, error=f"Target does not exist: {path}", error_code="PATH_NOT_FOUND")

        authorized_roots = workspace_registry.get_authorized_workspaces()
        containing_roots = []
        for root in authorized_roots:
            try:
                target_abs = os.path.normcase(os.path.abspath(resolved_path))
                root_abs = os.path.normcase(os.path.abspath(root))
                if os.path.commonpath([target_abs, root_abs]) == root_abs:
                    containing_roots.append(root)
            except ValueError:
                continue
        if not containing_roots:
            return ToolResult(success=False, tool_name="delete_file", path=resolved_path, error="No containing workspace is authorized.", error_code="PATH_NOT_AUTHORIZED")
        effect_workspace = max(containing_roots, key=len)
        if os.path.normcase(resolved_path) == os.path.normcase(effect_workspace):
            return ToolResult(success=False, tool_name="delete_file", path=resolved_path, error="Workspace root cannot be deleted.", error_code="PROTECTED_ROOT")
        state_root = Path(effect_workspace) / ".datapilot"
        journal = EffectJournal(state_root / "effects.db")
        quarantine = QuarantineManager(state_root / "trash", journal)
        metadata = quarantine.quarantine(
            resolved_path,
            task_id=run_id or "tool_exec",
            approval_id=approval_token,
            run_id=run_id,
            tool_call_id=tool_call_id,
            canonical_args_hash=canonical_args_hash,
            idempotency_key=idempotency_key,
        )
        agent_audit.log(
            task_id="tool_exec",
            operation="quarantine_path",
            path=resolved_path,
            status="SUCCESS",
            details={"effect_id": metadata["effect_id"], "bytes": metadata["bytes"]},
        )
        return ToolResult(
            success=True,
            tool_name="delete_file",
            path=resolved_path,
            output=f"Moved to recoverable quarantine: {resolved_path}",
            metadata={"effect_id": metadata["effect_id"], "undo_available": True, "effect_class": "reversible"},
        )
    except PermissionDeniedError as pde:
        return ToolResult(success=False, tool_name="delete_file", path=path, error=pde.message, error_code=pde.code, metadata={"requires_approval": pde.requires_approval})
    except QuarantineError as exc:
        return ToolResult(success=False, tool_name="delete_file", path=path, error=str(exc), error_code="QUARANTINE_ERROR")
    except Exception as exc:
        return ToolResult(success=False, tool_name="delete_file", path=path, error=str(exc), error_code="DELETE_ERROR")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Controlled Command Execution
# ─────────────────────────────────────────────────────────────────────────────

# Global registry of running process PIDs for cancellation
_ACTIVE_PROCESSES: Dict[str, Any] = {}
_CANCELLED_TASKS: Set[str] = set()

# Disallowed shell interpreters and wrappers
_SHELL_INTERPRETERS: Set[str] = {
    "cmd.exe", "cmd", "powershell.exe", "powershell", "pwsh.exe", "pwsh",
    "bash.exe", "bash", "sh.exe", "sh", "wscript.exe", "wscript", "cscript.exe", "cscript",
}

# Diagnostic builtins implemented natively in Python without spawning any shell
_DIAGNOSTIC_BUILTINS: Set[str] = {
    "echo", "dir", "type", "ver", "vol", "cls",
}

# Destructive shell builtins strictly disallowed in execute_command.
# Directs callers to dedicated, audited, and permission-governed workspace tools.
_DISALLOWED_SHELL_BUILTINS: Set[str] = {
    "del", "erase", "rd", "rmdir", "copy", "move", "ren", "rename", "md", "mkdir",
}

# Dangerous shell metacharacters prohibited in shell builtin or command invocations.
# Blocks command chaining (&, &&, |, ||), redirection (>, >>, <), escaping (^),
# variable expansion (%, !), grouping ((), []), delimiters (;, ,, =), quoting breakouts (", ', `),
# and newline/null command separation (\n, \r, \0).
_DANGEROUS_SHELL_OPERATORS: Set[str] = {
    "&", "|", ">", "<", "^", "%", "!", "(", ")", ";", ",", "=", '"', "'", "`", "\n", "\r", "\0",
}


def _handle_native_echo(args: List[str]) -> Tuple[int, str, str]:
    """Natively handles echo without invoking cmd.exe."""
    text = " ".join(args) + "\n" if args else "\n"
    return 0, text, ""


def _handle_native_dir(args: List[str], cwd: str, authorized_workspaces: List[str]) -> Tuple[int, str, str]:
    """Natively handles directory listing without invoking cmd.exe."""
    target_dir = cwd
    bare_format = False
    for arg in args:
        if arg.lower() in ("/b", "-b"):
            bare_format = True
        elif not arg.startswith(("/", "-")):
            candidate = arg
            if not os.path.isabs(candidate):
                candidate = os.path.join(cwd, candidate)
            target_dir = revalidate_path_containment(candidate, authorized_workspaces)

    if not os.path.exists(target_dir):
        return 1, "", "File Not Found\n"

    if os.path.isfile(target_dir):
        stat = os.stat(target_dir)
        if bare_format:
            return 0, f"{os.path.basename(target_dir)}\n", ""
        mtime_str = time.strftime("%m/%d/%Y  %I:%M %p", time.localtime(stat.st_mtime))
        out = (
            f" Volume in drive C has no label.\n"
            f" Directory of {os.path.dirname(target_dir)}\n\n"
            f"{mtime_str}    {stat.st_size:>14,d} {os.path.basename(target_dir)}\n"
            f"               1 File(s) {stat.st_size:>14,d} bytes\n"
        )
        return 0, out, ""

    entries = []
    try:
        with os.scandir(target_dir) as it:
            for entry in it:
                try:
                    stat = entry.stat(follow_symlinks=False)
                    entries.append((entry.name, entry.is_dir(follow_symlinks=False), stat.st_size, stat.st_mtime))
                except OSError:
                    continue
    except Exception as exc:
        return 1, "", f"{exc}\n"

    entries.sort(key=lambda x: (not x[1], x[0].lower()))

    if bare_format:
        out = "\n".join(e[0] for e in entries) + ("\n" if entries else "")
        return 0, out, ""

    lines = [
        " Volume in drive C has no label.",
        f" Directory of {target_dir}\n",
    ]
    file_count = 0
    file_bytes = 0
    dir_count = 0
    for name, is_d, size, mtime in entries:
        mtime_str = time.strftime("%m/%d/%Y  %I:%M %p", time.localtime(mtime))
        if is_d:
            lines.append(f"{mtime_str}    <DIR>          {name}")
            dir_count += 1
        else:
            lines.append(f"{mtime_str}    {size:>14,d} {name}")
            file_count += 1
            file_bytes += size

    lines.append(f"              {file_count} File(s) {file_bytes:>14,d} bytes")
    lines.append(f"              {dir_count} Dir(s)")
    return 0, "\n".join(lines) + "\n", ""


def _handle_native_type(args: List[str], cwd: str, authorized_workspaces: List[str]) -> Tuple[int, str, str]:
    """Natively handles file display without invoking cmd.exe."""
    if not args:
        return 1, "", "The syntax of the command is incorrect.\n"
    target_arg = args[0]
    target = target_arg if os.path.isabs(target_arg) else os.path.join(cwd, target_arg)
    canon_target = revalidate_path_containment(target, authorized_workspaces)
    if not os.path.exists(canon_target):
        return 1, "", f"The system cannot find the file specified: {target_arg}\n"
    if os.path.isdir(canon_target):
        return 1, "", f"Access is denied: {target_arg}\n"
    with open(canon_target, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    return 0, content, ""


def _handle_native_ver() -> Tuple[int, str, str]:
    """Natively returns OS version without invoking cmd.exe."""
    if sys.platform == "win32":
        v = sys.getwindowsversion()
        return 0, f"Microsoft Windows [Version {v.major}.{v.minor}.{v.build}]\n", ""
    return 0, f"{sys.platform} {sys.version.split()[0]}\n", ""


def _handle_native_vol(cwd: str) -> Tuple[int, str, str]:
    """Natively returns volume information without invoking cmd.exe."""
    drive = os.path.splitdrive(cwd)[0] or "C:"
    return 0, f" Volume in drive {drive[0].upper()} has no label.\n Volume Serial Number is 0000-0000\n", ""


def _handle_native_cls() -> Tuple[int, str, str]:
    """Natively handles cls without invoking cmd.exe."""
    return 0, "", ""


def resolve_trusted_executable(
    cmd_name: str,
    cwd: str,
    authorized_workspaces: List[str],
) -> Tuple[Optional[str], str, Optional[str]]:
    """Resolves an executable strictly through trusted locations, preventing CWD binary shadowing.
    
    Returns (resolved_path, status, error_message).
    """
    clean_cmd = cmd_name.strip('"\'')
    if not clean_cmd:
        return None, "EMPTY_COMMAND", "Executable name cannot be empty."

    base_name = os.path.basename(clean_cmd).lower()

    # 1. Block shell interpreters explicitly
    if base_name in _SHELL_INTERPRETERS or clean_cmd.lower() in _SHELL_INTERPRETERS:
        return None, "UNTRUSTED_SHELL_OPERATOR", f"Direct invocation of shell interpreter '{base_name}' is disallowed."

    # 2. Block batch scripts explicitly from workspace/untrusted execution
    if base_name.endswith((".bat", ".cmd")):
        return None, "UNTRUSTED_BATCH_FILE", f"Executing batch script '{clean_cmd}' is disallowed due to Windows shell interpretation risks."

    # 3. Explicit path specified (contains slashes)
    if "/" in clean_cmd or "\\" in clean_cmd:
        target_path = clean_cmd if os.path.isabs(clean_cmd) else os.path.join(cwd, clean_cmd)
        target_norm = os.path.normpath(target_path)
        if not os.path.exists(target_norm):
            return None, "EXECUTABLE_NOT_FOUND", f"Executable not found: {clean_cmd}"
        if target_norm.lower().endswith((".bat", ".cmd")):
            return None, "UNTRUSTED_BATCH_FILE", f"Executing workspace batch script '{clean_cmd}' is disallowed."
        return target_norm, "OK", None

    # 4. Bare command lookup: Prevent CWD binary shadowing!
    # Build trusted PATH containing venv and system PATH, strictly excluding cwd and workspaces
    trusted_dirs: List[str] = []
    venv_scripts = os.path.join(sys.prefix, "Scripts")
    if os.path.isdir(venv_scripts):
        trusted_dirs.append(venv_scripts)
    if os.path.isdir(sys.prefix):
        trusted_dirs.append(sys.prefix)

    system_path = os.environ.get("PATH", "").split(os.pathsep)
    norm_cwd = os.path.normcase(os.path.realpath(cwd))
    for p in system_path:
        if not p or not os.path.isdir(p):
            continue
        try:
            real_p = os.path.normcase(os.path.realpath(p))
            # Exclude current working directory from PATH search
            if real_p == norm_cwd or real_p.startswith(norm_cwd + os.sep):
                continue
            # Exclude any authorized workspace directory from PATH search
            if any(real_p == os.path.normcase(os.path.realpath(ws)) or real_p.startswith(os.path.normcase(os.path.realpath(ws)) + os.sep) for ws in authorized_workspaces):
                continue
            trusted_dirs.append(p)
        except Exception:
            continue

    trusted_path_str = os.pathsep.join(trusted_dirs)
    resolved = shutil.which(clean_cmd, path=trusted_path_str)

    if not resolved:
        # Fallback for Python invocation if python is requested
        if clean_cmd.lower() in ("python", "python3", "python.exe"):
            resolved = sys.executable
        else:
            return None, "EXECUTABLE_NOT_FOUND", f"Executable '{clean_cmd}' not found on trusted system PATH."

    if resolved.lower().endswith((".bat", ".cmd")):
        # System batch file from trusted system directory (e.g. npm.cmd)
        return resolved, "TRUSTED_BATCH", None

    return resolved, "OK", None


def execute_command(
    command: str,
    args: Optional[List[str]] = None,
    cwd: Optional[str] = None,
    path: Optional[str] = None,
    workspace_path: Optional[str] = None,
    timeout_seconds: int = 30,
    max_output_chars: int = 50000,
    task_id: str = "default_cmd",
    approval_token: Optional[str] = None,
    allow_reduced_isolation: bool = False,
) -> ToolResult:
    """Executes an approved terminal command using structured arguments, timeout, tree termination, and output limits."""
    try:
        authorized_workspaces = workspace_registry.get_authorized_workspaces()
        raw_cwd = cwd or path or workspace_path or workspace_registry.get_active_workspace()

        if not raw_cwd or not str(raw_cwd).strip():
            return ToolResult(
                success=False,
                tool_name="execute_command",
                error="No workspace directory set as working directory.",
                error_code="NO_CWD",
            )

        target_cwd, canon_ws = _resolve_workspace_scoped_path(str(raw_cwd), workspace_path=workspace_path)
        _assert_scoped_containment(target_cwd, canon_ws, str(raw_cwd))
        decision = enforce_operation_permission(
            AgentAction.EXECUTE_COMMAND,
            target_path=target_cwd,
            command=command,
            approval_token=approval_token,
        )
        canon_cwd = decision.resolved_path
        _assert_scoped_containment(canon_cwd, canon_ws, str(raw_cwd))

        # Prepare invocation list
        if args and isinstance(args, list):
            cmd_list = [a for a in args]
        else:
            try:
                cmd_list = shlex.split(command, posix=False if sys.platform == "win32" else True)
            except Exception:
                cmd_list = command.split()

        if cmd_list:
            cmd_list = [
                t[1:-1] if ((t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'"))) and len(t) >= 2 else t
                for t in cmd_list
            ]

        if not cmd_list:
            return ToolResult(success=False, tool_name="execute_command", error="Empty command string.", error_code="EMPTY_COMMAND")

        # Check for shell builtins or cmd.exe wrappers
        first_token = cmd_list[0] if cmd_list else ""
        cleaned_first = first_token.split(";")[0].split(",")[0].split("=")[0].strip("() \t'\"")
        first_lower = cleaned_first.lower()
        first_base = os.path.basename(first_lower)

        # 1. Fail closed on destructive builtins (del, erase, rmdir, rd, copy, move, etc.)
        if first_lower in _DISALLOWED_SHELL_BUILTINS or any(t.lower().split(";")[0].split(",")[0].strip("() \t'\"") in _DISALLOWED_SHELL_BUILTINS for t in cmd_list):
            disallowed = first_lower if first_lower in _DISALLOWED_SHELL_BUILTINS else [t for t in cmd_list if t.lower().split(";")[0].split(",")[0].strip("() \t'\"") in _DISALLOWED_SHELL_BUILTINS][0]
            return ToolResult(
                success=False,
                tool_name="execute_command",
                path=canon_cwd,
                error=f"Shell builtin '{disallowed}' is disallowed in execute_command. Use dedicated workspace tools (delete_file, move_file, create_file) instead.",
                error_code="BUILTIN_DISALLOWED",
            )

        # 2. Block direct invocation of shell interpreters (cmd.exe, cmd, powershell, etc.)
        if first_base in _SHELL_INTERPRETERS or first_lower in _SHELL_INTERPRETERS:
            return ToolResult(
                success=False,
                tool_name="execute_command",
                path=canon_cwd,
                error=f"Direct invocation of shell interpreter '{first_base}' is disallowed.",
                error_code="UNTRUSTED_SHELL_OPERATOR",
            )

        # 3. Native execution of read-only diagnostic builtins (echo, dir, type, ver, vol, cls)
        # ZERO subprocess or cmd.exe spawned!
        if first_lower in _DIAGNOSTIC_BUILTINS or first_token.lower() in _DIAGNOSTIC_BUILTINS:
            # Check for shell metacharacters in raw command and tokens
            if any(op in command for op in _DANGEROUS_SHELL_OPERATORS) or any(any(op in t for op in _DANGEROUS_SHELL_OPERATORS) for t in cmd_list):
                return ToolResult(
                    success=False,
                    tool_name="execute_command",
                    path=canon_cwd,
                    error="Command contains untrusted shell operators or quoting metacharacters not permitted in shell builtins.",
                    error_code="UNTRUSTED_SHELL_OPERATOR",
                )

            start_time = time.time()
            try:
                if first_lower == "echo":
                    exit_code, stdout_data, stderr_data = _handle_native_echo(cmd_list[1:])
                elif first_lower == "dir":
                    exit_code, stdout_data, stderr_data = _handle_native_dir(cmd_list[1:], canon_cwd, authorized_workspaces)
                elif first_lower == "type":
                    exit_code, stdout_data, stderr_data = _handle_native_type(cmd_list[1:], canon_cwd, authorized_workspaces)
                elif first_lower == "ver":
                    exit_code, stdout_data, stderr_data = _handle_native_ver()
                elif first_lower == "vol":
                    exit_code, stdout_data, stderr_data = _handle_native_vol(canon_cwd)
                elif first_lower == "cls":
                    exit_code, stdout_data, stderr_data = _handle_native_cls()
                else:
                    exit_code, stdout_data, stderr_data = 0, "", ""
            except SecurityContainmentError as sce:
                return ToolResult(
                    success=False,
                    tool_name="execute_command",
                    path=canon_cwd,
                    error=f"Target path is outside authorized workspace boundaries: {sce.message}",
                    error_code="PATH_NOT_AUTHORIZED",
                )

            duration_ms = int((time.time() - start_time) * 1000)
            clean_stdout = redact_secrets(stdout_data or "")
            clean_stderr = redact_secrets(stderr_data or "")
            is_truncated = False
            if len(clean_stdout) > max_output_chars:
                clean_stdout = clean_stdout[:max_output_chars] + f"\n\n[OUTPUT TRUNCATED: Exceeded {max_output_chars} character limit]"
                is_truncated = True

            agent_audit.log(
                task_id=task_id,
                operation="execute_command",
                command=command,
                exit_code=exit_code,
                status="SUCCESS" if exit_code == 0 else "FAILED",
                details={"native_diagnostic": True, "duration_ms": duration_ms},
            )

            return ToolResult(
                success=(exit_code == 0),
                tool_name="execute_command",
                path=canon_cwd,
                output={
                    "command": redact_secrets(command),
                    "exit_code": exit_code,
                    "stdout": clean_stdout,
                    "stderr": clean_stderr,
                    "duration_ms": duration_ms,
                    "timed_out": False,
                    "cancelled": False,
                    "is_truncated": is_truncated,
                },
                error=clean_stderr if exit_code != 0 else None,
                error_code="COMMAND_FAILED" if exit_code != 0 else None,
                metadata={"cwd": canon_cwd, "duration_ms": duration_ms, "native": True},
            )

        # 4. Standard Executable Runner
        # Block dangerous chaining and redirection operators in raw command
        if any(op in command for op in ("&", "|", ">", "<", "^", "\n", "\r", "\0")):
            return ToolResult(
                success=False,
                tool_name="execute_command",
                path=canon_cwd,
                error="Command contains untrusted shell operators ('&', '|', '>', '<', '^') not permitted in terminal commands.",
                error_code="UNTRUSTED_SHELL_OPERATOR",
            )

        # Resolve trusted executable and protect against CWD binary shadowing
        resolved_exe, exe_status, exe_err = resolve_trusted_executable(cmd_list[0], canon_cwd, authorized_workspaces)
        if exe_status == "UNTRUSTED_BATCH_FILE":
            return ToolResult(
                success=False,
                tool_name="execute_command",
                path=canon_cwd,
                error=exe_err or "Executing untrusted batch scripts (.bat, .cmd) is disallowed.",
                error_code="UNTRUSTED_BATCH_FILE",
            )
        if exe_status == "UNTRUSTED_SHELL_OPERATOR":
            return ToolResult(
                success=False,
                tool_name="execute_command",
                path=canon_cwd,
                error=exe_err or "Shell interpreter invocation disallowed.",
                error_code="UNTRUSTED_SHELL_OPERATOR",
            )
        if exe_status == "EXECUTABLE_NOT_FOUND" or not resolved_exe:
            return ToolResult(
                success=False,
                tool_name="execute_command",
                path=canon_cwd,
                error=exe_err or f"Executable '{cmd_list[0]}' not found.",
                error_code="EXECUTABLE_NOT_FOUND",
            )

        if exe_status == "TRUSTED_BATCH":
            # For trusted system batch scripts (e.g. npm.cmd), ensure arguments do not contain batch escape characters
            for token in cmd_list[1:]:
                if any(op in token for op in ("%", "!", "&", "|", ">", "<", "^", '"', "\n", "\r")):
                    return ToolResult(
                        success=False,
                        tool_name="execute_command",
                        path=canon_cwd,
                        error="Arguments to batch scripts cannot contain shell expansion or redirection characters ('%', '!', '&', '|', '>', '<').",
                        error_code="UNTRUSTED_SHELL_OPERATOR",
                    )

        cmd_list[0] = resolved_exe



        safe_env = {
            key: os.environ[key]
            for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT")
            if key in os.environ
        }
        manifest = CommandManifest.create(
            executable=resolved_exe,
            argv=cmd_list,
            cwd=canon_cwd,
            read_paths=(canon_cwd,),
            write_paths=(canon_cwd,),
            env=safe_env,
            limits=CommandLimits(timeout_seconds=max(1, min(int(timeout_seconds), 3600))),
            effect_class="non_reversible",
        )
        try:
            broker_result = command_broker.run(
                manifest,
                allow_reduced_isolation=bool(approval_token and allow_reduced_isolation),
            )
        except SandboxUnavailableError as exc:
            return ToolResult(
                success=False,
                tool_name="execute_command",
                path=canon_cwd,
                error=str(exc),
                error_code="REDUCED_ISOLATION_APPROVAL_REQUIRED",
                metadata={"isolation_mode": "unavailable", "manifest_hash": manifest.manifest_hash},
            )

        timed_out = broker_result.timed_out
        cancelled = task_id in _CANCELLED_TASKS
        _CANCELLED_TASKS.discard(task_id)
        duration_ms = broker_result.duration_ms
        exit_code = -1 if cancelled else broker_result.exit_code
        stdout_data, stderr_data = broker_result.stdout, broker_result.stderr

        # Redact secrets from output and command
        clean_stdout = redact_secrets(stdout_data or "")
        clean_stderr = redact_secrets(stderr_data or "")

        # Truncate if exceeds limit
        is_truncated = False
        if len(clean_stdout) > max_output_chars:
            clean_stdout = clean_stdout[:max_output_chars] + f"\n\n[OUTPUT TRUNCATED: Exceeded {max_output_chars} character limit]"
            is_truncated = True

        if len(clean_stderr) > max_output_chars:
            clean_stderr = clean_stderr[:max_output_chars] + f"\n\n[STDERR TRUNCATED: Exceeded {max_output_chars} character limit]"
            is_truncated = True

        status_str = "SUCCESS" if (exit_code == 0 and not timed_out and not cancelled) else ("CANCELLED" if cancelled else "FAILED")
        agent_audit.log(
            task_id=task_id,
            operation="execute_command",
            command=command,
            exit_code=exit_code,
            status=status_str,
            details={"duration_ms": duration_ms, "timed_out": timed_out, "cancelled": cancelled},
        )

        success = (exit_code == 0) and not timed_out and not cancelled

        if timed_out:
            err_code = "TIMEOUT"
        elif cancelled:
            err_code = "CANCELLED"
        elif not success:
            err_code = "COMMAND_FAILED"
        else:
            err_code = None

        return ToolResult(
            success=success,
            tool_name="execute_command",
            path=canon_cwd,
            output={
                "command": redact_secrets(command),
                "exit_code": exit_code,
                "stdout": clean_stdout,
                "stderr": clean_stderr,
                "duration_ms": duration_ms,
                "timed_out": timed_out,
                "cancelled": cancelled,
                "is_truncated": is_truncated,
            },
            error=clean_stderr if not success else None,
            error_code=err_code,
            metadata={
                "cwd": canon_cwd,
                "duration_ms": duration_ms,
                "isolation_mode": broker_result.isolation_mode,
                "manifest_hash": broker_result.manifest_hash,
                "job_enforced": broker_result.job_enforced,
                "isolation_warning": broker_result.warning,
            },
        )
    except PermissionDeniedError as pde:
        return ToolResult(
            success=False,
            tool_name="execute_command",
            error=pde.message,
            error_code=pde.code,
            metadata={"requires_approval": pde.requires_approval, "details": pde.approval_details},
        )
    except SecurityContainmentError as sce:
        return ToolResult(
            success=False,
            tool_name="execute_command",
            path=str(target_cwd) if "target_cwd" in locals() else None,
            error=sce.message,
            error_code=sce.code,
        )
    except Exception as exc:
        return ToolResult(success=False, tool_name="execute_command", error=str(exc), error_code="EXECUTION_ERROR")


def cancel_running_command(task_id: str) -> bool:
    """Cancel only a broker-owned command; PID-only termination is unsafe."""
    _CANCELLED_TASKS.add(task_id)
    proc = _ACTIVE_PROCESSES.get(task_id)
    if proc:
        terminate_tree = getattr(proc, "terminate_tree", None)
        if callable(terminate_tree):
            terminate_tree()
            return True
    return False



def _kill_process_tree(pid: int) -> bool:
    """Legacy fail-closed shim.

    A PID is not durable process identity and can be reused.  Callers must
    retain the broker-owned ``SandboxedProcess`` and invoke ``terminate_tree``
    so the non-breakaway Job Object is closed.  This shim intentionally does
    not spawn ``taskkill`` or signal an unverified PID.
    """
    return False


# ─────────────────────────────────────────────────────────────────────────────
# 9. Verification Runner
# ─────────────────────────────────────────────────────────────────────────────

def run_verification(
    task_id: str,
    checks: List[Dict[str, Any]],
    trace_id: Optional[str] = None,
    plan_version: Optional[str] = None,
    grant_ids: Optional[List[str]] = None,
    approval_token: Optional[str] = None,
) -> ToolResult:
    """Run scoped checks; every filesystem/process check needs a bound approval."""
    results = []
    all_passed = True

    for check in checks:
        check_type = check.get("type", "file_exists")
        desc = check.get("description", check_type)
        check_plan = str(check.get("plan_version") or plan_version or "")
        check_grants = list(check.get("grant_ids") or grant_ids or [])
        check_approval = check.get("approval_token") or approval_token

        try:
            if check_type in {"file_exists", "file_contains"}:
                p = check.get("path", "")
                if not p or not str(p).strip():
                    raise PermissionDeniedError(code="MISSING_TARGET_PATH", message="Verification file path is required.")
                normalized_args = {"path": str(p)}
                if check_type == "file_contains":
                    normalized_args["expected"] = str(check.get("expected", ""))
                # Workspace containment is checked before consuming the bound
                # approval so a scope mismatch cannot burn an otherwise valid token.
                canonical_candidate = revalidate_path_containment(
                    str(p), workspace_registry.get_authorized_workspaces()
                )
                denied, deny_reason = workspace_registry.is_explicitly_denied(canonical_candidate)
                if denied:
                    raise PermissionDeniedError(
                        code="EXPLICITLY_DENIED",
                        message=f"Access to '{canonical_candidate}' is denied: {deny_reason}",
                        action=AgentAction.READ.value,
                        path=canonical_candidate,
                    )
                authorize_tool_call(
                    task_id,
                    check_plan,
                    f"verification_{check_type}",
                    normalized_args,
                    check_grants,
                    approval_token=check_approval,
                )
                # The exact bound approval above has already been validated and
                # consumed. Bridge only that same opaque token into the legacy
                # filesystem gate; it remains one-use and path-scoped.
                workspace_registry.register_approval_token(str(check_approval))
                decision = enforce_operation_permission(
                    AgentAction.READ,
                    target_path=canonical_candidate,
                    approval_token=check_approval,
                )
                canonical_path = decision.resolved_path

                if check_type == "file_exists":
                    passed = os.path.exists(canonical_path)
                    details: Any = f"Path '{canonical_path}' exists: {passed}"
                else:
                    expected = normalized_args["expected"]
                    passed = False
                    if os.path.isfile(canonical_path):
                        text, _, _ = detect_encoding_and_read(canonical_path)
                        passed = expected in text
                    details = f"Expected snippet in '{canonical_path}': {passed}"

            elif check_type == "command_exit_zero":
                cmd = str(check.get("command", ""))
                cwd = str(check.get("cwd") or workspace_registry.get_active_workspace() or "")
                normalized_args = {"type": "command_exit_zero", "command": cmd, "cwd": cwd}
                canonical_cwd = revalidate_path_containment(cwd, workspace_registry.get_authorized_workspaces())
                authorize_tool_call(
                    task_id,
                    check_plan,
                    "run_verification",
                    normalized_args,
                    check_grants,
                    approval_token=check_approval,
                )
                # Bridge the caller-supplied, already-bound token into the legacy
                # subprocess gate. No token is generated or broadened here.
                workspace_registry.register_approval_token(check_approval)
                res = execute_command(
                    command=cmd,
                    cwd=canonical_cwd,
                    task_id=f"verify_{task_id}",
                    approval_token=check_approval,
                )
                passed = res.success and (res.output or {}).get("exit_code") == 0
                details = res.output if res.success else {"error": res.error, "error_code": res.error_code}
            else:
                passed = False
                details = f"Unsupported verification check type: {check_type}"
        except PermissionDeniedError as exc:
            passed = False
            details = {"error": exc.message, "error_code": exc.code}
        except SecurityContainmentError as exc:
            passed = False
            details = {"error": exc.message, "error_code": exc.code}

        results.append({"description": desc, "passed": passed, "details": details})
        if not passed:
            all_passed = False

    agent_audit.log(
        task_id=task_id,
        trace_id=trace_id,
        operation="run_verification",
        status="SUCCESS" if all_passed else "FAILED",
        verification_status="PASSED" if all_passed else "FAILED",
        details={"checks_total": len(checks), "all_passed": all_passed, "checks": results},
    )

    return ToolResult(
        success=all_passed,
        tool_name="run_verification",
        output={"all_passed": all_passed, "checks": results},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 10. Project Structure & Manifest Inspector
# ─────────────────────────────────────────────────────────────────────────────

def inspect_project_structure(workspace_path: Optional[str] = None, path: Optional[str] = None) -> ToolResult:
    """Inspects an authorized workspace to identify project type, manifests, dependencies, and entry points."""
    target_ws: Optional[str] = None
    try:
        authorized_roots = workspace_registry.get_authorized_workspaces()
        if path is not None and str(path).strip():
            scoped_path, canon_ws = _resolve_workspace_scoped_path(str(path), workspace_path=workspace_path)
            _assert_scoped_containment(scoped_path, canon_ws, str(path))
            target_ws = scoped_path
        else:
            target_ws = workspace_path or workspace_registry.get_active_workspace()
        if not target_ws:
            return ToolResult(
                success=False,
                tool_name="inspect_project_structure",
                error="No authorized workspace set.",
                error_code="NO_WORKSPACE",
            )
        canon_ws = revalidate_path_containment(target_ws, authorized_roots)
        if workspace_path is not None:
            canon_scope = revalidate_path_containment(workspace_path, authorized_roots)
            _assert_scoped_containment(canon_ws, canon_scope, str(path or target_ws))
    except PermissionDeniedError as pde:
        return ToolResult(
            success=False,
            tool_name="inspect_project_structure",
            path=path or workspace_path or target_ws,
            error=pde.message,
            error_code=pde.code,
        )
    except SecurityContainmentError as sce:
        return ToolResult(
            success=False,
            tool_name="inspect_project_structure",
            path=workspace_path or target_ws,
            error=sce.message,
            error_code=sce.code,
        )

    if not os.path.isdir(canon_ws):
        return ToolResult(
            success=False,
            tool_name="inspect_project_structure",
            path=canon_ws,
            error="Workspace path is not a directory",
            error_code="NOT_A_DIRECTORY",
        )

    project_info: Dict[str, Any] = {
        "workspace_path": canon_ws,
        "project_types": [],
        "manifests": {},
        "entry_points": [],
        "key_directories": [],
        "test_frameworks": [],
    }

    try:
        top_entries = os.listdir(canon_ws)
    except Exception as e:
        return ToolResult(
            success=False,
            tool_name="inspect_project_structure",
            path=canon_ws,
            error=f"Cannot list workspace: {e}",
            error_code="DIRECTORY_READ_FAILED",
        )

    for entry in top_entries:
        full_p = os.path.join(canon_ws, entry)
        if os.path.isdir(full_p) and not is_excluded_directory(entry):
            project_info["key_directories"].append(entry)

    # 1. Python Detection
    pyproject_p = os.path.join(canon_ws, "pyproject.toml")
    requirements_p = os.path.join(canon_ws, "requirements.txt")
    setup_py_p = os.path.join(canon_ws, "setup.py")

    if os.path.isfile(pyproject_p) or os.path.isfile(requirements_p) or os.path.isfile(setup_py_p) or any(e.endswith(".py") for e in top_entries):
        project_info["project_types"].append("python")
        if os.path.isfile(pyproject_p):
            try:
                text, _, _ = detect_encoding_and_read(pyproject_p, max_bytes=65536)
                deps = []
                for line in text.splitlines():
                    line_s = line.strip()
                    if line_s.startswith('"') or line_s.startswith("'"):
                        clean_dep = line_s.strip('"\' ,')
                        if clean_dep and not clean_dep.startswith("["):
                            deps.append(clean_dep)
                project_info["manifests"]["pyproject.toml"] = {
                    "exists": True,
                    "sample_dependencies": deps[:15],
                }
            except Exception:
                project_info["manifests"]["pyproject.toml"] = {"exists": True}

        if os.path.isfile(requirements_p):
            try:
                text, _, _ = detect_encoding_and_read(requirements_p, max_bytes=65536)
                reqs = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]
                project_info["manifests"]["requirements.txt"] = {
                    "count": len(reqs),
                    "dependencies": reqs[:20],
                }
            except Exception:
                project_info["manifests"]["requirements.txt"] = {"exists": True}

        if os.path.isfile(os.path.join(canon_ws, "pytest.ini")) or any("test" in d.lower() for d in project_info["key_directories"]):
            project_info["test_frameworks"].append("pytest")

        for cand in ["main.py", "app.py", "server.py", "wsgi.py", "manage.py"]:
            if os.path.isfile(os.path.join(canon_ws, cand)):
                project_info["entry_points"].append(cand)
            elif os.path.isfile(os.path.join(canon_ws, "src", cand)):
                project_info["entry_points"].append(f"src/{cand}")

    # 2. Node.js / JavaScript / TypeScript Detection
    package_json_p = os.path.join(canon_ws, "package.json")
    if os.path.isfile(package_json_p):
        project_info["project_types"].append("node")
        try:
            import json as _json
            text, _, _ = detect_encoding_and_read(package_json_p, max_bytes=65536)
            pkg = _json.loads(text)
            project_info["manifests"]["package.json"] = {
                "name": pkg.get("name"),
                "version": pkg.get("version"),
                "main": pkg.get("main"),
                "scripts": list(pkg.get("scripts", {}).keys()),
                "dependencies_count": len(pkg.get("dependencies", {})),
                "devDependencies_count": len(pkg.get("devDependencies", {})),
            }
            if pkg.get("main"):
                project_info["entry_points"].append(pkg.get("main"))
            if "scripts" in pkg:
                if "test" in pkg["scripts"]:
                    project_info["test_frameworks"].append("npm test")
        except Exception:
            project_info["manifests"]["package.json"] = {"exists": True}

    # 3. Rust Detection
    cargo_toml_p = os.path.join(canon_ws, "Cargo.toml")
    if os.path.isfile(cargo_toml_p):
        project_info["project_types"].append("rust")
        project_info["manifests"]["Cargo.toml"] = {"exists": True}
        if os.path.isfile(os.path.join(canon_ws, "src", "main.rs")):
            project_info["entry_points"].append("src/main.rs")
        elif os.path.isfile(os.path.join(canon_ws, "src", "lib.rs")):
            project_info["entry_points"].append("src/lib.rs")

    agent_audit.log(
        task_id="",
        operation="inspect_project_structure",
        path=canon_ws,
        status="SUCCESS",
        details={"project_types": project_info["project_types"]},
    )

    return ToolResult(
        success=True,
        tool_name="inspect_project_structure",
        path=canon_ws,
        output=project_info,
        metadata={"project_types": project_info["project_types"]},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 11. Code Relationship & Symbol Reference Tracer
# ─────────────────────────────────────────────────────────────────────────────

def trace_code_relationships(
    workspace_path: Optional[str] = None,
    target_symbol: str = "",
    target_file: Optional[str] = None,
) -> ToolResult:
    """Traces definitions, call sites, and imports for a function, class, or symbol across the workspace."""
    try:
        authorized_roots = workspace_registry.get_authorized_workspaces()
        target_ws = workspace_path or workspace_registry.get_active_workspace()
        if not target_ws:
            return ToolResult(
                success=False,
                tool_name="trace_code_relationships",
                error="No authorized workspace set.",
                error_code="NO_WORKSPACE",
            )
        canon_ws = revalidate_path_containment(target_ws, authorized_roots)
    except SecurityContainmentError as sce:
        return ToolResult(
            success=False,
            tool_name="trace_code_relationships",
            path=workspace_path or target_ws,
            error=sce.message,
            error_code=sce.code,
        )

    clean_symbol = target_symbol.strip()
    if not clean_symbol:
        return ToolResult(
            success=False,
            tool_name="trace_code_relationships",
            error="Target symbol cannot be empty",
            error_code="INVALID_ARGUMENTS",
        )

    import ast

    definitions: List[Dict[str, Any]] = []
    callers: List[Dict[str, Any]] = []
    imports: List[Dict[str, Any]] = []

    files_to_scan: List[str] = []
    if target_file:
        try:
            scoped_tf, _ = _resolve_workspace_scoped_path(target_file, workspace_path=canon_ws)
            canon_tf = revalidate_path_containment(scoped_tf, authorized_roots)
            _assert_scoped_containment(canon_tf, canon_ws, target_file)
            if not os.path.exists(canon_tf) or not os.path.isfile(canon_tf):
                return ToolResult(
                    success=False,
                    tool_name="trace_code_relationships",
                    path=target_file,
                    error=f"Target file does not exist or is not a file: {target_file}",
                    error_code="FILE_NOT_FOUND",
                )
            files_to_scan.append(canon_tf)
        except PermissionDeniedError as pde:
            return ToolResult(
                success=False,
                tool_name="trace_code_relationships",
                path=target_file,
                error=pde.message,
                error_code=pde.code,
            )
        except SecurityContainmentError as sce:
            return ToolResult(
                success=False,
                tool_name="trace_code_relationships",
                path=target_file,
                error=sce.message,
                error_code=sce.code,
            )
    else:
        for root, dirs, files in os.walk(canon_ws):
            dirs[:] = [d for d in dirs if not is_excluded_directory(d)]
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in (".py", ".js", ".jsx", ".ts", ".tsx"):
                    files_to_scan.append(os.path.join(root, file))
                if len(files_to_scan) >= 200:
                    break
            if len(files_to_scan) >= 200:
                break

    for file_path in files_to_scan:
        rel_path = os.path.relpath(file_path, canon_ws).replace("\\", "/")
        ext = os.path.splitext(file_path)[1].lower()

        try:
            content, _, _ = detect_encoding_and_read(file_path, max_bytes=524288)
        except Exception:
            continue

        if ext == ".py":
            try:
                tree = ast.parse(content, filename=file_path)
            except SyntaxError:
                _scan_symbol_regex(content, clean_symbol, rel_path, definitions, callers, imports)
                continue

            class ASTVisitor(ast.NodeVisitor):
                def __init__(self):
                    self.current_function: Optional[str] = None
                    self.current_class: Optional[str] = None

                def visit_ClassDef(self, node):
                    prev = self.current_class
                    self.current_class = node.name
                    if node.name == clean_symbol:
                        definitions.append({
                            "type": "class",
                            "symbol": node.name,
                            "file": rel_path,
                            "line": node.lineno,
                            "signature": f"class {node.name}",
                        })
                    self.generic_visit(node)
                    self.current_class = prev

                def visit_FunctionDef(self, node):
                    prev = self.current_function
                    self.current_function = node.name
                    if node.name == clean_symbol:
                        definitions.append({
                            "type": "function",
                            "symbol": node.name,
                            "file": rel_path,
                            "line": node.lineno,
                            "enclosing_class": self.current_class,
                        })
                    self.generic_visit(node)
                    self.current_function = prev

                def visit_AsyncFunctionDef(self, node):
                    self.visit_FunctionDef(node)

                def visit_Call(self, node):
                    called_name = None
                    if isinstance(node.func, ast.Name):
                        called_name = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        called_name = node.func.attr

                    if called_name == clean_symbol:
                        callers.append({
                            "symbol": clean_symbol,
                            "file": rel_path,
                            "line": node.lineno,
                            "caller_function": self.current_function or "<module>",
                            "caller_class": self.current_class,
                        })
                    self.generic_visit(node)

                def visit_Import(self, node):
                    for alias in node.names:
                        if alias.name == clean_symbol or alias.asname == clean_symbol:
                            imports.append({
                                "symbol": clean_symbol,
                                "file": rel_path,
                                "line": node.lineno,
                                "module": alias.name,
                            })

                def visit_ImportFrom(self, node):
                    for alias in node.names:
                        if alias.name == clean_symbol or alias.asname == clean_symbol:
                            imports.append({
                                "symbol": clean_symbol,
                                "file": rel_path,
                                "line": node.lineno,
                                "module": node.module or "",
                            })

            visitor = ASTVisitor()
            visitor.visit(tree)

        elif ext in (".js", ".jsx", ".ts", ".tsx"):
            _scan_symbol_regex(content, clean_symbol, rel_path, definitions, callers, imports)

    res_summary = {
        "symbol": clean_symbol,
        "definitions_count": len(definitions),
        "callers_count": len(callers),
        "imports_count": len(imports),
        "definitions": definitions,
        "callers": callers,
        "imports": imports,
    }

    return ToolResult(
        success=True,
        tool_name="trace_code_relationships",
        path=canon_ws,
        output=res_summary,
        metadata={"definitions_count": len(definitions), "callers_count": len(callers)},
    )


def _scan_symbol_regex(
    content: str,
    symbol: str,
    rel_path: str,
    definitions: List[Dict[str, Any]],
    callers: List[Dict[str, Any]],
    imports: List[Dict[str, Any]],
) -> None:
    lines = content.splitlines()
    def_pat = re.compile(rf"\b(function|def|class|const|let|var)\s+{re.escape(symbol)}\b")
    call_pat = re.compile(rf"\b{re.escape(symbol)}\s*\(")
    import_pat = re.compile(rf"\b(import|from)\b.*?\b{re.escape(symbol)}\b")

    for idx, line in enumerate(lines, 1):
        if def_pat.search(line):
            definitions.append({
                "type": "definition",
                "symbol": symbol,
                "file": rel_path,
                "line": idx,
                "snippet": line.strip()[:100],
            })
        elif call_pat.search(line):
            callers.append({
                "symbol": symbol,
                "file": rel_path,
                "line": idx,
                "snippet": line.strip()[:100],
            })
        elif import_pat.search(line):
            imports.append({
                "symbol": symbol,
                "file": rel_path,
                "line": idx,
                "snippet": line.strip()[:100],
            })


# ─────────────────────────────────────────────────────────────────────────────
# 11. Governed Data Engine Integration
# ─────────────────────────────────────────────────────────────────────────────

def _sanitize_for_json(obj: Any) -> Any:
    """Recursively converts NaN, Infinity, and -Infinity floats to None to ensure standard JSON compliance."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    elif isinstance(obj, tuple):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def analyze_dataset(
    path: str,
    operation: str = "profile",
    query: Optional[str] = None,
    workspace_path: Optional[str] = None,
) -> ToolResult:
    """Loads an authorized tabular dataset (.csv, .tsv, .parquet, .xlsx, .json) source-native
    to profile its quality, inspect columns, or run analytical queries through DataPilot's data engine.
    """
    try:
        target_path, canon_ws = _resolve_workspace_scoped_path(path, workspace_path=workspace_path)
        _assert_scoped_containment(target_path, canon_ws, path)
        decision = enforce_operation_permission(AgentAction.READ, target_path=target_path)
        resolved_path = decision.resolved_path
        _assert_scoped_containment(resolved_path, canon_ws, path)
        revalidate_path_containment(resolved_path, workspace_registry.get_authorized_workspaces())

        if not os.path.exists(resolved_path) or not os.path.isfile(resolved_path):
            return ToolResult(
                success=False,
                tool_name="analyze_dataset",
                path=resolved_path,
                error=f"Dataset file does not exist: {path}",
                error_code="PATH_NOT_FOUND",
            )

        from backend.api.datasets import connect_local_dataset, compute_profile_summary
        entry, df_loaded, _ = connect_local_dataset(resolved_path)

        profile = compute_profile_summary(df_loaded, entry.dataset_id, entry.name)

        clean_op = (operation or "").strip().lower()
        analytical_result = None

        needs_analytical_orchestration = False
        if query:
            q_lower = query.strip().lower()
            analytical_keywords = ["calculate", "average", "avg", "sum", "mean", "median", "filter", "where", "group", "forecast", "predict", "trend", "correlate", "distribution"]
            is_pure_visual = any(q_lower.startswith(v) for v in ["plot ", "chart ", "graph ", "visualize "]) and not any(k in q_lower for k in analytical_keywords)
            if not is_pure_visual:
                needs_analytical_orchestration = True
        elif clean_op and clean_op not in ("profile", "inspect", "summary"):
            needs_analytical_orchestration = True

        if needs_analytical_orchestration:
            try:
                from modules.query_orchestrator import QueryOrchestrator
                ds_res = QueryOrchestrator.process_query(
                    query_raw=query or operation,
                    df=df_loaded.copy(deep=True),
                    context={"dataset_id": entry.dataset_id, "file_path": resolved_path},
                )
                existing_plotly = (ds_res.result or {}).get("plotly_spec")
                plot_img = (ds_res.result or {}).get("plot_image")
                analytical_result = {
                    "status": ds_res.status,
                    "response": (ds_res.result or {}).get("response") or (ds_res.result or {}).get("answer"),
                    "data": (ds_res.result or {}).get("data"),
                    "code": (ds_res.result or {}).get("code"),
                    "plotly_spec": existing_plotly,
                    "plot_image": plot_img,
                }
            except Exception as q_err:
                analytical_result = {"status": "PARTIAL", "error": str(q_err)}

        # Dynamically build visualization spec if visual intent or chart data is present
        from backend.agent.visualization import build_visualization_spec
        active_query = query or (operation if clean_op not in ("profile", "inspect", "summary") else None)
        extracted_records = None
        if analytical_result and isinstance(analytical_result.get("data"), dict):
            extracted_records = analytical_result["data"].get("records")
        elif analytical_result and isinstance(analytical_result.get("data"), list):
            extracted_records = analytical_result["data"]

        viz_spec = build_visualization_spec(
            query=active_query,
            df=df_loaded,
            records=extracted_records,
            source_dataset=resolved_path,
            dataset_id=entry.dataset_id,
            existing_plotly_spec=(analytical_result or {}).get("plotly_spec") if analytical_result else None,
        )

        if viz_spec is not None:
            if analytical_result is None:
                analytical_result = {
                    "status": "SUCCEEDED" if viz_spec.is_valid else "FAILED",
                    "response": viz_spec.title,
                    "data": {"records": viz_spec.data_points},
                    "code": None,
                    "plotly_spec": viz_spec.plotly_spec,
                    "plot_image": None,
                    "visualization": viz_spec.model_dump(),
                }
            else:
                analytical_result["visualization"] = viz_spec.model_dump()
                if not analytical_result.get("plotly_spec") and viz_spec.plotly_spec:
                    analytical_result["plotly_spec"] = viz_spec.plotly_spec
        elif analytical_result is not None:
            analytical_result["visualization"] = None

        result_payload = {
            "dataset_id": entry.dataset_id,
            "file_path": resolved_path,
            "row_count": profile["row_count"],
            "column_count": profile["column_count"],
            "columns": profile["columns"],
            "missing_cells": profile["missing_cells"],
            "missing_percentage": profile["missing_percentage"],
            "duplicate_rows": profile["duplicate_rows"],
            "duplicate_percentage": profile["duplicate_percentage"],
            "schema_status": profile["schema_status"],
            "analytical_result": analytical_result,
        }

        agent_audit.log(
            task_id="tool_exec",
            operation="analyze_dataset",
            path=resolved_path,
            status="SUCCESS",
            details={"rows": profile["row_count"], "cols": profile["column_count"]},
        )

        return ToolResult(
            success=True,
            tool_name="analyze_dataset",
            path=resolved_path,
            output=_sanitize_for_json(result_payload),
        )
    except PermissionDeniedError as pde:
        return ToolResult(
            success=False,
            tool_name="analyze_dataset",
            path=path,
            error=pde.message,
            error_code=pde.code,
            metadata={"requires_approval": pde.requires_approval},
        )
    except Exception as exc:
        return ToolResult(
            success=False,
            tool_name="analyze_dataset",
            path=path,
            error=str(exc),
            error_code="DATASET_ANALYSIS_FAILED",
        )
