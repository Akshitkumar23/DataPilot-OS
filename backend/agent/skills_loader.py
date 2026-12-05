"""
DataPilot OS — Local Skills Loader & Registry.
Discovers `SKILL.md` files from built-in `.datapilot/skills`, workspace `.agents/skills`,
and enabled plugin skill directories, parses YAML-style frontmatter with stdlib only,
and serves lightweight metadata catalogs plus on-demand full skill instructions.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from backend.agent.plugin_manager import PluginManager, plugin_manager as default_plugin_manager
from backend.agent.security import is_path_contained, resolve_canonical_path

logger = logging.getLogger(__name__)

SkillSource = Literal["builtin", "workspace", "plugin"]

_KEY_LINE_RE = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$")
_SOURCE_SORT_ORDER: Dict[str, int] = {
    "builtin": 0,
    "plugin": 1,
    "workspace": 2,
}


@dataclass
class SkillDefinition:
    name: str
    description: str
    path: str
    source: SkillSource
    instructions: str

    def to_metadata(self) -> Dict[str, str]:
        return {
            "name": self.name,
            "description": self.description,
            "path": self.path,
            "source": self.source,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _strip_matching_quotes(value: str) -> str:
    if len(value) >= 2 and ((value[0] == '"' and value[-1] == '"') or (value[0] == "'" and value[-1] == "'")):
        inner = value[1:-1]
        if value[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\n", "\n")
        else:
            inner = inner.replace("''", "'")
        return inner
    return value


def parse_skill_frontmatter(raw_text: str) -> Tuple[Dict[str, str], str]:
    """Parses optional `---` YAML-style frontmatter using Python stdlib only."""
    if not raw_text:
        return {}, ""

    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    start_idx = 0
    while start_idx < len(lines) and not lines[start_idx].strip():
        start_idx += 1

    if start_idx >= len(lines) or lines[start_idx].strip() != "---":
        return {}, text.strip()

    end_idx: Optional[int] = None
    for idx in range(start_idx + 1, len(lines)):
        if lines[idx].strip() in ("---", "..."):
            end_idx = idx
            break

    if end_idx is None:
        return {}, text.strip()

    fm_lines = lines[start_idx + 1 : end_idx]
    body = "\n".join(lines[end_idx + 1 :]).strip()

    meta: Dict[str, str] = {}
    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        # Only parse top-level unindented keys cleanly
        if line[0] in (" ", "\t", "-"):
            i += 1
            continue

        match = _KEY_LINE_RE.match(line)
        if not match:
            i += 1
            continue

        key = match.group(1).strip().lower()
        val_raw = match.group(2).strip()

        if val_raw in ("|", "|-", "|+", ">", ">-", ">+"):
            block_style = val_raw[0]
            block_lines: List[str] = []
            i += 1
            base_indent: Optional[int] = None
            while i < len(fm_lines):
                nxt = fm_lines[i]
                if not nxt.strip():
                    block_lines.append("")
                    i += 1
                    continue
                indent = len(nxt) - len(nxt.lstrip(" \t"))
                if indent == 0:
                    break
                if base_indent is None:
                    base_indent = indent
                block_lines.append(nxt[min(base_indent, indent) :])
                i += 1
            joined = "\n".join(block_lines).strip() if block_style == "|" else " ".join(
                part.strip() for part in block_lines if part.strip()
            )
            meta[key] = joined
            continue

        # Handle indented multi-line continuation for unquoted scalar values
        val_parts = [_strip_matching_quotes(val_raw)] if val_raw else []
        i += 1
        while i < len(fm_lines):
            nxt = fm_lines[i]
            if not nxt.strip():
                break
            if nxt[0] in (" ", "\t") and not nxt.lstrip().startswith("- "):
                if _KEY_LINE_RE.match(nxt.lstrip()) and not val_parts:
                    # Nested mapping (e.g. metadata:) — skip without smashing parent key
                    i += 1
                    continue
                if val_parts:
                    val_parts.append(nxt.strip())
                    i += 1
                    continue
            break

        meta[key] = " ".join(p for p in val_parts if p).strip()

    return meta, body


class SkillRegistry:
    """Scans built-in, workspace, and enabled plugin directories for `SKILL.md` files."""

    def __init__(
        self,
        builtin_dir: Optional[Union[str, Path]] = None,
        workspace_dirs: Optional[Sequence[Union[str, Path]]] = None,
        plugin_manager: Optional[PluginManager] = None,
    ) -> None:
        self._builtin_dir_override: Optional[Path] = Path(builtin_dir) if builtin_dir is not None else None
        self._workspace_dirs_override: Optional[List[Path]] = (
            [Path(d) for d in workspace_dirs] if workspace_dirs is not None else None
        )
        self._plugin_manager: PluginManager = plugin_manager or default_plugin_manager
        self._lock = threading.RLock()

    def _collect_scan_roots(self) -> List[Tuple[Path, SkillSource]]:
        roots: List[Tuple[Path, SkillSource]] = []
        seen_dirs: set[str] = set()

        def _add_root(candidate: Union[str, Path], source: SkillSource) -> None:
            p = Path(candidate)
            if not p.is_dir():
                return
            try:
                canon = resolve_canonical_path(p)
            except Exception:
                return
            norm = os.path.normcase(canon)
            if norm in seen_dirs:
                return
            seen_dirs.add(norm)
            roots.append((Path(canon), source))

        builtin_path = (
            self._builtin_dir_override
            if self._builtin_dir_override is not None
            else Path(os.getenv("DATAPILOT_SKILLS_DIR", ".datapilot/skills"))
        )
        _add_root(builtin_path, "builtin")

        for plugin_dir in self._plugin_manager.get_enabled_skill_dirs():
            _add_root(plugin_dir, "plugin")

        if self._workspace_dirs_override is not None:
            for ws_dir in self._workspace_dirs_override:
                _add_root(ws_dir, "workspace")
        else:
            _add_root(Path(os.getenv("DATAPILOT_AGENT_SKILLS_DIR", ".agents/skills")), "workspace")
            try:
                from backend.agent.permissions import workspace_registry

                active_ws = workspace_registry.get_active_workspace()
                if active_ws:
                    _add_root(Path(active_ws) / ".datapilot" / "skills", "workspace")
                    _add_root(Path(active_ws) / ".agents" / "skills", "workspace")
            except Exception as exc:
                logger.debug("Skipping active workspace skill scan: %s", exc)

        return roots

    def _scan_all(self) -> List[SkillDefinition]:
        skills_by_key: Dict[str, SkillDefinition] = {}
        seen_files: set[str] = set()

        for root_dir, source in self._collect_scan_roots():
            canon_root = str(root_dir)
            candidate_files: List[Tuple[Path, str]] = []

            direct_skill = root_dir / "SKILL.md"
            if direct_skill.is_file():
                candidate_files.append((direct_skill, root_dir.name))

            try:
                subdirs = sorted(root_dir.iterdir(), key=lambda p: p.name.lower())
            except OSError as exc:
                logger.warning("Cannot list skill directory '%s': %s", root_dir, exc)
                continue

            for entry in subdirs:
                if not entry.is_dir():
                    continue
                skill_file = entry / "SKILL.md"
                if skill_file.is_file():
                    candidate_files.append((skill_file, entry.name))

            for skill_file, fallback_name in candidate_files:
                if not is_path_contained(skill_file, canon_root):
                    logger.warning("Skipped non-contained skill file '%s' outside '%s'.", skill_file, canon_root)
                    continue
                try:
                    canon_file = resolve_canonical_path(skill_file)
                except Exception as exc:
                    logger.warning("Failed resolving skill path '%s': %s", skill_file, exc)
                    continue

                norm_file = os.path.normcase(canon_file)
                if norm_file in seen_files:
                    continue
                seen_files.add(norm_file)

                try:
                    raw_text = Path(canon_file).read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    logger.warning("Failed reading skill file '%s': %s", canon_file, exc)
                    continue

                meta, instructions = parse_skill_frontmatter(raw_text)
                skill_name = (meta.get("name") or fallback_name or "").strip()
                if not skill_name:
                    continue
                description = (meta.get("description") or "").strip()

                skill_def = SkillDefinition(
                    name=skill_name,
                    description=description,
                    path=canon_file,
                    source=source,
                    instructions=instructions,
                )

                key = skill_name.lower()
                existing = skills_by_key.get(key)
                if existing is None:
                    skills_by_key[key] = skill_def
                else:
                    # Preserve built-in / plugin precedence over duplicate generic entries
                    if _SOURCE_SORT_ORDER.get(source, 99) < _SOURCE_SORT_ORDER.get(existing.source, 99):
                        skills_by_key[key] = skill_def

        skills = list(skills_by_key.values())
        skills.sort(key=lambda s: (_SOURCE_SORT_ORDER.get(s.source, 99), s.name.lower()))
        return skills

    def list_skills(self) -> List[Dict[str, str]]:
        with self._lock:
            return [s.to_metadata() for s in self._scan_all()]

    def load_skill(self, name: str) -> Optional[Dict[str, Any]]:
        if not name or not isinstance(name, str):
            return None
        target = name.strip()
        if not target:
            return None

        with self._lock:
            skills = self._scan_all()
            for skill in skills:
                if skill.name == target:
                    return skill.to_dict()
            target_lower = target.lower()
            for skill in skills:
                if skill.name.lower() == target_lower:
                    return skill.to_dict()
            return None

    def format_prompt_catalog(self, max_items: int = 16) -> str:
        if max_items <= 0:
            return ""
        skills = self.list_skills()[:max_items]
        if not skills:
            return ""

        lines = ["Available Analytical & Agent Skills (call load_skill(name) before following a skill):"]
        for item in skills:
            desc = (item.get("description") or "").replace("\n", " ").strip()
            if len(desc) > 180:
                desc = desc[:177].rstrip() + "..."
            entry = f"- {item['name']} [{item['source']}]"
            if desc:
                entry += f": {desc}"
            lines.append(entry)
        return "\n".join(lines)


skill_registry = SkillRegistry()
