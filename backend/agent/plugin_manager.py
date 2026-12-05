"""
DataPilot OS — Local Plugin Manager.
Discovers local plugins under `.datapilot/plugins/*/plugin.json`, manages persistent
enable/disable state in `.datapilot/plugins/state.json`, and exposes enabled skill
directories and MCP server configurations with fail-closed path containment.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend.agent.security import is_path_contained, resolve_canonical_path

logger = logging.getLogger(__name__)


def _is_safe_identifier(value: str) -> bool:
    if not value or not isinstance(value, str):
        return False
    stripped = value.strip()
    if not stripped or stripped in {".", ".."}:
        return False
    return not any(sep in stripped for sep in ("/", "\\", "\0", "\n", "\r"))


class PluginManager:
    """Manages local DataPilot OS plugins, persistent toggles, and skill/MCP exports."""

    def __init__(
        self,
        plugins_dir: Optional[Union[str, Path]] = None,
        state_file: Optional[Union[str, Path]] = None,
    ) -> None:
        self._plugins_dir_override: Optional[Path] = Path(plugins_dir) if plugins_dir is not None else None
        self._state_file_override: Optional[Path] = Path(state_file) if state_file is not None else None
        self._lock = threading.RLock()

    @property
    def plugins_dir(self) -> Path:
        if self._plugins_dir_override is not None:
            return self._plugins_dir_override
        return Path(os.getenv("DATAPILOT_PLUGINS_DIR", ".datapilot/plugins"))

    @property
    def state_file(self) -> Path:
        if self._state_file_override is not None:
            return self._state_file_override
        return self.plugins_dir / "state.json"

    def _load_state(self) -> Dict[str, bool]:
        state_path = self.state_file
        if not state_path.is_file():
            return {}
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse plugin state file '%s': %s", state_path, exc)
            return {}

        if not isinstance(raw, dict):
            logger.warning("Plugin state file '%s' must contain a JSON object.", state_path)
            return {}

        mapping: Any = raw.get("plugins") if isinstance(raw.get("plugins"), dict) else raw.get("enabled")
        if mapping is None:
            mapping = raw

        result: Dict[str, bool] = {}
        for k, v in mapping.items():
            if not _is_safe_identifier(str(k)):
                continue
            if isinstance(v, bool):
                result[str(k).strip()] = v
            elif isinstance(v, dict) and isinstance(v.get("enabled"), bool):
                result[str(k).strip()] = v["enabled"]
        return result

    def _save_state(self, state: Dict[str, bool]) -> None:
        state_path = self.state_file
        state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"plugins": dict(sorted(state.items()))}, indent=2) + "\n"

        fd, tmp_name = tempfile.mkstemp(prefix=".plugin_state_", suffix=".tmp", dir=str(state_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, state_path)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise

    def _resolve_skills_dir(self, plugin_dir: Path, manifest: Dict[str, Any]) -> Optional[str]:
        if "skills_dir" in manifest:
            raw_dir = manifest.get("skills_dir")
            if not raw_dir or not isinstance(raw_dir, str):
                return None
            candidate = Path(raw_dir.strip())
            if not candidate.is_absolute():
                candidate = plugin_dir / candidate
        else:
            candidate = plugin_dir / "skills"
            if not candidate.is_dir():
                return None

        if not is_path_contained(candidate, plugin_dir):
            logger.warning(
                "Rejected plugin skills_dir '%s' outside plugin directory '%s'.",
                candidate,
                plugin_dir,
            )
            return None
        if not candidate.is_dir():
            return None
        return resolve_canonical_path(candidate)

    def _normalize_mcp_servers(
        self,
        plugin_id: str,
        plugin_dir: Path,
        raw_mcp: Any,
    ) -> Dict[str, Dict[str, Any]]:
        normalized: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw_mcp, dict):
            items = list(raw_mcp.items())
        elif isinstance(raw_mcp, list):
            items = []
            for entry in raw_mcp:
                if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                    items.append((entry["name"], entry))
        else:
            return normalized

        canon_plugin_dir = resolve_canonical_path(plugin_dir)
        for srv_name, cfg in items:
            if not isinstance(srv_name, str) or not srv_name.strip() or not isinstance(cfg, dict):
                continue
            entry_cfg = dict(cfg)
            entry_cfg.setdefault("source", "plugin")
            entry_cfg["plugin_id"] = plugin_id
            entry_cfg["plugin_dir"] = canon_plugin_dir
            normalized[srv_name.strip()] = entry_cfg
        return normalized

    def list_plugins(self) -> List[Dict[str, Any]]:
        with self._lock:
            root = self.plugins_dir
            if not root.is_dir():
                return []

            canon_root = resolve_canonical_path(root)
            state = self._load_state()
            plugins: List[Dict[str, Any]] = []
            seen_ids: set[str] = set()

            for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
                if not entry.is_dir():
                    continue
                if not is_path_contained(entry, canon_root):
                    logger.warning("Skipped non-contained plugin entry '%s'.", entry)
                    continue

                manifest_path = entry / "plugin.json"
                if not manifest_path.is_file() or not is_path_contained(manifest_path, entry):
                    continue

                try:
                    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    logger.warning("Failed to parse plugin manifest '%s': %s", manifest_path, exc)
                    continue

                if not isinstance(raw, dict):
                    logger.warning("Plugin manifest '%s' must be a JSON object.", manifest_path)
                    continue

                raw_id = raw.get("id")
                plugin_id = str(raw_id).strip() if raw_id is not None else entry.name
                if not _is_safe_identifier(plugin_id):
                    logger.warning("Rejected invalid plugin id '%s' in '%s'.", plugin_id, manifest_path)
                    continue
                if plugin_id in seen_ids:
                    logger.warning("Duplicate plugin id '%s' at '%s'; skipping.", plugin_id, manifest_path)
                    continue
                seen_ids.add(plugin_id)

                enabled = state[plugin_id] if plugin_id in state else bool(raw.get("enabled", True))
                raw_rules = raw.get("rules")
                if isinstance(raw_rules, list):
                    rules = [r for r in raw_rules if isinstance(r, (str, dict))]
                elif isinstance(raw_rules, str) and raw_rules.strip():
                    rules = [raw_rules.strip()]
                else:
                    rules = []

                canon_entry = resolve_canonical_path(entry)
                skills_dir = self._resolve_skills_dir(Path(canon_entry), raw)
                mcp_servers = self._normalize_mcp_servers(plugin_id, Path(canon_entry), raw.get("mcp_servers"))

                plugins.append(
                    {
                        "id": plugin_id,
                        "name": str(raw.get("name") or plugin_id).strip(),
                        "version": str(raw.get("version") or "0.0.0").strip(),
                        "description": str(raw.get("description") or "").strip(),
                        "enabled": enabled,
                        "path": canon_entry,
                        "manifest_path": resolve_canonical_path(manifest_path),
                        "skills_dir": skills_dir,
                        "mcp_servers": mcp_servers,
                        "rules": rules,
                    }
                )

            return plugins

    def toggle_plugin(self, plugin_id: str, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            if not _is_safe_identifier(plugin_id):
                return {
                    "ok": False,
                    "error_code": "INVALID_PLUGIN_ID",
                    "error": f"Invalid plugin identifier: '{plugin_id}'.",
                }

            clean_id = plugin_id.strip()
            plugins = self.list_plugins()
            target = next((p for p in plugins if p["id"] == clean_id), None)
            if target is None:
                return {
                    "ok": False,
                    "error_code": "PLUGIN_NOT_FOUND",
                    "error": f"Plugin '{clean_id}' was not found in '{self.plugins_dir}'.",
                }

            state = self._load_state()
            state[clean_id] = bool(enabled)
            self._save_state(state)

            updated = next((p for p in self.list_plugins() if p["id"] == clean_id), target)
            return {
                "ok": True,
                "id": clean_id,
                "enabled": bool(enabled),
                "plugin": updated,
            }

    def get_enabled_skill_dirs(self) -> List[str]:
        with self._lock:
            dirs: List[str] = []
            seen: set[str] = set()
            for plugin in self.list_plugins():
                if not plugin.get("enabled"):
                    continue
                sdir = plugin.get("skills_dir")
                if sdir and os.path.isdir(sdir):
                    norm = os.path.normcase(sdir)
                    if norm not in seen:
                        seen.add(norm)
                        dirs.append(sdir)
            return dirs

    def get_enabled_mcp_servers(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            servers: Dict[str, Dict[str, Any]] = {}
            for plugin in self.list_plugins():
                if not plugin.get("enabled"):
                    continue
                plugin_id = plugin["id"]
                for srv_name, cfg in (plugin.get("mcp_servers") or {}).items():
                    key = srv_name
                    if key in servers:
                        key = f"{plugin_id}:{srv_name}"
                        logger.warning(
                            "Duplicate MCP server name '%s' from plugin '%s'; registering as '%s'.",
                            srv_name,
                            plugin_id,
                            key,
                        )
                    servers[key] = dict(cfg)
            return servers


plugin_manager = PluginManager()
