"""Thin pywinauto UIA adapter used only inside the desktop worker."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
import ctypes
from ctypes import wintypes
from dataclasses import asdict
from typing import Any, Iterable

from .contracts import Bounds, DesktopObservation, DesktopWindowRef


class UIAError(RuntimeError):
    pass


class UIAUnavailable(UIAError):
    pass


class TargetChanged(UIAError):
    pass


class AmbiguousSelector(UIAError):
    pass


def _load_windows_dependencies():
    if sys.platform != "win32":
        raise UIAUnavailable("Windows UI Automation is available only on Windows")
    try:
        import psutil
        from pywinauto import Desktop
        from pywinauto import win32functions
    except ImportError as exc:
        raise UIAUnavailable("Install requirements-desktop.txt to enable UI Automation") from exc
    return psutil, Desktop, win32functions


def _sha256_file(path: str) -> str | None:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _integrity_level(pid: int) -> tuple[str, bool]:
    """Read the Windows token integrity RID; unknown is treated as unsafe by callers."""
    try:
        import win32api
        import win32con
        import win32security

        process = win32api.OpenProcess(win32con.PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        token = win32security.OpenProcessToken(process, win32con.TOKEN_QUERY)
        sid, _attributes = win32security.GetTokenInformation(token, win32security.TokenIntegrityLevel)
        rid = sid.GetSubAuthority(sid.GetSubAuthorityCount() - 1)
    except Exception:
        return "unknown", True
    if rid < 0x1000:
        return "untrusted", False
    if rid < 0x2000:
        return "low", False
    if rid < 0x3000:
        return "medium", False
    if rid < 0x4000:
        return "high", True
    return "system", True


def _interactive_desktop_state() -> tuple[bool, bool]:
    """Return (locked, secure) without attempting to cross the secure desktop."""
    if sys.platform != "win32":
        return True, True
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    handle = user32.OpenInputDesktop(0, False, 0x0001)  # DESKTOP_READOBJECTS
    if not handle:
        return True, False
    try:
        required = wintypes.DWORD()
        user32.GetUserObjectInformationW(handle, 2, None, 0, ctypes.byref(required))  # UOI_NAME
        if not required.value:
            return False, True
        buffer = ctypes.create_unicode_buffer(required.value // ctypes.sizeof(wintypes.WCHAR) + 1)
        ok = user32.GetUserObjectInformationW(handle, 2, buffer, ctypes.sizeof(buffer), ctypes.byref(required))
        name = buffer.value.casefold() if ok else ""
        return False, name != "default"
    finally:
        user32.CloseDesktop(handle)


class UIAAdapter:
    """Capability-negotiated UIA operations; no app-specific selectors."""

    MAX_WINDOWS = 256
    MAX_ELEMENTS = 2_000

    def __init__(self) -> None:
        self._psutil, self._Desktop, self._win32 = _load_windows_dependencies()
        _level, elevated = _integrity_level(os.getpid())
        if elevated:
            raise UIAUnavailable("desktop worker must run unelevated at medium or lower integrity")
        self._observations: dict[str, tuple[DesktopObservation, list[dict[str, Any]]]] = {}

    def _process(self, pid: int):
        try:
            return self._psutil.Process(pid)
        except (self._psutil.NoSuchProcess, self._psutil.AccessDenied) as exc:
            raise TargetChanged("target process is unavailable") from exc

    def _window_ref(self, wrapper: Any) -> DesktopWindowRef:
        info = wrapper.element_info
        pid = int(info.process_id)
        process = self._process(pid)
        rect = info.rectangle
        exe = process.exe()
        try:
            dpi = int(ctypes.windll.user32.GetDpiForWindow(int(info.handle)))
            import win32api

            monitor_id = f"monitor:{int(win32api.MonitorFromWindow(int(info.handle), 2))}"
        except Exception as exc:
            raise UIAError("per-monitor DPI or monitor identity is unavailable") from exc
        if not dpi:
            raise UIAError("per-monitor DPI could not be determined")
        integrity_level, elevated = _integrity_level(pid)
        return DesktopWindowRef(
            hwnd=int(info.handle),
            pid=pid,
            process_started_at=float(process.create_time()),
            executable_path=exe,
            executable_sha256=_sha256_file(exe),
            title_snapshot=str(info.name or ""),
            bounds=Bounds(int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)),
            monitor_id=monitor_id,
            dpi_x=dpi,
            dpi_y=dpi,
            integrity_level=integrity_level,
            elevated=elevated,
        )

    def list_windows(self) -> list[dict[str, Any]]:
        results = []
        for wrapper in self._Desktop(backend="uia").windows()[: self.MAX_WINDOWS]:
            try:
                ref = self._window_ref(wrapper)
            except (UIAError, OSError, ValueError):
                continue
            results.append(asdict(ref))
        return results

    def _find_window(self, target: dict[str, Any]):
        required = {"hwnd", "pid", "process_started_at", "executable_path"}
        if not required.issubset(target):
            raise TargetChanged("target identity is incomplete")
        try:
            wrapper = self._Desktop(backend="uia").window(handle=int(target["hwnd"])).wrapper_object()
            current = self._window_ref(wrapper)
        except Exception as exc:
            raise TargetChanged("target window no longer exists") from exc
        supplied = (
            int(target["hwnd"]),
            int(target["pid"]),
            float(target["process_started_at"]),
            os.path.normcase(os.path.abspath(str(target["executable_path"]))),
        )
        actual = (
            current.hwnd,
            current.pid,
            current.process_started_at,
            os.path.normcase(os.path.abspath(current.executable_path)),
        )
        if supplied != actual:
            raise TargetChanged("target identity changed")
        if current.elevated or current.integrity_level == "unknown":
            raise TargetChanged("target integrity is higher than or unverifiable by the worker")
        return wrapper, current

    @staticmethod
    def _element_record(wrapper: Any) -> dict[str, Any]:
        info = wrapper.element_info
        rect = info.rectangle
        patterns = []
        for name in ("invoke", "value", "selection_item", "grid", "text", "expand_collapse", "scroll"):
            try:
                if getattr(wrapper, f"iface_{name}", None) is not None:
                    patterns.append(name)
            except Exception:
                # pywinauto raises NoPatternInterfaceError when a control does
                # not implement a pattern; absence is a capability result.
                continue
        return {
            "runtime_id": list(getattr(info, "runtime_id", ()) or ()),
            "automation_id": str(info.automation_id or ""),
            "control_type": str(info.control_type or ""),
            "accessible_name": str(info.name or ""),
            "class_name": str(info.class_name or ""),
            "framework_id": str(info.framework_id or ""),
            "enabled": bool(info.enabled),
            "password": bool(getattr(info, "is_password", False)),
            "bounds": [int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)],
            "patterns": patterns,
        }

    def inspect_window(self, target: dict[str, Any]) -> dict[str, Any]:
        wrapper, current = self._find_window(target)
        elements = [self._element_record(wrapper)]
        for child in wrapper.descendants()[: self.MAX_ELEMENTS - 1]:
            try:
                elements.append(self._element_record(child))
            except Exception:
                continue
        tree_hash = hashlib.sha256(
            json.dumps(elements, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        locked, secure = _interactive_desktop_state()
        observation = DesktopObservation(
            observation_id=str(uuid.uuid4()),
            revision=0,
            window=current,
            tree_hash=tree_hash,
            observed_at=time.time(),
            locked_desktop=locked,
            secure_desktop=secure,
        )
        self._observations[observation.observation_id] = (observation, elements)
        return {"observation": asdict(observation), "elements": elements}

    @staticmethod
    def _matches(record: dict[str, Any], selector: dict[str, Any]) -> bool:
        fields = ("automation_id", "control_type", "accessible_name", "class_name", "framework_id")
        return all(not selector.get(name) or record.get(name) == selector[name] for name in fields)

    def _resolve(self, wrapper: Any, selector: dict[str, Any]):
        candidates = [wrapper, *wrapper.descendants()]
        matches = []
        for candidate in candidates[: self.MAX_ELEMENTS]:
            try:
                if self._matches(self._element_record(candidate), selector):
                    matches.append(candidate)
            except Exception:
                continue
        if len(matches) != 1:
            raise AmbiguousSelector(f"selector matched {len(matches)} elements")
        return matches[0]

    def _foreground_matches(self, hwnd: int) -> bool:
        return int(self._win32.GetForegroundWindow()) == hwnd

    def interact(self, params: dict[str, Any]) -> dict[str, Any]:
        action = params.get("action") or {}
        target = action.get("target") or {}
        wrapper, current = self._find_window(target)
        observation_id = action.get("observation_id")
        cached = self._observations.get(str(observation_id))
        if cached is None or cached[0].window.identity != current.identity:
            raise TargetChanged("observation is missing or stale")
        if int(action.get("observation_revision", -1)) != cached[0].revision:
            raise TargetChanged("observation revision is stale")
        locked, secure = _interactive_desktop_state()
        if locked or secure:
            raise TargetChanged("interactive desktop is locked or secure")
        kind = str(action.get("kind", ""))
        if kind not in {"focus", "invoke", "set_value", "select", "expand", "scroll"}:
            raise UIAError("unsupported UIA action")
        if kind != "focus" and not self._foreground_matches(current.hwnd):
            raise TargetChanged("focus was stolen before action")
        element = wrapper if kind == "focus" else self._resolve(wrapper, action.get("selector") or {})
        record = self._element_record(element)
        if record["password"]:
            raise UIAError("credential fields are not automatable")
        if kind == "focus":
            element.set_focus()
        elif kind == "invoke":
            element.iface_invoke.Invoke()
        elif kind == "set_value":
            element.iface_value.SetValue(str(action.get("value", "")))
        elif kind == "select":
            element.iface_selection_item.Select()
        elif kind == "expand":
            element.iface_expand_collapse.Expand()
        elif kind == "scroll":
            element.scroll(direction=str(action.get("value") or "down"), amount="line")
        after_payload = self.inspect_window(target)
        after = after_payload["observation"]
        postcondition = action.get("postcondition") or {}
        if not postcondition:
            met = True
        elif "tree_changed" in postcondition:
            met = (after["tree_hash"] != cached[0].tree_hash) is bool(postcondition["tree_changed"])
        elif {"property", "equals"}.issubset(postcondition):
            matches = [item for item in after_payload["elements"] if self._matches(item, action.get("selector") or {})]
            met = len(matches) == 1 and matches[0].get(str(postcondition["property"])) == postcondition["equals"]
        else:
            raise UIAError("unsupported postcondition contract")
        return {"executed": True, "postcondition_met": met, "after_observation": after}

    def wait_for_state(self, params: dict[str, Any]) -> dict[str, Any]:
        timeout = min(max(float(params.get("timeout_seconds", 1)), 0.05), 10.0)
        deadline = time.monotonic() + timeout
        expected_hash = params.get("tree_hash")
        while time.monotonic() < deadline:
            observed = self.inspect_window(params.get("target") or {})["observation"]
            if expected_hash is None or observed["tree_hash"] == expected_hash:
                return {"matched": True, "observation": observed}
            time.sleep(0.05)
        return {"matched": False}
