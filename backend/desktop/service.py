"""Shared lifecycle boundary for every desktop automation entry point."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from .broker import DesktopBroker
from .capture import CaptureGrant, CaptureGrantRegistry
from .contracts import ActionKind, Bounds, DesktopAction, DesktopObservation, DesktopSelector, DesktopWindowRef, EffectClass
from .policy import ActionBudget, DesktopLease, DesktopPolicy, PolicyDecision, validate_postcondition


def _window_ref(raw: Dict[str, Any]) -> DesktopWindowRef:
    data = dict(raw)
    bounds = data.get("bounds") or {}
    data["bounds"] = Bounds(**bounds) if isinstance(bounds, dict) else Bounds(*bounds)
    return DesktopWindowRef(**data)


def _observation(raw: Dict[str, Any]) -> DesktopObservation:
    data = dict(raw)
    data["window"] = _window_ref(data["window"])
    return DesktopObservation(**data)


def _action(raw: Dict[str, Any]) -> DesktopAction:
    data = dict(raw)
    data["target"] = _window_ref(data["target"])
    selector = data.get("selector")
    if isinstance(selector, dict):
        data["selector"] = DesktopSelector(**selector)
    data["kind"] = ActionKind(str(data["kind"]))
    data["effect"] = EffectClass(str(data["effect"]))
    point = data.get("target_relative_point")
    if isinstance(point, list):
        data["target_relative_point"] = tuple(point)
    return DesktopAction(**data)


class DesktopService:
    """Owns policy, observations, the writer lease, and durable run budgets."""

    def __init__(
        self,
        *,
        broker: DesktopBroker | None = None,
        state_path: str | Path | None = None,
        budget: ActionBudget | None = None,
    ) -> None:
        self.broker = broker or DesktopBroker()
        self.policy = DesktopPolicy()
        self.budget = budget or ActionBudget()
        self.capture_grants = CaptureGrantRegistry()
        self._issued_capture_grants: Dict[str, tuple[str, CaptureGrant]] = {}
        self._observations: Dict[str, tuple[str, DesktopObservation, list[dict[str, Any]]]] = {}
        self._consumed_observations: set[str] = set()
        self._state_path = Path(state_path or os.getenv("DATAPILOT_DESKTOP_RUN_STATE", ".datapilot/desktop-runs.json"))
        self._state_lock = threading.RLock()
        self._runs = self._load_state()
        self._recover_interrupted_runs()

    def _load_state(self) -> dict[str, dict[str, Any]]:
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("version") == 1 and isinstance(raw.get("runs"), dict):
                return {str(k): dict(v) for k, v in raw["runs"].items() if isinstance(v, dict)}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError):
            # Corrupt budget state must not reset a mutating run's safety counters.
            return {"__state_error__": {"status": "needs_attention", "reason": "desktop budget state is unreadable"}}
        return {}

    @contextmanager
    def _state_file_lock(self):
        lock_path = self._state_path.with_suffix(self._state_path.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                while True:
                    try:
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.01)
                try:
                    yield
                finally:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _persist(self) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        with self._state_file_lock():
            disk_runs: dict[str, dict[str, Any]] = {}
            try:
                raw = json.loads(self._state_path.read_text(encoding="utf-8"))
                if raw.get("version") == 1 and isinstance(raw.get("runs"), dict):
                    disk_runs = raw["runs"]
            except (FileNotFoundError, OSError, ValueError, TypeError, AttributeError):
                pass
            disk_runs.update(self._runs)
            self._runs = disk_runs
            temp = self._state_path.with_suffix(self._state_path.suffix + f".{os.getpid()}.tmp")
            payload = json.dumps({"version": 1, "runs": self._runs}, sort_keys=True, separators=(",", ":"))
            with temp.open("w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self._state_path)

    def _recover_interrupted_runs(self) -> None:
        changed = False
        for state in self._runs.values():
            if state.get("status") in {"active", "dispatching"}:
                state.update(status="needs_attention", reason="backend restarted during desktop automation", action_in_flight=False)
                changed = True
        if changed:
            self._persist()

    @staticmethod
    def _require_run_id(run_id: str) -> str:
        clean = str(run_id or "").strip()
        if not clean:
            raise ValueError("run_id is required for desktop automation")
        return clean

    def _state_for(self, run_id: str, *, create: bool = True) -> dict[str, Any]:
        run_id = self._require_run_id(run_id)
        state = self._runs.get(run_id)
        if state is None and create:
            state = {
                "status": "observing",
                "started_at": time.time(),
                "action_count": 0,
                "no_progress": 0,
                "stale_retries": 0,
                "focus_retries": 0,
                "action_in_flight": False,
            }
            self._runs[run_id] = state
            self._persist()
        return state or {}

    def _ensure_usable(self, run_id: str) -> dict[str, Any]:
        state = self._state_for(run_id)
        if state.get("status") == "needs_attention":
            raise PermissionError(f"desktop run needs attention: {state.get('reason', 'unknown interrupted outcome')}")
        if state.get("status") in {"closed", "cancelled", "succeeded", "failed"}:
            raise PermissionError("desktop run is already terminal")
        return state

    def list_windows(self) -> list[dict[str, Any]]:
        return self.broker.request("list_windows", {})

    def inspect(self, target: Dict[str, Any], *, run_id: str) -> Dict[str, Any]:
        run_id = self._require_run_id(run_id)
        with self._state_lock:
            state = self._ensure_usable(run_id)
        result = self.broker.request("inspect_window", {"target": target})
        observation = _observation(result["observation"])
        with self._state_lock:
            self._observations[observation.observation_id] = (run_id, observation, list(result.get("elements") or []))
            state.update(
                status="active" if DesktopLease.owner() == run_id else "observing",
                observation_id=observation.observation_id,
                observation_revision=observation.revision,
                tree_hash=observation.tree_hash,
            )
            self._persist()
        return result

    @staticmethod
    def _matches(elements: list[dict[str, Any]], selector: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            item for item in elements
            if all(not selector.get(key) or item.get(key) == selector[key]
                   for key in ("automation_id", "control_type", "accessible_name", "class_name", "framework_id"))
        ] if selector else [elements[0]] if elements else []

    def _consume_budget(self, run_id: str, state: dict[str, Any], observation: DesktopObservation) -> None:
        elapsed = time.time() - float(state["started_at"])
        if elapsed > self.budget.max_seconds:
            self.close_run(run_id, status="failed", reason="desktop action time budget exceeded")
            raise PermissionError("desktop action time budget exceeded")
        if int(state.get("action_count", 0)) >= self.budget.max_actions:
            self.close_run(run_id, status="failed", reason="desktop action count budget exceeded")
            raise PermissionError("desktop action count budget exceeded")
        if int(state.get("no_progress", 0)) >= self.budget.max_no_progress:
            self.close_run(run_id, status="failed", reason="desktop automation made no progress")
            raise PermissionError("desktop automation made no progress")
        if observation.observation_id in self._consumed_observations:
            raise PermissionError("one action is allowed per desktop observation; inspect again")
        state.update(status="dispatching", action_in_flight=True, action_count=int(state.get("action_count", 0)) + 1)
        self._persist()  # Persist the budget before any input reaches the worker.

    def _reap_terminal_owner(self) -> None:
        owner = DesktopLease.owner()
        if not owner:
            return
        state = self._runs.get(owner) or {}
        terminal = state.get("status") in {"closed", "cancelled", "succeeded", "failed", "needs_attention"}
        expired = time.time() - float(state.get("started_at", time.time())) > self.budget.max_seconds
        if not terminal:
            try:
                from backend.core.run_events import run_execution_manager
                run = run_execution_manager.inspect_run(owner) or {}
                terminal = str(run.get("status", "")).lower() in {"cancelled", "failed", "succeeded", "completed"}
                terminal = terminal or run_execution_manager.is_cancelled(owner)
                if not terminal:
                    events = run_execution_manager.list_events_after(owner, 0) or []
                    terminal = any(
                        str(event.get("event_type") or event.get("kind") or event.get("type") or "").lower()
                        in {"run_completed", "run_cancelled", "run_failed"}
                        for event in events[-3:]
                    )
            except Exception:
                terminal = False
        if terminal or expired:
            self.close_run(owner, status="failed" if expired else str(state.get("status") or "closed"), reason="terminal or expired run released desktop lease")

    def interact(self, action: Dict[str, Any], *, run_id: str, approval_verified: bool, mode: str = "act") -> Dict[str, Any]:
        run_id = self._require_run_id(run_id)
        typed = _action(action)
        validate_postcondition(dict(typed.postcondition))
        with self._state_lock:
            state = self._ensure_usable(run_id)
            cached = self._observations.get(typed.observation_id)
            if cached is None or cached[0] != run_id:
                raise PermissionError("Desktop observation is missing, stale, or belongs to another run.")
            _owner, observation, elements = cached
            matches = self._matches(elements, action.get("selector") or {})
            decision = self.policy.evaluate(
                typed,
                observation,
                mode=mode,
                selector_match_count=len(matches),
                password_field=any(bool(item.get("password")) for item in matches),
                higher_integrity_target=typed.target.elevated,
            )
            if decision.decision is PolicyDecision.REFUSE:
                raise PermissionError(decision.reason)
            if decision.decision is PolicyDecision.CONFIRM and not approval_verified:
                raise PermissionError("Desktop action requires an exact bound approval.")
            self._reap_terminal_owner()
            if not DesktopLease.acquire(run_id):
                raise PermissionError(f"desktop automation is owned by another run: {DesktopLease.owner()}")
            self._consume_budget(run_id, state, observation)
            self._consumed_observations.add(observation.observation_id)
        try:
            result = self.broker.request("interact", {"action": action})
        except Exception as exc:
            with self._state_lock:
                state.update(status="needs_attention", reason=f"desktop action outcome is uncertain: {type(exc).__name__}", action_in_flight=False)
                self._persist()
                self._release_if_owner(run_id)
            raise
        with self._state_lock:
            met = bool(result.get("postcondition_met"))
            after_raw = result.get("after_observation")
            if isinstance(after_raw, dict):
                after = _observation(after_raw)
                self._observations[after.observation_id] = (run_id, after, [])
                state.update(observation_id=after.observation_id, observation_revision=after.revision, tree_hash=after.tree_hash)
            state.update(
                status="active",
                action_in_flight=False,
                no_progress=0 if met else int(state.get("no_progress", 0)) + 1,
            )
            self._persist()
            if not met:
                raise PermissionError("desktop action postcondition was not met")
        return result

    def wait(self, params: Dict[str, Any], *, run_id: str) -> Dict[str, Any]:
        run_id = self._require_run_id(run_id)
        with self._state_lock:
            state = self._ensure_usable(run_id)
            previous_hash = state.get("tree_hash")
        result = self.broker.request("wait_for_state", params)
        with self._state_lock:
            observed = result.get("observation")
            current_hash = observed.get("tree_hash") if isinstance(observed, dict) else None
            progressed = bool(result.get("matched")) and (previous_hash is None or current_hash != previous_hash)
            state["no_progress"] = 0 if progressed else int(state.get("no_progress", 0)) + 1
            if isinstance(observed, dict):
                observation = _observation(observed)
                self._observations[observation.observation_id] = (run_id, observation, [])
                state.update(observation_id=observation.observation_id, observation_revision=observation.revision, tree_hash=observation.tree_hash)
            self._persist()
        return result

    def issue_capture_grant(self, observation: Dict[str, Any], *, run_id: str, approval_id: str, approval_verified: bool) -> Dict[str, Any]:
        run_id = self._require_run_id(run_id)
        if not approval_verified:
            raise PermissionError("Target capture requires an exact bound approval.")
        typed = _observation(observation)
        cached = self._observations.get(typed.observation_id)
        if cached is None or cached[0] != run_id or cached[1] != typed:
            raise PermissionError("capture target must be a fresh observation owned by this run")
        grant = self.capture_grants.issue(typed, approval_id=approval_id)
        self._issued_capture_grants[grant.grant_id] = (run_id, grant)
        return asdict(grant)

    def consume_capture_grant(self, grant_id: str, observation: Dict[str, Any], *, run_id: str) -> Dict[str, Any]:
        run_id = self._require_run_id(run_id)
        issued = self._issued_capture_grants.pop(str(grant_id), None)
        if issued is None or issued[0] != run_id:
            raise ValueError("Capture grant is unknown, belongs to another run, or was already consumed.")
        grant = issued[1]
        self.capture_grants.consume(grant, _observation(observation))
        return asdict(grant)

    def _release_if_owner(self, run_id: str) -> None:
        if DesktopLease.owner() == run_id:
            DesktopLease.release(run_id)

    def close_run(self, run_id: str, *, status: str = "closed", reason: str = "run closed") -> Dict[str, Any]:
        run_id = self._require_run_id(run_id)
        with self._state_lock:
            state = self._state_for(run_id)
            state.update(status=status, reason=reason, action_in_flight=False, closed_at=time.time())
            self._release_if_owner(run_id)
            self._persist()
        return {"run_id": run_id, "status": status}

    def inspect_run(self, run_id: str) -> Dict[str, Any]:
        with self._state_lock:
            return dict(self._state_for(run_id, create=False))


desktop_service = DesktopService()

