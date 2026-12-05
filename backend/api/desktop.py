"""Narrow, policy-bound API for the isolated Windows desktop worker."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.desktop.broker import DesktopBrokerError
from backend.desktop.service import DesktopService, desktop_service


router = APIRouter(prefix="/api/desktop", tags=["desktop"])


class InspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Dict[str, Any]
    run_id: str = Field(min_length=1)


class InteractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Dict[str, Any]
    run_id: str = Field(min_length=1)
    approval_id: str = Field(min_length=1)
    mode: str = Field(default="act", pattern="^(plan|act)$")


class WaitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Dict[str, Any]
    tree_hash: Optional[str] = None
    timeout_seconds: float = Field(default=1.0, ge=0.05, le=10.0)
    run_id: str = Field(min_length=1)


class CaptureGrantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation: Dict[str, Any]
    run_id: str = Field(min_length=1)
    approval_id: str = Field(min_length=1)


class ConsumeCaptureGrantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    grant_id: str = Field(min_length=1)
    observation: Dict[str, Any]
    run_id: str = Field(min_length=1)


class CloseDesktopRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str = Field(default="closed", pattern="^(closed|cancelled|succeeded|failed)$")
    reason: str = Field(default="run closed", min_length=1, max_length=500)


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail={"code": "DESKTOP_APPROVAL_REQUIRED", "message": str(exc)}) from exc
    except (DesktopBrokerError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail={"code": "DESKTOP_REQUEST_REJECTED", "message": str(exc)}) from exc


@router.get("/windows")
def list_desktop_windows():
    return {"windows": _call(desktop_service.list_windows)}


@router.get("/model-vision")
def get_model_vision_capability(model: Optional[str] = None):
    from backend.intelligence.ollama_service import ollama_service
    return {"model": model or ollama_service.get_active_model(), "vision_supported": ollama_service.model_supports_vision(model)}


@router.post("/inspect")
def inspect_desktop_window(body: InspectRequest):
    return _call(desktop_service.inspect, body.target, run_id=body.run_id)


@router.post("/interact")
def interact_desktop_element(body: InteractRequest):
    from backend.core.run_events import run_execution_manager
    tool_calls = [{"tool": "interact_desktop_element", "arguments": {"action": body.action}}]
    ok, _code, message = run_execution_manager.verify_and_consume_approval(
        body.approval_id, run_id=body.run_id, tool_calls=tool_calls
    )
    if not ok:
        raise HTTPException(status_code=409, detail={"code": "DESKTOP_APPROVAL_REJECTED", "message": message})
    return _call(desktop_service.interact, body.action, run_id=body.run_id, approval_verified=True, mode=body.mode)


@router.post("/wait")
def wait_for_desktop_state(body: WaitRequest):
    params = body.model_dump(exclude_none=True)
    params.pop("run_id", None)
    return _call(desktop_service.wait, params, run_id=body.run_id)


@router.post("/capture-grant")
def create_target_capture_grant(body: CaptureGrantRequest):
    from backend.core.run_events import run_execution_manager
    tool_calls = [{"tool": "capture_desktop_window", "arguments": {"observation": body.observation}}]
    ok, _code, message = run_execution_manager.verify_and_consume_approval(
        body.approval_id, run_id=body.run_id, tool_calls=tool_calls
    )
    if not ok:
        raise HTTPException(status_code=409, detail={"code": "DESKTOP_APPROVAL_REJECTED", "message": message})
    return _call(
        desktop_service.issue_capture_grant,
        body.observation,
        run_id=body.run_id,
        approval_id=body.approval_id,
        approval_verified=True,
    )


@router.post("/capture-grant/consume")
def consume_target_capture_grant(body: ConsumeCaptureGrantRequest):
    return _call(desktop_service.consume_capture_grant, body.grant_id, body.observation, run_id=body.run_id)


@router.post("/runs/{run_id}/close")
def close_desktop_run(run_id: str, body: CloseDesktopRunRequest):
    return _call(desktop_service.close_run, run_id, status=body.status, reason=body.reason)
