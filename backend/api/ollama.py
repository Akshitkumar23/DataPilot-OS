"""
DataPilot OS — Ollama API Router.
Exposes Ollama connectivity and model management endpoints.
No fallback: if Ollama is unavailable, returns explicit OLLAMA_UNAVAILABLE status.
"""
import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

try:
    from backend.intelligence.ollama_service import ollama_service
    OLLAMA_SERVICE_AVAILABLE = True
except ImportError as e:
    logger.error(f"OllamaService import failed: {e}")
    ollama_service = None
    OLLAMA_SERVICE_AVAILABLE = False

router = APIRouter(prefix="/api/ollama", tags=["ollama"])


class TestRequest(BaseModel):
    prompt: str = "Respond with exactly: OK"
    model: Optional[str] = None


class ModelSelectRequest(BaseModel):
    model_name: str


@router.get("/status")
def get_ollama_status():
    """Returns current Ollama server status. Never raises — always explicit."""
    if not OLLAMA_SERVICE_AVAILABLE or ollama_service is None:
        return {
            "is_running": False,
            "error_code": "OLLAMA_UNAVAILABLE",
            "message": "OllamaService module could not be loaded.",
            "required_action": "Check backend/intelligence/ollama_service.py for import errors."
        }
    try:
        status = ollama_service.detect_server()
        return status.model_dump()
    except Exception as e:
        logger.error(f"Error detecting Ollama server: {e}", exc_info=True)
        return {
            "is_running": False,
            "error_code": "OLLAMA_UNAVAILABLE",
            "message": f"Failed to detect Ollama server: {str(e)}",
            "required_action": "Ensure Ollama server is running at localhost:11434."
        }


@router.get("/models")
def get_models():
    """Returns list of available Ollama models. Empty list if Ollama offline."""
    if not OLLAMA_SERVICE_AVAILABLE or ollama_service is None:
        return []
    try:
        models = ollama_service.list_models()
        return [m.model_dump() for m in models]
    except Exception as e:
        logger.error(f"Error listing Ollama models: {e}", exc_info=True)
        return []


@router.post("/test")
def test_ollama(request: TestRequest):
    """Sends a test prompt to Ollama to verify connectivity and model responsiveness."""
    if not OLLAMA_SERVICE_AVAILABLE or ollama_service is None:
        return JSONResponse(
            status_code=503,
            content={
                "error": True,
                "error_code": "OLLAMA_UNAVAILABLE",
                "message": "OllamaService not loaded.",
                "recoverable": True,
                "required_action": "Ensure Ollama is running: run 'ollama serve' in a terminal."
            }
        )
    try:
        from backend.intelligence.ollama_service import OllamaRequest
        req = OllamaRequest(
            prompt=request.prompt,
            model=request.model,
            timeout_sec=10.0
        )
        response = ollama_service.structured_request(req)
        return response.model_dump()
    except Exception as e:
        logger.error(f"Error during Ollama test: {e}", exc_info=True)
        return JSONResponse(
            status_code=503,
            content={
                "error": True,
                "error_code": "OLLAMA_TEST_FAILED",
                "message": f"Ollama test request failed: {str(e)}",
                "recoverable": True,
                "required_action": "Check Ollama server logs and model availability."
            }
        )


@router.post("/model/select")
def select_model(request: ModelSelectRequest):
    """Sets the active Ollama model for all DataPilot operations."""
    if not OLLAMA_SERVICE_AVAILABLE or ollama_service is None:
        return JSONResponse(status_code=503, content={"error": "OllamaService not available"})
    try:
        success = ollama_service.set_active_model(request.model_name)
        if success:
            return {"status": "success", "active_model": request.model_name}
        return JSONResponse(
            status_code=404,
            content={
                "error": True,
                "error_code": "OLLAMA_MODEL_UNAVAILABLE",
                "message": f"Model '{request.model_name}' not found in available models.",
                "recoverable": True,
                "required_action": f"Pull the model first: ollama pull {request.model_name}"
            }
        )
    except Exception as e:
        logger.error(f"Error selecting model {request.model_name}: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": True,
                "error_code": "OLLAMA_SELECT_ERROR",
                "message": f"Error selecting model: {str(e)}"
            }
        )


_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/-]{2,80}$")

_HARDWARE_MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "model_name": "qwen2.5:3b-instruct",
        "tier": "compact",
        "min_ram_gb": 4.0,
        "size_gb_approx": 2.0,
        "reason": "Fast general & tool-calling model for laptops (<= 6 GB available RAM).",
    },
    {
        "model_name": "qwen2.5:7b-instruct",
        "tier": "balanced",
        "min_ram_gb": 6.0,
        "size_gb_approx": 4.7,
        "reason": "Balanced analytical reasoning & tool-calling model (6-14 GB available RAM).",
    },
    {
        "model_name": "qwen2.5-coder:7b",
        "tier": "balanced",
        "min_ram_gb": 6.0,
        "size_gb_approx": 4.7,
        "reason": "Code, SQL & Python generation specialist (6-14 GB available RAM).",
    },
    {
        "model_name": "qwen2.5:14b-instruct",
        "tier": "high_capacity",
        "min_ram_gb": 14.0,
        "size_gb_approx": 9.0,
        "reason": "High-accuracy multi-step data science reasoning (> 14 GB available RAM).",
    },
]


def _get_memory_telemetry() -> Dict[str, Any]:
    """Read host total and available physical RAM via platform telemetry."""
    try:
        from backend.agent.copilot_tools import _read_memory_telemetry
        telemetry = _read_memory_telemetry()
        if isinstance(telemetry, dict) and telemetry.get("total_gb") is not None:
            return {
                "total_gb": telemetry.get("total_gb"),
                "available_gb": telemetry.get("available_gb"),
                "used_percent": telemetry.get("used_percent"),
            }
    except Exception as exc:
        logger.debug("copilot_tools._read_memory_telemetry unavailable, using direct fallback: %s", exc)

    if os.name == "nt":
        try:
            import ctypes

            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatusEx()
            stat.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return {
                    "total_gb": round(stat.ullTotalPhys / (1024 ** 3), 2),
                    "available_gb": round(stat.ullAvailPhys / (1024 ** 3), 2),
                    "used_percent": int(stat.dwMemoryLoad),
                }
        except Exception as exc:
            logger.warning("GlobalMemoryStatusEx RAM inspection failed: %s", exc)
    elif os.path.exists("/proc/meminfo"):
        try:
            info: Dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        nums = re.findall(r"\d+", v)
                        if nums:
                            info[k.strip()] = int(nums[0])
            total_kb = info.get("MemTotal", 0)
            avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
            if total_kb > 0:
                return {
                    "total_gb": round(total_kb / (1024 ** 2), 2),
                    "available_gb": round(avail_kb / (1024 ** 2), 2),
                    "used_percent": round(100.0 * (total_kb - avail_kb) / total_kb, 1),
                }
        except Exception as exc:
            logger.warning("/proc/meminfo RAM inspection failed: %s", exc)

    return {"total_gb": None, "available_gb": None, "used_percent": None}


class ModelPullRequest(BaseModel):
    model_name: str
    online_consent: Optional[bool] = None


@router.get("/recommendations")
def get_model_recommendations():
    """Return hardware RAM telemetry, installed models, and RAM-tiered Ollama model recommendations."""
    mem = _get_memory_telemetry()
    avail_gb = mem.get("available_gb")
    total_gb = mem.get("total_gb")
    eff_ram_gb = (
        float(avail_gb)
        if isinstance(avail_gb, (int, float)) and avail_gb > 0
        else (float(total_gb) if isinstance(total_gb, (int, float)) and total_gb > 0 else None)
    )

    if eff_ram_gb is None or eff_ram_gb <= 6.0:
        target_tier = "compact"
    elif eff_ram_gb <= 14.0:
        target_tier = "balanced"
    else:
        target_tier = "high_capacity"

    installed_models: List[str] = []
    active_model: Optional[str] = None
    if OLLAMA_SERVICE_AVAILABLE and ollama_service is not None:
        try:
            active_model = ollama_service.get_active_model()
        except Exception as exc:
            logger.warning("Failed reading active Ollama model: %s", exc)
        try:
            models = ollama_service.list_models()
            installed_models = [m.name for m in (models or []) if getattr(m, "name", None)]
        except Exception as exc:
            logger.warning("Failed listing installed Ollama models: %s", exc)

    installed_set = {m.strip() for m in installed_models if m}
    recommendations: List[Dict[str, Any]] = []
    for entry in _HARDWARE_MODEL_CATALOG:
        m_name = entry["model_name"]
        is_installed = m_name in installed_set or f"{m_name}:latest" in installed_set
        recommendations.append({
            **entry,
            "installed": is_installed,
            "recommended": entry["tier"] == target_tier,
            "active": bool(active_model and active_model.strip() == m_name),
        })

    return {
        "memory": {
            "total_gb": mem.get("total_gb"),
            "available_gb": mem.get("available_gb"),
            "used_percent": mem.get("used_percent"),
        },
        "ram_tier": target_tier,
        "active_model": active_model,
        "installed_models": installed_models,
        "recommendations": recommendations,
    }


@router.post("/model/pull")
def pull_ollama_model(request: ModelPullRequest):
    """Safely pull an Ollama model only when model name is valid and network egress is enabled."""
    clean_name = str(request.model_name or "").strip()
    if (
        not _MODEL_NAME_RE.fullmatch(clean_name)
        or ".." in clean_name
        or "://" in clean_name
        or clean_name.startswith(("/", ".", ":", "-"))
        or clean_name.endswith(("/", ":", "."))
    ):
        return JSONResponse(
            status_code=400,
            content={
                "error": True,
                "code": "INVALID_MODEL_NAME",
                "error_code": "INVALID_MODEL_NAME",
                "message": "Invalid model name. Allowed pattern: ^[A-Za-z0-9._:/-]{2,80}$ without path traversal.",
                "detail": {
                    "code": "INVALID_MODEL_NAME",
                    "message": "Invalid model name format.",
                },
            },
        )

    from backend.agent.network_policy import network_policy_manager

    policy = network_policy_manager.get_policy()
    network_enabled = bool(policy.get("allow_web_search")) or (policy.get("air_gap_mode") is False)
    if not network_enabled or request.online_consent is False:
        network_policy_manager.record_outbound_audit(
            "ollama_pull",
            clean_name,
            "blocked",
            "Blocked model pull while air-gap mode is enabled.",
        )
        return JSONResponse(
            status_code=403,
            content={
                "error": True,
                "code": "AIRGAP_BLOCKED",
                "error_code": "AIRGAP_BLOCKED",
                "message": "Model downloads are blocked in Air-Gapped mode. Enable online access in Network Policy first.",
                "recoverable": True,
                "required_action": "Enable allow_web_search (disable air_gap_mode) in Network Policy settings.",
                "detail": {
                    "code": "AIRGAP_BLOCKED",
                    "message": "Model downloads are blocked in Air-Gapped mode.",
                },
            },
        )

    base_url = (
        ollama_service.OLLAMA_URL
        if OLLAMA_SERVICE_AVAILABLE and ollama_service is not None
        else os.getenv("OLLAMA_URL", "http://localhost:11434")
    ).rstrip("/")
    pull_url = f"{base_url}/api/pull"
    body_bytes = json.dumps({"name": clean_name, "stream": False}).encode("utf-8")
    req = urllib.request.Request(
        pull_url,
        data=body_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            raw_text = resp.read().decode("utf-8")
        data = json.loads(raw_text) if raw_text.strip() else {"status": "success"}
        if isinstance(data, dict) and data.get("error"):
            err_detail = str(data.get("error"))
            network_policy_manager.record_outbound_audit("ollama_pull", clean_name, "error", err_detail)
            return JSONResponse(
                status_code=502,
                content={
                    "error": True,
                    "code": "OLLAMA_PULL_FAILED",
                    "error_code": "OLLAMA_PULL_FAILED",
                    "message": f"Ollama failed pulling '{clean_name}': {err_detail}",
                    "detail": {"code": "OLLAMA_PULL_FAILED", "message": err_detail},
                },
            )
    except urllib.error.HTTPError as exc:
        err_msg = f"HTTP {exc.code}: {exc.reason}"
        logger.error("Ollama pull HTTP error for %s: %s", clean_name, err_msg)
        network_policy_manager.record_outbound_audit("ollama_pull", clean_name, "error", err_msg)
        return JSONResponse(
            status_code=502,
            content={
                "error": True,
                "code": "OLLAMA_PULL_FAILED",
                "error_code": "OLLAMA_PULL_FAILED",
                "message": f"Ollama pull failed for '{clean_name}': {err_msg}",
                "detail": {"code": "OLLAMA_PULL_FAILED", "message": err_msg},
            },
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.error("Ollama pull connection error for %s: %s", clean_name, exc)
        network_policy_manager.record_outbound_audit("ollama_pull", clean_name, "error", str(exc))
        return JSONResponse(
            status_code=503,
            content={
                "error": True,
                "code": "OLLAMA_UNAVAILABLE",
                "error_code": "OLLAMA_UNAVAILABLE",
                "message": f"Ollama server unreachable while pulling '{clean_name}': {exc}",
                "detail": {"code": "OLLAMA_UNAVAILABLE", "message": str(exc)},
            },
        )
    except json.JSONDecodeError as exc:
        logger.error("Invalid JSON from Ollama pull for %s: %s", clean_name, exc)
        network_policy_manager.record_outbound_audit("ollama_pull", clean_name, "error", "Invalid JSON response")
        return JSONResponse(
            status_code=502,
            content={
                "error": True,
                "code": "OLLAMA_PULL_FAILED",
                "error_code": "OLLAMA_PULL_FAILED",
                "message": f"Malformed response from Ollama while pulling '{clean_name}'.",
                "detail": {"code": "OLLAMA_PULL_FAILED", "message": str(exc)},
            },
        )

    network_policy_manager.record_outbound_audit("ollama_pull", clean_name, "success", "Model pulled via Ollama /api/pull")
    if OLLAMA_SERVICE_AVAILABLE and ollama_service is not None:
        try:
            ollama_service.list_models()
        except Exception as exc:
            logger.warning("Failed refreshing Ollama model cache after pull of %s: %s", clean_name, exc)

    return {
        "ok": True,
        "status": data.get("status", "success") if isinstance(data, dict) else "success",
        "model_name": clean_name,
        "detail": data,
    }
