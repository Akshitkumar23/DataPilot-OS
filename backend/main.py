"""
DataPilot OS — Backend API Server.
Industry-grade no-fallback data science workspace backend.
All requests go through typed validation and explicit error states.
"""
import secrets
import os
import socket
import ipaddress
import logging


def _prefer_ipv4_for_remote_hosts() -> None:
    """Prefer IPv4 ahead of IPv6 on Windows for remote hosts to avoid 100s+ IPv6 SYN stalls."""
    if os.name != "nt" or os.getenv("DATAPILOT_PREFER_IPV4", "1").strip().lower() in {"0", "false", "no"}:
        return
    if getattr(socket.getaddrinfo, "_datapilot_ipv4_sorted", False):
        return
    orig_getaddrinfo = socket.getaddrinfo

    def _sorted_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        results = orig_getaddrinfo(host, port, family, type, proto, flags)
        if family == 0 and host not in {None, "", "localhost", "127.0.0.1", "::1"} and len(results) > 1:
            results = sorted(results, key=lambda item: 0 if item[0] == socket.AF_INET else 1)
        return results

    _sorted_getaddrinfo._datapilot_ipv4_sorted = True  # type: ignore[attr-defined]
    socket.getaddrinfo = _sorted_getaddrinfo


_prefer_ipv4_for_remote_hosts()
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from backend.core.execution_trace import (
    attach_uvicorn_access_filter,
    configure_root_logging,
    resolve_origin,
    trace_event,
)

def _configure_backend_logging() -> None:
    """Configure one durable backend log sink when the desktop shell requests it.

    The Electron application may intentionally detach the scientific Python
    process so it survives a window restart.  In that mode stdout is not a
    dependable diagnostic channel.  A bounded rotating file is therefore the
    authoritative process log for both packaged and local launches.
    """
    configure_root_logging()
    attach_uvicorn_access_filter()


_configure_backend_logging()
logger = logging.getLogger(__name__)

# Configure logging before importing routers. Router imports bootstrap the
# registry, so doing this afterwards loses the most valuable startup evidence.
from backend.api.ollama import router as ollama_router
from backend.api.datasets import router as datasets_router
from backend.api.code import router as code_router
from backend.api.results import router as results_router
from backend.api.production import router as production_router
from backend.api.chat import router as chat_router
from backend.api.graph import router as graph_router
from backend.api.workflows import router as workflows_router
from backend.api.workflow_routes import router as workflow_routes_router
from backend.api.operations import router as operations_router
from backend.api.governance import router as governance_router
from backend.api.eda import router as eda_router
from backend.api.ml import router as ml_router
from backend.api.unsupervised import router as unsupervised_router
from backend.api.timeseries import router as timeseries_router
from backend.api.sql import router as sql_router
from backend.api.reports import router as reports_router
from backend.api.agent import router as agent_router
from backend.api.receipt_routes import router as receipts_router, receipt_repo
from backend.api.governance_routes import router as governance_pii_router
from backend.api.streaming_routes import router as streaming_router
from backend.api.licensing_routes import router as licensing_router
from backend.api.model_routes import router as model_router
from backend.api.extensions import router as extensions_router
from backend.api.desktop import router as desktop_router

try:
    from backend.intelligence.ollama_service import DEFAULT_PLANNER_MODEL, ollama_service
except ImportError:
    DEFAULT_PLANNER_MODEL = os.getenv("OLLAMA_PLANNER_MODEL", "qwen2.5:7b-instruct")
    ollama_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    attach_uvicorn_access_filter()
    logger.info("DataPilot OS Backend v2.0 starting...")
    try:
        from backend.persistence.workflow_store import workflow_store
        workflow_store._load_from_disk()
        logger.info("Workflow store loaded from disk.")
    except Exception as e:
        logger.warning(f"Could not load workflow store: {e}")
    try:
        from backend.persistence.provenance_store import provenance_store
        provenance_store._load_from_disk()
        logger.info("Provenance store loaded from disk.")
    except Exception as e:
        logger.warning(f"Could not load provenance store: {e}")
    try:
        from backend.agent.permissions import workspace_registry
        workspace_registry.load_settings()
        logger.info(
            "Agent access settings loaded (policy=%s, full_access=%s).",
            workspace_registry.get_policy().value,
            workspace_registry.get_full_access(),
        )
    except Exception as e:
        logger.warning(f"Could not load agent access settings: {e}")
    app.state.effect_recovery = {"status": "ok", "effects": []}
    try:
        from pathlib import Path
        from backend.agent.effect_journal import EffectJournal
        from backend.agent.permissions import workspace_registry

        candidates = {Path(".datapilot/effects.db")}
        candidates.update(Path(root) / ".datapilot" / "effects.db" for root in workspace_registry.get_authorized_workspaces())
        recovered = []
        for db_path in candidates:
            if db_path.exists():
                recovered.extend(EffectJournal(db_path).recover())
        if recovered:
            app.state.effect_recovery = {"status": "needs_attention", "effects": recovered}
            logger.error("Effect recovery requires user attention: %s", recovered)
    except Exception as e:
        app.state.effect_recovery = {"status": "needs_attention", "error": str(e)}
        logger.exception("Effect journal recovery failed closed")
    yield
    logger.info("DataPilot OS Backend shutting down.")

app = FastAPI(
    title="DataPilot OS Backend",
    description="Industry-grade no-fallback data science workspace backend.",
    version="2.0",
    lifespan=lifespan
)

# Hardened CORS: allow local Electron renderer and dev origins only
_allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8011",
    "http://127.0.0.1:8011",
    "null",
]
_extra_origins = os.getenv("DATAPILOT_ALLOWED_ORIGINS", "").strip()
if _extra_origins:
    _allowed_origins.extend([o.strip() for o in _extra_origins.split(",") if o.strip()])

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# Authentication verification helper
def _is_loopback_host(host: str) -> bool:
    normalized = (host or "").strip().strip("[]").lower()
    if normalized in {"localhost", "testclient"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def validate_bind_host(host: str) -> str:
    """Fail closed when an unauthenticated backend is exposed off-machine."""
    normalized = (host or "").strip() or "127.0.0.1"
    if not os.getenv("DATAPILOT_API_TOKEN", "").strip() and not _is_loopback_host(normalized):
        raise RuntimeError("DATAPILOT_API_TOKEN is required for non-loopback backend binding.")
    return normalized


def verify_token(request: Request):
    api_token = os.getenv('DATAPILOT_API_TOKEN', '').strip()
    if not api_token:
        client_host = request.client.host if request.client else ""
        # In-process tests have no external browser/process trust boundary.
        if client_host == "testclient":
            return True
        raise HTTPException(status_code=401, detail='Desktop API token is required')
    auth = request.headers.get('Authorization', '').strip()
    if not auth or not auth.lower().startswith('bearer '):
        raise HTTPException(status_code=401, detail='Unauthorized: Missing or invalid Bearer token')
    token = auth[7:].strip()
    if not secrets.compare_digest(token, api_token):
        raise HTTPException(status_code=401, detail='Invalid authorization token')
    return True

# Public unauthenticated health check endpoints
@app.get("/livez")
def liveness_check():
    """Fast process liveness probe: no Ollama/network/model work is allowed."""
    # Electron uses this opaque value to prove that a warm local service was
    # started from the same packaged backend binary as the visible desktop
    # shell.  It is supplied by Electron at spawn time, not derived from a
    # dataset, query, or user input.
    return {
        "status": "live",
        "version": "2.0",
        "backend": "DataPilot OS",
        "release_id": os.getenv("DATAPILOT_RELEASE_ID"),
    }


@app.get("/")
@app.get("/health")
@app.get("/api/v2/health")
def health_check():
    """Readiness endpoint, including the local Ollama planner dependency."""
    readiness_stat = {"ready": False, "error_code": "OLLAMA_SERVICE_NOT_LOADED", "error_message": "OllamaService not loaded"}
    if ollama_service:
        try:
            readiness = ollama_service.verify_ready()
            readiness_stat = readiness.model_dump()
        except Exception as e:
            readiness_stat = {"ready": False, "error_code": "OLLAMA_CHECK_ERROR", "error_message": str(e)}

    is_online = readiness_stat.get("ready", False)
    
    # Verify ToolSpec and driver bootstrap readiness
    from modules.capability_registry import capability_registry
    toolspec_count = len(capability_registry.list_tool_specs())
    toolspec_ready = toolspec_count >= 12

    model_gateway_stat = {}
    is_ollama_active = True
    try:
        from backend.intelligence.model_gateway import ProviderType, model_gateway
        raw_provider = model_gateway.config.active_provider
        active_provider_val = (
            raw_provider.value if hasattr(raw_provider, "value") else str(raw_provider)
        )
        is_ollama_active = str(active_provider_val).strip().lower() == ProviderType.OLLAMA.value
        adapter = model_gateway.get_active_adapter()
        gateway_health = adapter.check_health()
        model_gateway_stat = {
            "active_provider": active_provider_val,
            "active_model": model_gateway.config.active_model,
            "is_available": gateway_health.is_available,
            "endpoint_url": gateway_health.endpoint_url,
        }
    except Exception as e:
        model_gateway_stat = {"is_available": False, "error": str(e)}

    gateway_available = bool(model_gateway_stat.get("is_available", False))
    if is_ollama_active:
        is_planner_online = bool(is_online or gateway_available)
        ollama_ready = bool(readiness_stat.get("ready", False))
        model_ready = bool(readiness_stat.get("model_available", False) or gateway_available)
        configured_model = os.getenv("OLLAMA_MODEL") or readiness_stat.get("model") or model_gateway_stat.get("active_model") or DEFAULT_PLANNER_MODEL
    else:
        is_planner_online = gateway_available
        ollama_ready = gateway_available
        model_ready = gateway_available
        configured_model = model_gateway_stat.get("active_model") or readiness_stat.get("model") or os.getenv("OLLAMA_MODEL") or DEFAULT_PLANNER_MODEL

    return {
        "status": "online" if is_planner_online else "unavailable",
        "version": "2.0",
        "backend": "DataPilot OS",
        "release_id": os.getenv("DATAPILOT_RELEASE_ID"),
        "ollama_ready": ollama_ready,
        "model_ready": model_ready,
        "configured_model": configured_model,
        "intent_planner_ready": is_planner_online,
        "toolspec_ready": toolspec_ready,
        "toolspec_count": toolspec_count,
        "ollama_status": readiness_stat,
        "model_gateway_status": model_gateway_stat,
    }

app.include_router(chat_router, dependencies=[Depends(verify_token)])
app.include_router(ollama_router, dependencies=[Depends(verify_token)])
app.include_router(datasets_router, dependencies=[Depends(verify_token)])
app.include_router(code_router, dependencies=[Depends(verify_token)])
app.include_router(results_router, dependencies=[Depends(verify_token)])
app.include_router(production_router, dependencies=[Depends(verify_token)])
app.include_router(graph_router, dependencies=[Depends(verify_token)])
app.include_router(workflow_routes_router, dependencies=[Depends(verify_token)])
app.include_router(workflows_router, dependencies=[Depends(verify_token)])
app.include_router(operations_router, dependencies=[Depends(verify_token)])
app.include_router(governance_router, dependencies=[Depends(verify_token)])
app.include_router(eda_router, dependencies=[Depends(verify_token)])
app.include_router(ml_router, dependencies=[Depends(verify_token)])
app.include_router(unsupervised_router, dependencies=[Depends(verify_token)])
app.include_router(timeseries_router, dependencies=[Depends(verify_token)])
app.include_router(sql_router, dependencies=[Depends(verify_token)])
app.include_router(reports_router, dependencies=[Depends(verify_token)])
app.include_router(agent_router, dependencies=[Depends(verify_token)])
app.include_router(receipts_router, dependencies=[Depends(verify_token)])
app.include_router(governance_pii_router, dependencies=[Depends(verify_token)])
app.include_router(streaming_router, dependencies=[Depends(verify_token)])
app.include_router(licensing_router, dependencies=[Depends(verify_token)])
app.include_router(model_router, dependencies=[Depends(verify_token)])
app.include_router(extensions_router, dependencies=[Depends(verify_token)])
app.include_router(desktop_router, dependencies=[Depends(verify_token)])


# Provide transparent flattened route inspection for verification harnesses
_orig_fastapi_routes = FastAPI.routes

def _get_flattened_routes(self):
    try:
        from fastapi.routing import _iter_routes_with_context
        flattened = []
        for r, ctx in _iter_routes_with_context(self.router.routes):
            if ctx is not None and getattr(ctx, "path", None):
                class _RouteProxy:
                    def __init__(self, target, effective_path):
                        self._target = target
                        self.path = effective_path
                    def __getattr__(self, name):
                        return getattr(self._target, name)
                flattened.append(_RouteProxy(r, ctx.path))
            else:
                flattened.append(r)
        return flattened
    except Exception:
        return _orig_fastapi_routes.fget(self)

FastAPI.routes = property(_get_flattened_routes)


def _quarantined_endpoint(path_family: str) -> JSONResponse:
    return JSONResponse(
        status_code=410,
        content={
            "error": True,
            "code": "QUARANTINED_ENDPOINT",
            "message": (
                f"The legacy {path_family} API is quarantined. "
                "Analytical requests must use the typed /api/chat pipeline."
            ),
            "required_action": "Use /api/chat or a registered deterministic capability.",
        },
    )


@app.api_route(
    "/api/execution/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    dependencies=[Depends(verify_token)],
    include_in_schema=False,
)
async def quarantined_execution_api(path: str):
    return _quarantined_endpoint("arbitrary-code execution")


@app.api_route(
    "/api/intent/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    dependencies=[Depends(verify_token)],
    include_in_schema=False,
)
async def quarantined_intent_api(path: str):
    return _quarantined_endpoint("duplicate intent")

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    trace_event(
        "api.http_error",
        level=logging.WARNING if exc.status_code < 500 else logging.ERROR,
        status=exc.status_code,
        path=request.url.path,
        method=request.method,
        detail=exc.detail,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": True, "message": exc.detail, "detail": exc.detail}
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    trace_event(
        "api.error",
        level=logging.ERROR,
        path=request.url.path,
        method=request.method,
        exc=type(exc).__name__,
        origin=resolve_origin(exc),
        msg=str(exc),
    )
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "DataPilotError", "message": str(exc)}
    )

if __name__ == '__main__':
    uvicorn.run(
        "backend.main:app",
        host=validate_bind_host(os.getenv("DATAPILOT_BACKEND_HOST", "127.0.0.1")),
        port=int(os.getenv("DATAPILOT_BACKEND_PORT", "8011")),
        # Explicit opt-in only.  Reload supervises an extra child process and
        # is a development convenience, not a desktop-runtime default.
        reload=os.getenv("DATAPILOT_DEV_RELOAD", "0") == "1",
    )
