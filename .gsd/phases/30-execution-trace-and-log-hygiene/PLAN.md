# Phase 30 — Execution Trace & Log Hygiene Plan

## Goal
1. Eliminate startup double-logging (`modules.capability_registry`, `modules.planning_agent`, `modules.execution_engine`) and demote per-item registration spam to `DEBUG` with a single concise `INFO` summary.
2. Suppress routine `200`/`204`/`304` `/health`, `/livez`, `/api/v2/health`, `/favicon.ico` Uvicorn access-log spam while keeping non-health routes and `4xx`/`5xx` access errors visible.
3. Add a compact, single-line, side-effect-free, PII- and secret-redacted `TRACE | req=<id> | hop=<hop> | ...` execution trace spanning HTTP router -> intent/router decision -> active tool selection -> LLM turn -> tool dispatch (`module.qualname` + sanitized args) -> underlying engine/operator -> error (`origin=relpath:line`) -> completion, without mutating governance audit state (`pii_vault`) or breaking any existing `pytest caplog` assertions (`propagate=True` preserved).
4. Eliminate bogus `POST /api/datasets/authorize-source` `404 Not Found` requests caused by the greedy query regex and `DBConnectionModal` double-connect in `src/App.jsx` (without editing the protected Home block).

## Shared Interface Contract (`backend/core/execution_trace.py`)
Executor 1 MUST implement and Executor 2 MUST import exact symbols:
```python
trace_request_id: contextvars.ContextVar[Optional[str]]

def get_trace_request_id(default: str = "ephemeral") -> str
def set_trace_request_id(req_id: Optional[str]) -> contextvars.Token
def reset_trace_request_id(token: Optional[contextvars.Token]) -> None

@contextmanager
def trace_scope(req_id: Optional[str]) -> Iterator[str]

def sanitize_for_trace(value: Any, max_len: int = 240, max_depth: int = 3) -> Any
def resolve_origin(exc: Optional[BaseException] = None, target: Any = None) -> Optional[str]
def format_target(target: Any) -> Optional[str]
def trace_event(
    hop: str,
    *,
    req_id: Optional[str] = None,
    level: int = logging.INFO,
    **fields: Any,
) -> str

class HealthProbeAccessFilter(logging.Filter): ...
def attach_uvicorn_access_filter(logger_name: str = "uvicorn.access") -> bool
def configure_root_logging(*, console: Optional[bool] = None, level: int = logging.INFO) -> None
```

## Wave 1 — Parallel Work Packages (Zero File Overlap)
- **Package A (Core Logging & Startup Hygiene)**:
  - Files: `backend/core/execution_trace.py` (new), `backend/main.py`, `backend/production_entry.py`, `electron/main.cjs`, `modules/capability_registry.py`, `modules/planning_agent.py`, `modules/execution_engine.py`, `modules/auto_insights.py`, `modules/ml_engine.py`, `modules/report_generator.py`, `modules/visualization.py`.
- **Package B (End-to-End Query Trace Instrumentation)**:
  - Files: `backend/api/chat.py`, `backend/agent/copilot_agent.py`, `backend/agent/copilot_tools.py`, `backend/intelligence/ollama_service.py`, `backend/ds_engine/operators/registry.py`, `backend/agent/orchestrator.py`, `modules/query_orchestrator.py`, `modules/semantic_planner.py`.
- **Package C (Frontend `authorize-source` 404 & Health Poll Hygiene)**:
  - Files: `src/utils/datasetPathExtractor.js` (new), `src/App.jsx` (strictly outside Home block lines `1550-1803`), `tests/test_frontend_authorize_and_health.mjs` (new).

## Wave 2 — Integration & Adversarial Verification
- Independent `gsd-verifier` creates `tests/test_logging_and_execution_trace.py` (testing single-emission root propagation, `/health`/`/livez` 200 suppression vs 500/404 visibility, non-mutating PII+secret redaction, multi-hop `req_id` correlation, failure `origin=relpath:line` capture, SQL/query sanitization preserving existing `[query_sql]` & `[copilot]` log contracts), runs existing regression suites, `npm run build`, `npx oxlint`, and live trace smoke checks.
