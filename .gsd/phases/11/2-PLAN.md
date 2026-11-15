---
phase: 11
plan: 2
wave: 2
depends_on: ["1"]
gap_closure: false
---

# Plan 11.2: Headless Private Server Daemon & Enterprise CLI

## Objective
Implement the Headless Private Server Daemon (`backend/server_daemon.py`), the enterprise licensing REST API endpoints (`backend/api/licensing_routes.py` registered in `backend/main.py`), and the Enterprise DataPilot CLI entry point (`backend/cli.py` & `datapilot_cli.py`). This enables DataPilot OS to operate as a multi-client intranet server daemon on private enterprise infrastructure (e.g. binding to `0.0.0.0` or private server IP). It enforces strict offline license gating: binding to `0.0.0.0` or hosting multi-client sessions requires an active `ENTERPRISE_NODE` license; Community tier is strictly constrained to localhost (`127.0.0.1`) and single-worker execution. The implementation is verified with an integration and CLI test suite (`tests/test_server_daemon.py`).

## Context
Load these files for context:
- [.gsd/SPEC.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/SPEC.md) (Pillar 4: Air-Gapped Node Licensing & Private Server Daemon)
- [.gsd/ROADMAP.md](file:///c:/Users/Mr/Desktop/DataPilot%20OS/.gsd/ROADMAP.md) (Phase 11: Headless Private Server Daemon & Enterprise CLI)
- [backend/licensing/node_license.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/licensing/node_license.py) (Phase 11.1 Node License Engine)
- [backend/main.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/main.py) (FastAPI backend server application)

## Tasks

<task type="auto">
  <name>Implement Headless Private Server Daemon, Licensing REST API, and Enterprise CLI</name>
  <files>
    backend/server_daemon.py
    backend/api/licensing_routes.py
    backend/cli.py
    datapilot_cli.py
    backend/main.py
  </files>
  <action>
    Build the Headless Private Server Daemon and Enterprise CLI for DataPilot OS, integrating with the Phase 11.1 node licensing engine and FastAPI router.

    Steps:
    1. Create `backend/server_daemon.py`:
       - Define `LicenseEnforcementError(Exception)` for explicit license gate rejections.
       - Define `ServerDaemonConfig(BaseModel)`:
         * `host: str = "127.0.0.1"`
         * `port: int = 8011`
         * `workers: int = 1`
         * `intranet_mode: bool = False`
         * `license_file: Optional[str] = None`
         * `log_level: str = "info"`
       - Implement `ServerDaemon`:
         * `__init__(config: ServerDaemonConfig)`
         * `validate_startup_constraints() -> LicenseValidationResult`:
           - Obtains machine hardware fingerprint via `get_hardware_fingerprint()`.
           - Loads node license from `config.license_file` (or default paths) via `NodeLicenseEngine().load_license_file()`.
           - Intranet Gate: If `config.intranet_mode is True` or `config.host in ("0.0.0.0", "::")`:
             * If not `license_result.valid` or `license_result.payload.tier == LicenseTier.COMMUNITY`:
               raise `LicenseEnforcementError("Multi-client intranet hosting requires an active Enterprise Node license. Community tier is restricted to localhost (127.0.0.1).")`.
             * If `config.workers > license_result.payload.max_workers`:
               logger.warning(f"Configured workers ({config.workers}) exceeds licensed maximum ({license_result.payload.max_workers}). Clamping to {license_result.payload.max_workers}.")
               config.workers = license_result.payload.max_workers
           - Localhost Gate: If `config.host in ("127.0.0.1", "localhost")` and (not license_result.valid or license_result.payload.tier == LicenseTier.COMMUNITY):
             * Enforces `config.workers = 1`.
           - Return verified `license_result`.
         * `create_uvicorn_server() -> uvicorn.Server`:
           - Prepares `uvicorn.Config("backend.main:app", host=config.host, port=config.port, workers=config.workers, log_level=config.log_level)`.
         * `start()`:
           - Calls `validate_startup_constraints()`, logs node license summary, sets environment variable `DATAPILOT_INTRANET_MODE="1"` if intranet mode is active, and runs uvicorn.
    2. Create `backend/api/licensing_routes.py` and register in `backend/main.py`:
       - Create `router = APIRouter(prefix="/api/licensing", tags=["licensing"])`:
         * `GET /api/licensing/fingerprint`: returns `{"fingerprint": get_hardware_fingerprint()}`.
         * `GET /api/licensing/status`: returns `{ "valid": bool, "status": str, "tier": str, "customer_id": Optional[str], "customer_name": Optional[str], "node_fingerprint": str, "max_workers": int, "expires_at": Optional[int], "features": List[str], "intranet_allowed": bool }`. (Must NOT leak secret master keys!).
         * `POST /api/licensing/install`: accepts `InstallLicenseRequest(license_token: str)`. Validates token against current machine fingerprint. If valid, writes to license file using `save_license_file` and returns validation result. If invalid/tampered, returns 400 with failure reason.
       - Register router in `backend/main.py`: `from backend.api.licensing_routes import router as licensing_router; app.include_router(licensing_router)`.
    3. Create `backend/cli.py` & `datapilot_cli.py`:
       - Implement argument parser in `backend/cli.py`:
         * `datapilot fingerprint`: prints machine hardware fingerprint.
         * `datapilot license verify [--file FILE] [--token TOKEN]`: validates license against local machine, printing status, tier, and limits.
         * `datapilot license issue --customer-id ID --customer-name NAME --fingerprint FP --tier TIER --workers N --days D [--features F1,F2] [--key KEY]`: generates signed token for administrator deployment.
         * `datapilot serve [--host HOST] [--port PORT] [--workers N] [--intranet] [--license-file FILE]`: launches `ServerDaemon`.
       - Create root wrapper `datapilot_cli.py` that delegates to `backend.cli:main()`.

    AVOID: Silent degradation or bypass of the intranet license constraint.
    USE: Explicit `LicenseEnforcementError` to block unauthorized network exposure.
  </action>
  <verify>
    python backend/cli.py fingerprint && python backend/cli.py --help && python backend/cli.py license --help && python backend/cli.py serve --help
  </verify>
  <done>
    `backend/server_daemon.py`, `backend/api/licensing_routes.py`, `backend/cli.py`, and `datapilot_cli.py` exist. CLI displays help and prints fingerprint; daemon rejects 0.0.0.0 without Enterprise license.
  </done>
</task>

<task type="auto">
  <name>Implement Server Daemon Integration, License Gating, and CLI Adversarial Test Suite</name>
  <files>
    tests/test_server_daemon.py
  </files>
  <action>
    Construct a comprehensive integration and adversarial test suite in `tests/test_server_daemon.py` validating daemon startup constraints, licensing REST endpoints, and CLI commands.

    Steps:
    1. ServerDaemon Constraint Validation Tests:
       - Localhost Community execution: `ServerDaemonConfig(host="127.0.0.1", intranet_mode=False)` with default community license passes validation and enforces `workers = 1`.
       - Intranet Community rejection: `ServerDaemonConfig(host="0.0.0.0")` with Community license raises `LicenseEnforcementError` with clear message stating Enterprise Node license is required.
       - Explicit `--intranet` rejection: `ServerDaemonConfig(host="127.0.0.1", intranet_mode=True)` with Community license raises `LicenseEnforcementError`.
       - Enterprise Node authorization: `ServerDaemonConfig(host="0.0.0.0", intranet_mode=True)` with valid Enterprise Node license passes validation and permits configured multi-workers.
       - Worker cap enforcement: requesting `workers = 32` when license `max_workers = 8` clamps `config.workers` to 8 and logs notice.
       - Expired Enterprise license: attempt to start daemon with expired enterprise token raises `LicenseEnforcementError`.
       - Tampered signature Enterprise license: attempt to start daemon with tampered token raises `LicenseEnforcementError`.
       - Hardware mismatch Enterprise license: attempt to start daemon on mismatched machine raises `LicenseEnforcementError`.
    2. Licensing REST API Endpoint Tests:
       - Test `GET /api/licensing/fingerprint`: returns 200, format matches `DPNODE-...`.
       - Test `GET /api/licensing/status`: returns 200 with status fields (`valid`, `tier`, `max_workers`).
       - Test `POST /api/licensing/install` with valid token: returns 200, writes to disk, updates status to valid.
       - Test `POST /api/licensing/install` with corrupted token: returns 400 with error details.
    3. Enterprise CLI Integration Tests:
       - Test `fingerprint` command via CLI argument parser or subprocess runner: returns 0 and prints canonical fingerprint.
       - Test `license issue` command: emits valid token string.
       - Test `license verify` command with issued token: returns 0 and outputs license details.
       - Test `license verify` with corrupted token: exits with non-zero exit code.
       - Test `serve` command argument parsing: correctly maps CLI options to `ServerDaemonConfig`.

    AVOID: Mocking away the validation logic in integration tests; test the genuine constraint enforcement.
    USE: Temporary files for license storage and real cryptographic tokens generated with test signing keys.
  </action>
  <verify>
    python -m pytest tests/test_server_daemon.py -v
  </verify>
  <done>
    `tests/test_server_daemon.py` executes with all test cases passing, confirming license gating on 0.0.0.0, worker concurrency clamping, REST API status, and CLI administrative operations.
  </done>
</task>

## Must-Haves
After all tasks complete, verify:
- [ ] Binding to `0.0.0.0` or `--intranet` is strictly blocked without a valid Enterprise Node license.
- [ ] Community mode is permitted on `127.0.0.1` and restricted to single-worker concurrency.
- [ ] Worker limits in enterprise licenses are strictly enforced and cannot be exceeded.
- [ ] Licensing REST API endpoints (`/api/licensing/status`, `/api/licensing/install`, `/api/licensing/fingerprint`) operate securely without leaking master keys.
- [ ] Enterprise CLI subcommands (`fingerprint`, `license issue`, `license verify`, `serve`) execute reliably.
- [ ] All integration and adversarial tests pass with exit code 0.

## Success Criteria
- [ ] All tasks verified passing
- [ ] Must-haves confirmed
- [ ] No regressions in tests
