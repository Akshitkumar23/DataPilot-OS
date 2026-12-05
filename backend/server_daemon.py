"""
DataPilot OS — Headless Private Server Daemon.
Provides headless intranet server capabilities on private enterprise infrastructure,
with deterministic offline license enforcement, multi-worker concurrency clamping,
and air-gapped security gating.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Optional

from pydantic import BaseModel, Field
import uvicorn

from backend.licensing.node_license import (
    LicensePayload,
    LicenseTier,
    LicenseValidationResult,
    NodeLicenseEngine,
    get_hardware_fingerprint,
)

logger = logging.getLogger("datapilot.server_daemon")


class LicenseEnforcementError(Exception):
    """Raised when an operation is prohibited by offline node licensing constraints."""
    pass


class ServerDaemonConfig(BaseModel):
    """Configuration options for headless private server daemon execution."""
    host: str = Field(default="127.0.0.1", description="Bind IP address")
    port: int = Field(default=8011, ge=1, le=65535, description="Port to listen on")
    workers: int = Field(default=1, ge=1, description="Number of worker processes")
    intranet_mode: bool = Field(default=False, description="Enable multi-client intranet server mode")
    license_file: Optional[str] = Field(default=None, description="Path to license file")
    log_level: str = Field(default="info", description="Logging level")


class ServerDaemon:
    """
    Headless Private Server Daemon managing FastAPI uvicorn execution
    under strict offline air-gapped node license gating.
    """

    def __init__(
        self,
        config: Optional[ServerDaemonConfig] = None,
        license_engine: Optional[NodeLicenseEngine] = None,
    ):
        self.config = config or ServerDaemonConfig()
        self.license_engine = license_engine or NodeLicenseEngine()

    def is_intranet_target(self) -> bool:
        """Determine if current configuration targets a non-localhost / multi-client intranet interface."""
        if self.config.intranet_mode:
            return True
        # Any interface other than loopback is considered intranet/multi-client hosting
        loopback_hosts = {"127.0.0.1", "localhost", "::1"}
        return self.config.host not in loopback_hosts

    def validate_startup_constraints(self) -> LicenseValidationResult:
        """
        Validate offline licensing constraints prior to binding network sockets.

        Rules:
        1. License file (if present) must be cryptographically valid, untampered, unexpired,
           and bound to this machine's hardware fingerprint. If invalid, fails loudly with LicenseEnforcementError.
        2. Intranet Gate: Binding to 0.0.0.0, non-loopback IPs, or explicit intranet_mode=True
           strictly requires an active ENTERPRISE_NODE or ENTERPRISE_CLUSTER tier license.
           Community tier or missing enterprise licenses raise LicenseEnforcementError.
        3. Multi-worker Concurrency: Worker count is bounded by the license's max_workers.
           If configured workers exceed license limits, it is clamped to max_workers with a logged notice.
        4. Localhost Gate: Community tier is locked to 1 worker. If configured workers > 1,
           it is automatically clamped to 1.
        """
        fingerprint = get_hardware_fingerprint()
        license_result = self.license_engine.load_license_file(
            path=self.config.license_file,
            current_fingerprint=fingerprint,
        )

        if not license_result.valid:
            raise LicenseEnforcementError(
                f"License validation failed: {license_result.message} (status: {license_result.status})"
            )

        payload = license_result.payload
        if payload is None:
            raise LicenseEnforcementError("License validation returned empty payload.")

        is_intranet = self.is_intranet_target()

        if is_intranet:
            # Intranet / Multi-client Gate
            if payload.tier == LicenseTier.COMMUNITY:
                raise LicenseEnforcementError(
                    "Multi-client intranet hosting requires an active Enterprise Node license. "
                    "Community tier is restricted to localhost (127.0.0.1)."
                )

            # Enforce max workers bound
            if self.config.workers > payload.max_workers:
                logger.warning(
                    "Configured workers (%d) exceeds licensed maximum (%d). Clamping to %d.",
                    self.config.workers,
                    payload.max_workers,
                    payload.max_workers,
                )
                self.config.workers = payload.max_workers
        else:
            # Localhost execution
            if payload.tier == LicenseTier.COMMUNITY:
                if self.config.workers > 1:
                    logger.warning(
                        "Community tier is restricted to single-worker execution. Clamping workers from %d to 1.",
                        self.config.workers,
                    )
                    self.config.workers = 1
            else:
                # Enterprise on localhost: clamp to license max_workers if exceeded
                if self.config.workers > payload.max_workers:
                    logger.warning(
                        "Configured workers (%d) exceeds licensed maximum (%d). Clamping to %d.",
                        self.config.workers,
                        payload.max_workers,
                        payload.max_workers,
                    )
                    self.config.workers = payload.max_workers

        return license_result

    def create_uvicorn_server(self) -> uvicorn.Server:
        """Create and configure the uvicorn Server instance."""
        from backend.main import validate_bind_host

        validated_host = validate_bind_host(self.config.host)
        if self.config.workers > 1:
            raise RuntimeError(
                "Multi-worker execution (workers > 1) is disabled while shared registries, "
                "locks, and in-memory state are single-process; configure workers=1."
            )

        uvicorn_config = uvicorn.Config(
            "backend.main:app",
            host=validated_host,
            port=self.config.port,
            workers=1,
            log_level=self.config.log_level,
        )
        return uvicorn.Server(config=uvicorn_config)

    def start(self) -> None:
        """
        Validate license constraints, configure runtime environment,
        and start the uvicorn ASGI server.
        """
        license_result = self.validate_startup_constraints()
        payload = license_result.payload

        if self.config.license_file:
            os.environ["DATAPILOT_LICENSE_FILE"] = os.path.abspath(self.config.license_file)

        if self.is_intranet_target():
            os.environ["DATAPILOT_INTRANET_MODE"] = "1"
        else:
            os.environ.pop("DATAPILOT_INTRANET_MODE", None)

        tier_name = payload.tier.value if payload else "UNKNOWN"
        workers_count = self.config.workers
        logger.info(
            "Starting DataPilot OS Server Daemon on %s:%d (Workers: %d, Tier: %s, Customer: %s)",
            self.config.host,
            self.config.port,
            workers_count,
            tier_name,
            payload.customer_name if payload else "N/A",
        )

        server = self.create_uvicorn_server()
        server.run()
