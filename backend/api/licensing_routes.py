"""
DataPilot OS — Licensing REST API Endpoints.
Provides endpoints for retrieving local hardware fingerprints, inspecting active
node license state and limits, and securely installing signed enterprise license tokens.
Operates with 100% air-gapped isolation and zero phone-home network telemetry.
"""
from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.licensing.node_license import (
    LicenseTier,
    NodeLicenseEngine,
    get_hardware_fingerprint,
)

logger = logging.getLogger("datapilot.licensing.api")

router = APIRouter(prefix="/api/licensing", tags=["licensing"])


class InstallLicenseRequest(BaseModel):
    """Payload to install a new cryptographically signed offline license token."""
    license_token: str = Field(..., description="Signed HMAC-SHA256 license token string")


class LicenseStatusResponse(BaseModel):
    """Detailed response describing current node license status and capabilities."""
    valid: bool
    status: str
    tier: str
    customer_id: Optional[str] = None
    customer_name: Optional[str] = None
    node_fingerprint: str
    max_workers: int
    expires_at: Optional[int] = None
    features: List[str] = Field(default_factory=list)
    intranet_allowed: bool
    message: str


@router.get("/fingerprint")
async def get_fingerprint():
    """
    Retrieve the immutable hardware fingerprint of the host machine.
    Can be provided to license issuer to generate node-locked license tokens.
    """
    fingerprint = get_hardware_fingerprint()
    return {"fingerprint": fingerprint}


@router.get("/status", response_model=LicenseStatusResponse)
async def get_license_status():
    """
    Retrieve the active license verification status, tier, worker limits,
    and feature flags without exposing cryptographic secret keys.
    """
    engine = NodeLicenseEngine()
    current_fp = get_hardware_fingerprint()
    result = engine.load_license_file(current_fingerprint=current_fp)
    payload = result.payload

    intranet_allowed = bool(
        result.valid
        and payload is not None
        and payload.tier in (LicenseTier.ENTERPRISE_NODE, LicenseTier.ENTERPRISE_CLUSTER)
    )

    return LicenseStatusResponse(
        valid=result.valid,
        status=result.status,
        tier=payload.tier.value if payload else "COMMUNITY",
        customer_id=payload.customer_id if payload else None,
        customer_name=payload.customer_name if payload else None,
        node_fingerprint=payload.node_fingerprint if payload else current_fp,
        max_workers=payload.max_workers if payload else 1,
        expires_at=payload.expires_at if payload else None,
        features=payload.features if payload else [],
        intranet_allowed=intranet_allowed,
        message=result.message,
    )


@router.post("/install")
async def install_license(req: InstallLicenseRequest):
    """
    Install and persist a cryptographically signed license token to local disk.
    Validates token signature, expiration, and hardware binding against the current node.
    Returns 400 Bad Request if token is corrupted, expired, or bound to another machine.
    """
    token_str = req.license_token.strip()
    if not token_str:
        raise HTTPException(status_code=400, detail="License token cannot be empty.")

    engine = NodeLicenseEngine()
    current_fp = get_hardware_fingerprint()
    result = engine.validate_license(token_str, current_fingerprint=current_fp)

    if not result.valid:
        logger.warning("License installation rejected: %s (status: %s)", result.message, result.status)
        raise HTTPException(
            status_code=400,
            detail=f"License installation failed: {result.message} (status: {result.status})",
        )

    saved_path = engine.save_license_file(token_str)
    payload = result.payload

    logger.info(
        "Successfully installed %s license for customer %s (%s) at %s",
        payload.tier.value if payload else "ENTERPRISE",
        payload.customer_name if payload else "N/A",
        payload.customer_id if payload else "N/A",
        saved_path,
    )

    return {
        "success": True,
        "valid": result.valid,
        "status": result.status,
        "tier": payload.tier.value if payload else "COMMUNITY",
        "max_workers": payload.max_workers if payload else 1,
        "saved_path": str(saved_path),
        "message": result.message,
    }
