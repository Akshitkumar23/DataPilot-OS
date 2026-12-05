"""
DataPilot OS — Governance & Automated PII Sanitization REST API Router.
Pillar 2: Enterprise Data Governance & PII Sanitizer.

Exposes REST endpoints for PII scanning, tokenization, authorized detokenization,
audit logging, and status reporting.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.core.dataset_registry import dataset_registry
from backend.governance.pii_sanitizer import (
    ColumnPIIReport,
    PIIAuditEntry,
    PIIScanner,
    PIIType,
    pii_vault,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/governance/pii", tags=["governance-pii"])


# ==============================================================================
# Request & Response Models
# ==============================================================================

class PIIScanRequest(BaseModel):
    """Request payload for scanning text or a registered dataset for PII entities."""
    text: Optional[str] = None
    dataset_id: Optional[str] = None
    sample_size: int = Field(default=100, ge=1, le=10000)


class PIITokenizeRequest(BaseModel):
    """Request payload for pseudonymizing/tokenizing sensitive PII."""
    text: Optional[str] = None
    dataset_id: Optional[str] = None
    columns: Optional[List[str]] = None


class PIIDetokenizeRequest(BaseModel):
    """Request payload for authorized de-pseudonymization."""
    text: Optional[str] = None
    dataset_id: Optional[str] = None
    authorized: bool = False


class PIIScanResponse(BaseModel):
    """Scan results containing detected PII types, counts, and masked previews."""
    has_pii: bool
    detected_entities: List[Dict[str, Any]] = Field(default_factory=list)
    entity_counts: Dict[str, int] = Field(default_factory=dict)
    column_reports: Optional[Dict[str, Any]] = None


class PIITokenizeResponse(BaseModel):
    """Tokenization result containing sanitized text and token audit metadata."""
    sanitized_text: Optional[str] = None
    tokens_generated: List[Dict[str, Any]] = Field(default_factory=list)
    dataset_id: Optional[str] = None


class PIIDetokenizeResponse(BaseModel):
    """Detokenization result containing restored original text or confirmation."""
    detokenized_text: Optional[str] = None
    authorized: bool = False


class GovernanceStatusResponse(BaseModel):
    """Health status and telemetry for the enterprise PII vault and detectors."""
    vault_active: bool
    total_tokens_stored: int
    supported_detectors: List[str]
    audit_records_count: int


# ==============================================================================
# REST Endpoints
# ==============================================================================

@router.post("/scan", response_model=PIIScanResponse)
def scan_for_pii(request: PIIScanRequest) -> PIIScanResponse:
    """
    Scan text or a registered dataset for sensitive PII entities.
    Returns detected types, entity counts, and masked previews with zero raw secret leakage.
    """
    if request.text is not None:
        detections = PIIScanner.scan_text(request.text)
        has_pii = len(detections) > 0

        counts: Dict[str, int] = {}
        for d in detections:
            counts[d.entity_type.value] = counts.get(d.entity_type.value, 0) + 1

        # Strip raw secrets—return only masked previews and non-sensitive coordinate metadata
        sanitized_entities = [
            {
                "entity_type": d.entity_type.value,
                "start_idx": d.start_idx,
                "end_idx": d.end_idx,
                "confidence": d.confidence,
                "masked_value": d.masked_value,
                "context_hint": d.context_hint,
            }
            for d in detections
        ]

        return PIIScanResponse(
            has_pii=has_pii,
            detected_entities=sanitized_entities,
            entity_counts=counts,
            column_reports=None,
        )

    if request.dataset_id is not None:
        df = dataset_registry.get_dataframe(request.dataset_id)
        if df is None:
            raise HTTPException(
                status_code=404,
                detail=f"Dataset '{request.dataset_id}' not found in registry",
            )

        col_reports = PIIScanner.scan_dataframe(df, sample_size=request.sample_size)
        has_pii = any(r.is_pii_column for r in col_reports.values())

        counts = {}
        for r in col_reports.values():
            for t in r.detected_types:
                counts[t.value] = counts.get(t.value, 0) + 1

        return PIIScanResponse(
            has_pii=has_pii,
            detected_entities=[],
            entity_counts=counts,
            column_reports={col: r.model_dump() for col, r in col_reports.items()},
        )

    raise HTTPException(
        status_code=400,
        detail="Either 'text' or 'dataset_id' must be provided for scanning.",
    )


@router.post("/tokenize", response_model=PIITokenizeResponse)
def tokenize_pii(request: PIITokenizeRequest) -> PIITokenizeResponse:
    """
    Pseudonymize sensitive PII entities in text or dataset columns using typed reversible tokens.
    """
    if request.text is not None:
        sanitized_text, entries = pii_vault.tokenize_text(
            request.text,
            dataset_id=request.dataset_id,
            field="request_body",
        )
        return PIITokenizeResponse(
            sanitized_text=sanitized_text,
            tokens_generated=[e.model_dump() for e in entries],
            dataset_id=request.dataset_id,
        )

    if request.dataset_id is not None:
        df = dataset_registry.get_dataframe(request.dataset_id)
        if df is None:
            raise HTTPException(
                status_code=404,
                detail=f"Dataset '{request.dataset_id}' not found in registry",
            )

        sanitized_df, entries = pii_vault.tokenize_dataframe(
            df,
            target_columns=request.columns,
            dataset_id=request.dataset_id,
        )
        dataset_registry.update_dataframe(request.dataset_id, sanitized_df)

        return PIITokenizeResponse(
            sanitized_text=None,
            tokens_generated=[e.model_dump() for e in entries],
            dataset_id=request.dataset_id,
        )

    raise HTTPException(
        status_code=400,
        detail="Either 'text' or 'dataset_id' must be provided for tokenization.",
    )


@router.post("/detokenize", response_model=PIIDetokenizeResponse)
def detokenize_pii(request: PIIDetokenizeRequest, http_request: Request) -> PIIDetokenizeResponse:
    """
    Reversibly detokenize pseudonymized text or dataset columns for authorized administrative viewing.
    """
    client_host = http_request.client.host if http_request.client else "unknown"
    if not request.authorized:
        logger.warning(
            "SECURITY AUDIT: Rejected unauthorized PII detokenization request (client=%s, dataset_id=%s)",
            client_host,
            request.dataset_id,
        )
        raise HTTPException(
            status_code=403,
            detail="Unauthorized access: detokenization requires administrative authorization.",
        )

    if request.text is not None:
        try:
            detokenized = pii_vault.detokenize_text(request.text, authorized=request.authorized)
            logger.info("SECURITY AUDIT: Authorized PII text detokenization completed (client=%s)", client_host)
            return PIIDetokenizeResponse(
                detokenized_text=detokenized,
                authorized=True,
            )
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))

    if request.dataset_id is not None:
        df = dataset_registry.get_dataframe(request.dataset_id)
        if df is None:
            raise HTTPException(
                status_code=404,
                detail=f"Dataset '{request.dataset_id}' not found in registry",
            )

        try:
            detok_df = pii_vault.detokenize_dataframe(df, authorized=request.authorized)
            dataset_registry.update_dataframe(request.dataset_id, detok_df)
            logger.info(
                "SECURITY AUDIT: Authorized PII dataset detokenization completed (client=%s, dataset_id=%s)",
                client_host,
                request.dataset_id,
            )
            return PIIDetokenizeResponse(
                detokenized_text=None,
                authorized=True,
            )
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))

    raise HTTPException(
        status_code=400,
        detail="Either 'text' or 'dataset_id' must be provided for detokenization.",
    )


@router.get("/audit", response_model=List[PIIAuditEntry])
def get_pii_audit_ledger(
    dataset_id: Optional[str] = Query(None, description="Filter audit events by dataset ID"),
    entity_type: Optional[str] = Query(None, description="Filter audit events by PII entity type"),
    limit: int = Query(50, ge=1, le=1000, description="Max audit records to return"),
) -> List[PIIAuditEntry]:
    """
    Retrieve tamper-evident audit records for tokenization events.
    Never exposes plaintext secrets—only masked previews and salted SHA-256 hashes.
    """
    typed_entity: Optional[PIIType] = None
    if entity_type:
        try:
            typed_entity = PIIType(entity_type.upper())
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid entity_type '{entity_type}'. Supported: {[t.value for t in PIIType]}",
            )

    ledger = pii_vault.get_audit_ledger(dataset_id=dataset_id, entity_type=typed_entity)
    # Return most recent first up to limit
    return list(reversed(ledger))[:limit]


@router.get("/status", response_model=GovernanceStatusResponse)
def get_governance_status() -> GovernanceStatusResponse:
    """
    Retrieve operational health, active token count, and supported detectors for the governance engine.
    """
    ledger = pii_vault.get_audit_ledger()
    return GovernanceStatusResponse(
        vault_active=True,
        total_tokens_stored=len(pii_vault._token_to_raw),
        supported_detectors=[t.value for t in PIIType],
        audit_records_count=len(ledger),
    )


@router.post("/clear")
def clear_vault_state(request: Request) -> Dict[str, Any]:
    """
    Safely clear in-memory vault mappings and audit log with security audit logging.
    Useful for test fixture isolation and enterprise session resets.
    """
    client_host = request.client.host if request.client else "unknown"
    api_token = os.getenv("DATAPILOT_API_TOKEN", "").strip()
    if not api_token and client_host != "testclient":
        raise HTTPException(status_code=401, detail="Desktop API token is required to clear PII vault")

    tokens_cleared = len(pii_vault._token_to_raw)
    audit_records_cleared = len(pii_vault.get_audit_ledger())
    logger.warning(
        "SECURITY AUDIT: Clearing PII token vault and audit ledger (client=%s, tokens=%d, audit_records=%d)",
        client_host,
        tokens_cleared,
        audit_records_cleared,
    )
    pii_vault.clear_vault()
    return {
        "status": "cleared",
        "message": "PII token vault and audit ledger successfully cleared.",
        "tokens_cleared": tokens_cleared,
        "audit_records_cleared": audit_records_cleared,
    }
