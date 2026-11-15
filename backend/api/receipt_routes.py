"""
DataPilot OS — Phase 8: Execution Receipts & Provenance API Router.
Endpoints:
- POST /api/receipts/verify: Cryptographically verify authenticity of an ExecutionReceipt or by receipt_id.
- GET  /api/receipts/latest: Retrieve latest executed receipt (optionally for a specific dataset).
- GET  /api/receipts/{receipt_id}: Retrieve receipt by unique UUID.
- GET  /api/receipts: Query historical execution receipts.
- POST /api/receipts/export: Export receipt as canonical .receipt.json or verified standalone HTML badge.
"""
import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from backend.ds_engine.execution_receipt import (
    ExecutionReceipt,
    ReceiptHTMLExporter,
    ReceiptRepository,
    receipt_repo,
    verify_receipt,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/receipts", tags=["receipts"])


class ReceiptVerifyRequest(BaseModel):
    receipt: Optional[Dict[str, Any]] = None
    receipt_id: Optional[str] = None


class ReceiptExportRequest(BaseModel):
    receipt_id: str
    format: str = Field(default="json", description="'json' or 'html'")


@router.post("/verify")
def verify_execution_receipt(req: ReceiptVerifyRequest) -> Dict[str, Any]:
    """
    Verifies the cryptographic integrity and HMAC signature of an ExecutionReceipt.
    Accepts either an inline receipt payload dictionary or a receipt_id to lookup from the repository.
    """
    if not req.receipt and not req.receipt_id:
        raise HTTPException(
            status_code=422,
            detail="Either 'receipt' dictionary or 'receipt_id' must be provided for verification."
        )

    receipt_obj: Optional[ExecutionReceipt] = None

    if req.receipt:
        try:
            receipt_obj = ExecutionReceipt(**req.receipt)
        except Exception as e:
            raise HTTPException(
                status_code=422,
                detail=f"Malformed receipt payload schema: {str(e)}"
            )
    elif req.receipt_id:
        receipt_obj = receipt_repo.get_receipt(req.receipt_id)
        if not receipt_obj:
            raise HTTPException(
                status_code=404,
                detail=f"Execution receipt '{req.receipt_id}' not found."
            )

    result = verify_receipt(receipt_obj)

    return {
        "valid": result.valid,
        "tampered": result.tampered,
        "receipt_id": receipt_obj.receipt_id,
        "payload_hash": receipt_obj.payload_hash,
        "signature": receipt_obj.signature,
        "checks_passed": result.checks_passed,
        "reason": result.reason,
    }


@router.get("/latest")
def get_latest_receipt(dataset_id: Optional[str] = Query(None)) -> Dict[str, Any]:
    """
    Retrieves the most recently emitted execution receipt, optionally filtered by dataset ID.
    """
    receipt = receipt_repo.get_latest(dataset_id=dataset_id)
    if not receipt:
        raise HTTPException(
            status_code=404,
            detail="No execution receipts found."
        )
    return receipt.model_dump()


@router.get("/{receipt_id}")
def get_receipt_by_id(receipt_id: str) -> Dict[str, Any]:
    """
    Retrieves a specific execution receipt by its unique ID.
    """
    receipt = receipt_repo.get_receipt(receipt_id)
    if not receipt:
        raise HTTPException(
            status_code=404,
            detail=f"Execution receipt '{receipt_id}' not found."
        )
    return receipt.model_dump()


@router.get("")
@router.get("/")
def list_receipts(
    dataset_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
) -> List[Dict[str, Any]]:
    """
    Lists recent execution receipts ordered by newest first, optionally filtered by dataset ID.
    """
    receipts = receipt_repo.list_receipts(dataset_id=dataset_id, limit=limit)
    return [r.model_dump() for r in receipts]


@router.post("/export")
def export_receipt(req: ReceiptExportRequest):
    """
    Exports an execution receipt as either a canonical .receipt.json artifact
    or a standalone offline-viewable verified HTML audit badge.
    """
    receipt = receipt_repo.get_receipt(req.receipt_id)
    if not receipt:
        raise HTTPException(
            status_code=404,
            detail=f"Execution receipt '{req.receipt_id}' not found."
        )

    fmt = req.format.lower().strip()
    if fmt == "json":
        json_data = receipt.to_receipt_json()
        return Response(
            content=json_data,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{receipt.receipt_id}.receipt.json"'
            }
        )
    elif fmt == "html":
        ver_res = verify_receipt(receipt)
        html_content = ReceiptHTMLExporter.render_badge(receipt, verified=ver_res.valid)
        return Response(
            content=html_content,
            media_type="text/html; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{receipt.receipt_id}.html"'
            }
        )
    else:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported export format '{req.format}'. Supported formats are 'json' and 'html'."
        )
