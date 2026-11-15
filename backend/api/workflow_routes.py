"""
DataPilot OS — Workflow Routes: Customer Folder Auto-Reconciler API.
Pillar 6: 10x Hero Workflow REST Endpoints & Real-Time SSE Progress Streaming.

Provides endpoints for folder batch tabular reconciliation, server-sent event (SSE)
progress tracking, executive HTML audit report retrieval, and cryptographic receipt verification.
"""

import asyncio
import json
import logging
import os
import threading
import urllib.parse
from typing import Any, AsyncGenerator, Dict, Optional

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.ds_engine.execution_receipt import receipt_repo
from backend.workflows.folder_reconciler import (
    CustomerFolderReconciler,
    ExecutiveReportSynthesizer,
    FolderReconciliationResult,
    FolderScanner,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/workflows", tags=["workflows"])

# Thread-safe in-memory cache for fast retrieval of workflow results and reports
_cache_lock = threading.Lock()
_workflow_results: Dict[str, FolderReconciliationResult] = {}
_workflow_reports: Dict[str, str] = {}
_workflow_to_receipt: Dict[str, str] = {}


class ReconcileFolderRequest(BaseModel):
    """Request payload for folder tabular reconciliation."""
    model_config = ConfigDict(extra="ignore")

    folder_path: str
    recursive: bool = True
    date_column: Optional[str] = None
    id_column: Optional[str] = None
    export_format: str = "parquet"
    generate_receipt: bool = True


class ReconcileFolderResponse(BaseModel):
    """Response payload containing summary, schema alignment, drift metrics, and receipt ID."""
    model_config = ConfigDict(extra="ignore")

    workflow_id: str
    status: str
    summary: Dict[str, Any]
    schema_alignment: Dict[str, Any]
    drift_analysis: Dict[str, Any]
    receipt_id: Optional[str] = None
    report_url: str
    master_dataset_id: str


SENSITIVE_SYSTEM_PATHS = (
    "etc/passwd", "etc/shadow", "system32", "sysnative", "drivers/etc",
    "windows/win.ini", "windows/system.ini", ".ssh", ".aws"
)


def _validate_folder_path(folder_path: str, recursive: bool = True) -> None:
    """Validates folder exists, is a directory, and contains supported tabular data files."""
    if not folder_path or not folder_path.strip():
        raise HTTPException(
            status_code=400,
            detail="Folder path cannot be empty. Please provide a valid directory path."
        )

    if "\x00" in folder_path:
        raise HTTPException(
            status_code=400,
            detail="Target folder path contains invalid null byte characters."
        )

    clean_path = folder_path.strip().strip('"').strip("'")
    while "%" in clean_path:
        new_path = urllib.parse.unquote(clean_path)
        if new_path == clean_path:
            break
        clean_path = new_path

    if "\x00" in clean_path:
        raise HTTPException(
            status_code=400,
            detail="Target folder path contains invalid null byte characters."
        )

    norm_lower = os.path.normpath(clean_path).lower().replace("\\", "/")
    if any(s in norm_lower for s in SENSITIVE_SYSTEM_PATHS):
        raise HTTPException(
            status_code=400,
            detail="Access to system configuration and credential directories is strictly prohibited."
        )

    if not os.path.exists(clean_path):
        raise HTTPException(
            status_code=400,
            detail=f"Target folder does not exist: {clean_path}"
        )

    if not os.path.isdir(clean_path):
        raise HTTPException(
            status_code=400,
            detail=f"Target path is not a directory: {clean_path}"
        )

    # Check for supported tabular files
    try:
        discovered = FolderScanner.scan_directory(clean_path, recursive=recursive)
        if not discovered:
            raise HTTPException(
                status_code=400,
                detail=f"No supported data files (CSV, TSV, Excel, Parquet) found in folder: {clean_path}"
            )
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))


def _cache_workflow(result: FolderReconciliationResult) -> str:
    """Generates executive report and stores result in thread-safe memory cache."""
    report_html = ExecutiveReportSynthesizer.generate_executive_html_report(result)
    with _cache_lock:
        _workflow_results[result.workflow_id] = result
        _workflow_reports[result.workflow_id] = report_html
        if result.receipt_id:
            _workflow_to_receipt[result.workflow_id] = result.receipt_id
    return report_html


def _build_response_payload(result: FolderReconciliationResult) -> ReconcileFolderResponse:
    """Constructs the standard typed ReconcileFolderResponse from result."""
    summary = {
        "total_files": len(result.discovered_files),
        "files_ingested": len([r for r in result.ingest_results if r.status == "SUCCESS"]),
        "total_rows": result.master_row_count,
        "total_columns": result.master_column_count,
        "master_dataset_path": result.master_dataset_path,
        "execution_timestamp": result.execution_timestamp,
    }

    schema_alignment = {
        "canonical_columns": result.schema_report.canonical_columns,
        "synonym_mappings": [m.model_dump() for m in result.schema_report.synonym_mappings],
        "type_resolutions": [t.model_dump() for t in result.schema_report.type_resolutions],
        "missing_fields_by_file": result.schema_report.missing_fields_by_file,
    }

    drift_analysis = result.drift_analysis.model_dump()

    return ReconcileFolderResponse(
        workflow_id=result.workflow_id,
        status=result.status,
        summary=summary,
        schema_alignment=schema_alignment,
        drift_analysis=drift_analysis,
        receipt_id=result.receipt_id,
        report_url=f"/api/workflows/reconcile-folder/{result.workflow_id}/report",
        master_dataset_id=f"reconciled_{result.workflow_id}",
    )


@router.post("/reconcile-folder", response_model=ReconcileFolderResponse)
async def reconcile_folder(request: ReconcileFolderRequest):
    """
    Executes customer folder batch reconciliation across mixed-format files.
    Aligns column synonyms, resolves type divergences, detects sequential drift,
    emits an HMAC-signed execution receipt, and pre-renders the executive audit report.
    """
    _validate_folder_path(request.folder_path, recursive=request.recursive)

    reconciler = CustomerFolderReconciler()

    # Offload compute-heavy dataframe ingestion and consolidation to worker thread
    try:
        master_df, result = await asyncio.to_thread(
            reconciler.reconcile_folder,
            folder_path=request.folder_path,
            recursive=request.recursive,
            export_format=request.export_format,
            generate_receipt=request.generate_receipt,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as exc:
        logger.error(f"Reconciliation failed on folder '{request.folder_path}': {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Folder reconciliation failed: {str(exc)}")

    _cache_workflow(result)
    return _build_response_payload(result)


@router.post("/reconcile-folder/stream")
async def reconcile_folder_stream(request: ReconcileFolderRequest):
    """
    Executes customer folder reconciliation with live Server-Sent Events (SSE) progress streaming.
    Yields stages: DISCOVERY (10%), INGESTION (30%), SCHEMA_ALIGNMENT (55%),
    DRIFT_DETECTION (75%), RECEIPT_GENERATION (90%), and COMPLETED (100%).
    """
    _validate_folder_path(request.folder_path, recursive=request.recursive)

    async def stream_generator() -> AsyncGenerator[str, None]:
        try:
            # Stage 1: Discovery
            yield f"data: {json.dumps({'stage': 'DISCOVERY', 'progress': 10, 'message': 'Scanning folder tree and computing SHA-256 fingerprints...'})}\n\n"
            await asyncio.sleep(0.05)

            # Stage 2: Ingestion
            yield f"data: {json.dumps({'stage': 'INGESTION', 'progress': 30, 'message': 'Ingesting discovered tabular files across mixed formats...'})}\n\n"
            await asyncio.sleep(0.05)

            # Run reconciliation in thread
            reconciler = CustomerFolderReconciler()
            master_df, result = await asyncio.to_thread(
                reconciler.reconcile_folder,
                folder_path=request.folder_path,
                recursive=request.recursive,
                export_format=request.export_format,
                generate_receipt=request.generate_receipt,
            )

            # Stage 3: Schema Alignment
            yield f"data: {json.dumps({'stage': 'SCHEMA_ALIGNMENT', 'progress': 55, 'message': f'Reconciled {len(result.schema_report.synonym_mappings)} column synonyms across files.'})}\n\n"
            await asyncio.sleep(0.05)

            # Stage 4: Drift Detection
            yield f"data: {json.dumps({'stage': 'DRIFT_DETECTION', 'progress': 75, 'message': 'Evaluating sequential volume shifts and Tukey outlier fences...'})}\n\n"
            await asyncio.sleep(0.05)

            # Stage 5: Receipt Generation & Report Synthesis
            yield f"data: {json.dumps({'stage': 'RECEIPT_GENERATION', 'progress': 90, 'message': 'Signing cryptographic HMAC execution receipt and synthesizing executive report...'})}\n\n"
            _cache_workflow(result)
            await asyncio.sleep(0.05)

            # Stage 6: Completed
            response_payload = _build_response_payload(result)
            yield f"data: {json.dumps({'stage': 'COMPLETED', 'progress': 100, 'message': 'Customer folder reconciliation complete.', 'result': response_payload.model_dump()})}\n\n"

        except Exception as exc:
            logger.error(f"Streaming reconciliation error: {exc}", exc_info=True)
            yield f"data: {json.dumps({'stage': 'ERROR', 'progress': 0, 'error': str(exc)})}\n\n"

    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@router.get("/reconcile-folder/{workflow_id}/report")
async def get_reconciliation_report(workflow_id: str):
    """
    Retrieves the pre-rendered standalone executive HTML report for a reconciliation job.
    Returns Content-Type: text/html; charset=utf-8.
    """
    with _cache_lock:
        report_html = _workflow_reports.get(workflow_id)

    if not report_html:
        # Check if result is cached but report wasn't generated
        with _cache_lock:
            result = _workflow_results.get(workflow_id)
        if result:
            report_html = ExecutiveReportSynthesizer.generate_executive_html_report(result)
            with _cache_lock:
                _workflow_reports[workflow_id] = report_html

    if not report_html:
        raise HTTPException(
            status_code=404,
            detail=f"Reconciliation audit report for workflow '{workflow_id}' not found."
        )

    return Response(content=report_html, media_type="text/html; charset=utf-8")


@router.get("/reconcile-folder/{workflow_id}/receipt")
async def get_reconciliation_receipt(workflow_id: str):
    """
    Retrieves the cryptographically signed execution receipt (.receipt.json)
    associated with a reconciliation job.
    """
    receipt_id = None
    with _cache_lock:
        receipt_id = _workflow_to_receipt.get(workflow_id)
        if not receipt_id and workflow_id in _workflow_results:
            receipt_id = _workflow_results[workflow_id].receipt_id

    # If workflow_id itself is a receipt_id
    target_id = receipt_id or workflow_id

    receipt = receipt_repo.get_receipt(target_id)
    if not receipt:
        raise HTTPException(
            status_code=404,
            detail=f"Execution receipt for workflow '{workflow_id}' not found."
        )

    return receipt.model_dump()
