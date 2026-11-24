"""
DataPilot OS — Datasets API Router.
All dataset operations: connect, upload, profile, relationships.
Never silently joins datasets. Relationship proposals require user approval.
"""
import json
import hashlib
import logging
import os
import re
import secrets
import shutil
import threading
import time
import urllib.parse
from typing import List, Optional, Any, Dict, Tuple
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, model_validator
import pandas as pd

from backend.persistence.investigation_store import InvestigationStore, InvestigationStoreError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

# Service imports — graceful if modules not yet fully available
try:
    from backend.dataset_engine.loader import dataset_loader
    from backend.dataset_engine.profiler import DatasetProfiler
    from backend.core.dataset_registry import dataset_registry
    DATASET_ENGINE_AVAILABLE = True
    _profiler = DatasetProfiler()
except ImportError as e:
    logger.error(f"DatasetEngine import failed: {e}")
    DATASET_ENGINE_AVAILABLE = False

try:
    from backend.dataset_engine.relationships import relationship_detector
    RELATIONSHIP_ENGINE_AVAILABLE = True
except ImportError:
    RELATIONSHIP_ENGINE_AVAILABLE = False

UPLOAD_DIR = os.path.join(
    os.getenv("DATAPILOT_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "..")),
    "uploads"
)
os.makedirs(UPLOAD_DIR, exist_ok=True)

_investigation_store: Optional[InvestigationStore] = None


def _get_investigation_store() -> InvestigationStore:
    global _investigation_store
    if _investigation_store is None:
        data_dir = os.getenv("DATAPILOT_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
        _investigation_store = InvestigationStore(os.path.join(data_dir, "investigations.sqlite3"))
    return _investigation_store

SENSITIVE_SYSTEM_PATHS = (
    "etc/passwd", "etc/shadow", "system32", "sysnative", "drivers/etc",
    "windows/win.ini", "windows/system.ini", ".ssh", ".aws"
)


def sanitize_dataset_path(file_path: str) -> str:
    """Validate and sanitize dataset file path against null bytes, URL encoding, and sensitive system escapes."""
    if not file_path or not isinstance(file_path, str) or not file_path.strip():
        raise HTTPException(
            status_code=400,
            detail={
                "error": True,
                "error_code": "INVALID_PATH",
                "message": "Dataset path cannot be empty.",
                "required_action": "Provide a valid dataset path."
            }
        )

    if "\x00" in file_path:
        raise HTTPException(
            status_code=400,
            detail={
                "error": True,
                "error_code": "NULL_BYTE_DETECTED",
                "message": "Path contains null byte injection characters.",
                "required_action": "Remove null bytes from file path."
            }
        )

    clean_path = file_path.strip('"').strip("'").strip()
    if not clean_path:
        raise HTTPException(
            status_code=400,
            detail={
                "error": True,
                "error_code": "INVALID_PATH",
                "message": "Dataset path cannot be empty.",
                "required_action": "Provide a valid dataset path."
            }
        )
    while clean_path and (clean_path.startswith(('"', "'")) or clean_path.endswith(('"', "'"))):
        clean_path = clean_path.strip('"\'').strip()

    while "%" in clean_path:
        new_path = urllib.parse.unquote(clean_path)
        if new_path == clean_path:
            break
        clean_path = new_path

    while clean_path and (clean_path.startswith(('"', "'")) or clean_path.endswith(('"', "'"))):
        clean_path = clean_path.strip('"\'').strip()

    if clean_path.startswith("file:///"):
        clean_path = clean_path[8:]
    elif clean_path.startswith("file://"):
        clean_path = clean_path[7:]

    if "\x00" in clean_path:
        raise HTTPException(
            status_code=400,
            detail={
                "error": True,
                "error_code": "NULL_BYTE_DETECTED",
                "message": "Path contains decoded null byte injection characters.",
                "required_action": "Remove null bytes from file path."
            }
        )

    norm_lower = os.path.normpath(clean_path).lower().replace("\\", "/")
    if any(s in norm_lower for s in SENSITIVE_SYSTEM_PATHS):
        raise HTTPException(
            status_code=400,
            detail={
                "error": True,
                "error_code": "ACCESS_DENIED",
                "message": "Access to system configuration and credential files is strictly prohibited.",
                "required_action": "Select a valid business dataset file."
            }
        )

    return clean_path


class ConnectRequest(BaseModel):
    source_type: Optional[str] = "csv"
    file_path: str
    sheet_name: Optional[str] = None
    table_name: Optional[str] = None
    source_authorization: Optional[str] = None

    @model_validator(mode="after")
    def auto_detect_source_type(self) -> "ConnectRequest":
        if not self.source_type or not str(self.source_type).strip():
            ext = os.path.splitext(self.file_path)[1].lower().lstrip(".")
            self.source_type = ext if ext else "csv"
        return self


class SourceAuthorizationRequest(BaseModel):
    file_path: str


_source_authorizations: Dict[str, Tuple[str, float]] = {}
_source_authorizations_lock = threading.Lock()
_SOURCE_AUTHORIZATION_TTL_SECONDS = 120


def _resolve_dataset_file(file_path: str) -> str:
    """Resolve an existing dataset path or directory without reading its contents."""
    target_path = sanitize_dataset_path(file_path)
    candidates = [
        target_path,
        os.path.normpath(target_path),
        target_path.replace("/", "\\"),
        target_path.replace("\\", "/"),
        target_path.replace("\\\\", "\\"),
    ]
    candidates.extend(os.path.abspath(value) for value in tuple(candidates))
    candidates.extend(os.path.expanduser(value) for value in tuple(candidates))

    # 1. Direct file matches
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.realpath(candidate)

    # 2. Directory auto-detection: If user selected or provided a folder path, find data files inside
    valid_exts = (".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".pq", ".json", ".sqlite", ".db", ".feather", ".arrow")
    for candidate in candidates:
        if os.path.isdir(candidate):
            try:
                entries = sorted(os.listdir(candidate))
                dir_files = [
                    os.path.join(candidate, f) for f in entries
                    if os.path.isfile(os.path.join(candidate, f)) and f.lower().endswith(valid_exts)
                ]
                if dir_files:
                    return os.path.realpath(dir_files[0])
                # Scan immediate subdirectories if root of folder has no tabular files
                for root, _, files in os.walk(candidate):
                    sub_files = sorted([
                        os.path.join(root, f) for f in files
                        if f.lower().endswith(valid_exts)
                    ])
                    if sub_files:
                        return os.path.realpath(sub_files[0])
            except Exception as scan_err:
                logger.warning("Error scanning directory '%s': %s", candidate, scan_err)

    raise HTTPException(
        status_code=404,
        detail={
            "error": True,
            "error_code": "DATASET_NOT_FOUND",
            "message": f"Dataset file or data folder not found: {file_path}",
            "required_action": "Provide a valid file path or a folder containing supported data files (.csv, .xlsx, .parquet, .json, .sqlite).",
        },
    )


def issue_source_authorization(file_path: str) -> Dict[str, str]:
    """Issue a short-lived, one-use authorization for an exact canonical source path."""
    canonical = _resolve_dataset_file(file_path)
    token = secrets.token_urlsafe(32)
    with _source_authorizations_lock:
        now = time.monotonic()
        expired = [key for key, (_, deadline) in _source_authorizations.items() if deadline <= now]
        for key in expired:
            _source_authorizations.pop(key, None)
        _source_authorizations[token] = (os.path.normcase(canonical), now + _SOURCE_AUTHORIZATION_TTL_SECONDS)
    return {
        "source_authorization": token,
        "safe_display_path": os.path.basename(canonical),
        "resolved_file_path": canonical
    }


def _consume_source_authorization(token: Optional[str], canonical_path: str) -> None:
    if not token:
        raise HTTPException(
            status_code=403,
            detail={
                "error": True,
                "error_code": "SOURCE_AUTHORIZATION_REQUIRED",
                "message": "Authorize the selected local source before connecting it.",
                "required_action": "Select the file again or explicitly authorize the typed path.",
            },
        )
    with _source_authorizations_lock:
        authorization = _source_authorizations.pop(token, None)
    if authorization is None or authorization[1] <= time.monotonic():
        raise HTTPException(status_code=403, detail={"error": True, "error_code": "SOURCE_AUTHORIZATION_INVALID", "message": "Source authorization is invalid or expired."})
    if not secrets.compare_digest(authorization[0], os.path.normcase(canonical_path)):
        raise HTTPException(status_code=403, detail={"error": True, "error_code": "SOURCE_AUTHORIZATION_MISMATCH", "message": "Source authorization does not match the requested path."})


class SelectSheetRequest(BaseModel):
    sheet_name: str


class SaveAsDatasetRequest(BaseModel):
    name: str
    columns: List[str]
    rows: List[Any]
    parent_dataset_id: Optional[str] = None
    source_request_id: Optional[str] = None
    description: Optional[str] = None


class RelationshipApproveRequest(BaseModel):
    proposal_id: str


def compute_profile_summary(df: pd.DataFrame, dataset_id: str, name: str) -> Dict[str, Any]:
    """Calculate mathematically trustworthy dataset profile metrics on the active DataFrame."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    total_cells = int(row_count * col_count)

    missing_cells = int(df.isna().sum().sum())
    missing_percentage = round((missing_cells / total_cells * 100), 2) if total_cells > 0 else 0.0

    try:
        duplicate_rows = int(df.duplicated().sum())
    except Exception:
        try:
            duplicate_rows = int(df.astype(str).duplicated().sum())
        except Exception:
            duplicate_rows = 0
    duplicate_percentage = round((duplicate_rows / row_count * 100), 2) if row_count > 0 else 0.0

    columns_info = []
    mixed_type_columns = []

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        null_percentage = round((null_count / max(row_count, 1) * 100), 2) if row_count > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))
        non_null_count = row_count - null_count
        unique_percentage = round((unique_count / max(non_null_count, 1) * 100), 2) if non_null_count > 0 else 0.0

        dtype_str = str(series.dtype)
        norm_type = "STR"

        if pd.api.types.is_numeric_dtype(series):
            if pd.api.types.is_bool_dtype(series):
                norm_type = "BOOL"
            else:
                norm_type = "NUM"
        elif pd.api.types.is_datetime64_any_dtype(series):
            norm_type = "DATE"
        elif pd.api.types.is_bool_dtype(series):
            norm_type = "BOOL"
        else:
            valid_sample = series.dropna().head(50)
            if not valid_sample.empty:
                types_in_sample = set(type(x) for x in valid_sample)
                if not types_in_sample.issubset({int, float}) and len(types_in_sample) > 1:
                    mixed_type_columns.append(str(col))

                if all(isinstance(v, bool) for v in valid_sample):
                    norm_type = "BOOL"
                elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in valid_sample):
                    norm_type = "NUM"
                else:
                    try:
                        parsed = pd.to_datetime(valid_sample, errors="coerce", format="mixed")
                        if parsed.notnull().mean() >= 0.95:
                            norm_type = "DATE"
                    except Exception:
                        pass

        columns_info.append({
            "name": str(col),
            "dtype": dtype_str,
            "normalized_type": norm_type,
            "null_count": null_count,
            "null_percentage": null_percentage,
            "unique_count": unique_count,
            "unique_percentage": unique_percentage,
        })

    if mixed_type_columns:
        schema_status = {
            "status": "Warning",
            "message": f"Mixed types detected in: {', '.join(mixed_type_columns[:3])}",
            "is_valid": False,
            "mixed_columns": mixed_type_columns,
        }
    else:
        schema_status = {
            "status": "Valid",
            "message": "All columns type-consistent",
            "is_valid": True,
            "mixed_columns": [],
        }

    # Automated PII profiling via Enterprise Governance Engine
    try:
        from backend.governance.pii_sanitizer import PIIScanner, pii_vault
        pii_report = PIIScanner.scan_dataframe(df, sample_size=100)
        pii_profile = {
            "scan_status": "succeeded",
            "has_pii": any(r.is_pii_column for r in pii_report.values()),
            "pii_columns": {
                col: [t.value for t in r.detected_types]
                for col, r in pii_report.items()
                if r.is_pii_column
            },
            "column_reports": {
                col: r.model_dump()
                for col, r in pii_report.items()
                if r.is_pii_column
            },
        }
        if os.getenv("DATAPILOT_AUTO_MASK_PII", "0").lower() in ("1", "true", "yes"):
            try:
                from backend.core.dataset_registry import dataset_registry
                sanitized_df, _ = pii_vault.tokenize_dataframe(df, dataset_id=dataset_id)
                dataset_registry.update_dataframe(dataset_id, sanitized_df)
            except Exception as mask_err:
                logger.warning(f"DATAPILOT_AUTO_MASK_PII failed for dataset '{dataset_id}': {mask_err}")
    except Exception as e:
        logger.warning(f"PII scanning failed in compute_profile_summary: {e}")
        pii_profile = {
            "scan_status": "failed",
            "has_pii": None,
            "pii_columns": {},
            "column_reports": {},
            "error": "PII scan failed; source sensitivity is unknown.",
        }

    try:
        from backend.core.dataset_registry import dataset_registry
        entry = dataset_registry.get(dataset_id)
        if entry and isinstance(entry.knowledge_model, dict):
            entry.knowledge_model["pii_profile"] = pii_profile
    except Exception as exc:
        logger.warning("Could not persist PII profile for dataset '%s': %s", dataset_id, exc)

    return {
        "dataset_id": dataset_id,
        "name": name,
        "row_count": row_count,
        "column_count": col_count,
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "missing_percentage": missing_percentage,
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": duplicate_percentage,
        "schema_status": schema_status,
        "columns": columns_info,
        "pii_profile": pii_profile,
    }


EXTS = r"csv|tsv|xlsx|xls|parquet|pq|json|sqlite|db"

# 1. Quoted paths: "C:\My Path\data.csv" or 'D:\data.xlsx'
QUOTED_PATH_RE = re.compile(
    r'["\']([^"\'\r\n]+\.(?:' + EXTS + r'))["\']',
    re.IGNORECASE,
)

# 2. Windows drive absolute paths: C:\data\sales.csv, d:/files/data.parquet
WIN_DRIVE_PATH_RE = re.compile(
    r'\b[A-Za-z]:[\\/][^\s<>:"|?*\r\n]+?\.(?:' + EXTS + r')\b',
    re.IGNORECASE,
)

# 3. UNC network paths: \\server\share\data.csv
UNC_PATH_RE = re.compile(
    r'\\\\[^\s<>:"|?*\r\n]+?\.(?:' + EXTS + r')\b',
    re.IGNORECASE,
)

# 4. POSIX absolute paths: /var/data/sales.csv
POSIX_ABS_PATH_RE = re.compile(
    r'(?:^|\s)(/[^\s<>:"|?*\r\n]+?\.(?:' + EXTS + r'))\b',
    re.IGNORECASE,
)

# 5. Relative paths with folder separator: data/sales.parquet, sub\test.csv, ../../outside.csv
REL_PATH_RE = re.compile(
    r'(?<!\w)(?:(?:\.\.|\.)[\\/]|(?:[\w.-]+[\\/]))+[\w.-]+\.(?:' + EXTS + r')\b',
    re.IGNORECASE,
)

# 6. Bare dataset file name: sales.csv
BARE_FILE_RE = re.compile(
    r'\b[\w.-]+\.(?:' + EXTS + r')\b',
    re.IGNORECASE,
)


def extract_dataset_path(prompt: str) -> Optional[Tuple[str, str]]:
    """
    Extracts a local dataset path from a natural language prompt or direct path entry.
    Returns (extracted_path, remaining_query_text) or None if no path is found.
    """
    clean_p = prompt.strip() if prompt else ""
    if not clean_p:
        return None

    matched_path = None
    matched_full = None

    # Check in order of specificity
    m_quoted = QUOTED_PATH_RE.search(clean_p)
    if m_quoted:
        matched_path = m_quoted.group(1).strip()
        matched_full = m_quoted.group(0)
    else:
        m_win = WIN_DRIVE_PATH_RE.search(clean_p)
        if m_win:
            matched_path = m_win.group(0).strip()
            matched_full = m_win.group(0)
        else:
            m_unc = UNC_PATH_RE.search(clean_p)
            if m_unc:
                matched_path = m_unc.group(0).strip()
                matched_full = m_unc.group(0)
            else:
                m_posix = POSIX_ABS_PATH_RE.search(clean_p)
                if m_posix:
                    matched_path = m_posix.group(1).strip()
                    matched_full = m_posix.group(1)
                else:
                    m_rel = REL_PATH_RE.search(clean_p)
                    if m_rel:
                        matched_path = m_rel.group(0).strip()
                        matched_full = m_rel.group(0)
                    else:
                        m_bare = BARE_FILE_RE.search(clean_p)
                        if m_bare:
                            matched_path = m_bare.group(0).strip()
                            matched_full = m_bare.group(0)

    if not matched_path:
        return None

    # Remove matched path from prompt to get remaining natural language query
    rem = clean_p.replace(matched_full, "", 1).strip(" :,-")
    return matched_path, rem


def connect_local_dataset(
    file_path: str,
    sheet_name: Optional[str] = None,
    table_name: Optional[str] = None,
    *,
    source_authorization: Optional[str] = None,
    require_authorization: bool = False,
) -> Tuple[Any, pd.DataFrame, Dict[str, Any]]:
    """
    Connect a dataset by file path in-place (source-native zero-copy).
    Runs full profiling without copying to uploads/.
    Returns (entry: DatasetEntry, df: pd.DataFrame, response_dict: Dict[str, Any]).
    Raises HTTPException on not found or invalid dataset.
    """
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail={
                "error": True,
                "error_code": "DATASET_ENGINE_UNAVAILABLE",
                "message": "Dataset engine not loaded.",
                "required_action": "Check backend/dataset_engine/ modules for import errors."
            }
        )

    target_path = _resolve_dataset_file(file_path)
    if require_authorization:
        _consume_source_authorization(source_authorization, target_path)

    try:
        df, load_result = dataset_loader.load(
            target_path,
            sheet_name=sheet_name,
            table_name=table_name
        )
    except Exception as load_err:
        raise HTTPException(
            status_code=400,
            detail={
                "error": True,
                "error_code": "DATASET_INVALID",
                "message": f"Failed to load dataset: {str(load_err)}",
                "required_action": "Check the file format and path."
            }
        )

    if not load_result.success or df is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": True,
                "error_code": "DATASET_INVALID",
                "message": load_result.error or "Failed to load dataset.",
                "required_action": "Check the file format and try again."
            }
        )

    import uuid
    dataset_id = f"ds_{uuid.uuid4().hex[:8]}"
    name = os.path.basename(target_path or file_path)

    try:
        knowledge = _profiler.profile(
            df=df,
            dataset_id=dataset_id,
            name=name,
            file_path=target_path,
            format=load_result.format.value,
            file_hash=load_result.file_hash
        )
    except Exception as prof_err:
        logger.error(f"Dataset profiling failed: {prof_err}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={
                "error": True,
                "error_code": "DATASET_PROFILE_ERROR",
                "message": f"Profiling failed: {str(prof_err)}",
                "required_action": "Inspect dataset for unusual datatypes or corruption."
            }
        )

    from backend.core.dataset_registry import DatasetEntry
    is_native = not os.path.abspath(target_path).startswith(os.path.abspath(UPLOAD_DIR))
    storage_type = "source_native" if is_native else "managed_upload"

    entry = DatasetEntry(
        dataset_id=dataset_id,
        name=name,
        file_path=target_path,
        format=load_result.format.value,
        row_count=load_result.row_count,
        column_count=load_result.column_count,
        knowledge_model=knowledge.model_dump(),
        loaded_at=knowledge.created_at,
        file_hash=load_result.file_hash,
        initial_df_hash=DatasetProfiler.compute_hash(df),
        is_mutated=False,
        source_file_mtime=os.path.getmtime(target_path) if os.path.isfile(target_path) else None,
        source_file_size=os.path.getsize(target_path) if os.path.isfile(target_path) else None,
        sheet_name=load_result.sheet_name,
        available_sheets=load_result.available_sheets,
        is_source_native=is_native,
        source_storage=storage_type
    )

    res = knowledge.model_dump()
    try:
        store = _get_investigation_store()
        source_fingerprint = load_result.file_hash or hashlib.sha256(
            os.path.normcase(os.path.abspath(target_path)).encode("utf-8")
        ).hexdigest()
        source_identity = hashlib.sha256(
            f"{os.path.normcase(os.path.realpath(target_path))}:{source_fingerprint}".encode("utf-8")
        ).hexdigest()
        investigation_id = store.create_investigation(
            {
                "goal": "Connect a local dataset source-native",
                "source_path": os.path.abspath(target_path),
                "dataset_id": dataset_id,
            },
            investigation_id=f"inv_source_{dataset_id}",
            idempotency_key=f"source:{source_identity}",
            status="source_connected",
        )
        grant_id = store.record_grant(
            investigation_id,
            "read",
            os.path.abspath(target_path),
            fingerprint=source_fingerprint,
            metadata={"dataset_id": dataset_id, "source_storage": storage_type},
            idempotency_key=f"source-grant:{source_identity}",
        )
        res["investigation_id"] = investigation_id
        res["source_grant_id"] = grant_id
    except InvestigationStoreError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": True,
                "error_code": "INVESTIGATION_STORE_UNAVAILABLE",
                "message": str(exc),
                "required_action": "Restore durable task storage before connecting the dataset.",
            },
        ) from exc

    previous_active = dataset_registry.get_active()
    try:
        dataset_registry.register(dataset_id, entry)
        dataset_registry._dataframes_cache[dataset_id] = df
        dataset_registry.set_active(dataset_id)

        prof_sum = compute_profile_summary(df, dataset_id, name)
        prof_sum["is_source_native"] = is_native
        prof_sum["source_storage"] = storage_type
        prof_sum["sheet_name"] = load_result.sheet_name
        prof_sum["available_sheets"] = load_result.available_sheets
        prof_sum["safe_display_path"] = entry.get_safe_path()

        res["profile_summary"] = prof_sum
        res["is_source_native"] = is_native
        res["source_storage"] = storage_type
        res["sheet_name"] = load_result.sheet_name
        res["available_sheets"] = load_result.available_sheets
        res["safe_display_path"] = entry.get_safe_path()
        res["source_descriptor"] = entry.get_source_descriptor()
    except Exception:
        dataset_registry.remove(dataset_id)
        if previous_active is not None:
            dataset_registry.set_active(previous_active.dataset_id)
        raise

    return entry, df, res


@router.post("/connect")
def connect_dataset(request: ConnectRequest):
    """Connect a dataset by file path. Runs full profiling. No silent data modification."""
    try:
        entry, df, res = connect_local_dataset(
            request.file_path,
            sheet_name=request.sheet_name,
            table_name=request.table_name,
            source_authorization=request.source_authorization,
            require_authorization=True,
        )
        return res
    except HTTPException as e:
        return JSONResponse(status_code=e.status_code, content=e.detail)


@router.post("/authorize-source")
def authorize_source(request: SourceAuthorizationRequest):
    """Create an explicit, one-use authorization before a local source is read."""
    return issue_source_authorization(request.file_path)


@router.get("/excel-sheets")
def get_excel_sheets(file_path: str = Query(...)):
    """Discovers all worksheet names in an Excel workbook (.xlsx or .xls) without full dataset loading."""
    target_path = sanitize_dataset_path(file_path)
    if not os.path.exists(target_path):
        candidates = [
            os.path.join(os.getcwd(), target_path),
            os.path.abspath(target_path)
        ]
        found = False
        for c in candidates:
            if os.path.exists(c):
                target_path = c
                found = True
                break
        if not found:
            raise HTTPException(status_code=404, detail=f"File not found: {file_path}")

    sheets = dataset_loader.get_excel_sheets(target_path)
    return {
        "file_path": target_path,
        "sheets": sheets,
        "sheet_count": len(sheets)
    }


@router.post("/{dataset_id}/select-sheet")
def select_excel_sheet(dataset_id: str, req: SelectSheetRequest):
    """Switches active worksheet for an existing registered Excel dataset.
    Loads from original source file without copying to uploads.
    """
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Dataset engine not available")

    entry = dataset_registry.get(dataset_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")

    ext = os.path.splitext(entry.file_path)[1].lower()
    if ext not in [".xlsx", ".xls"]:
        raise HTTPException(status_code=400, detail="Worksheet selection is only supported for Excel workbooks (.xlsx, .xls)")

    df, load_result = dataset_loader.load(entry.file_path, sheet_name=req.sheet_name)
    if not load_result.success or df is None:
        raise HTTPException(status_code=400, detail=load_result.error or f"Failed to load sheet '{req.sheet_name}'")

    knowledge = _profiler.profile(
        df=df,
        dataset_id=dataset_id,
        name=entry.name,
        file_path=entry.file_path,
        format=entry.format,
        file_hash=entry.file_hash
    )

    entry.sheet_name = load_result.sheet_name
    entry.available_sheets = load_result.available_sheets
    entry.row_count = load_result.row_count
    entry.column_count = load_result.column_count
    entry.knowledge_model = knowledge.model_dump()
    entry.initial_df_hash = DatasetProfiler.compute_hash(df)
    entry.is_mutated = False

    dataset_registry.register(dataset_id, entry)
    dataset_registry.update_dataframe(dataset_id, df)
    entry.is_mutated = False

    prof_sum = compute_profile_summary(df, dataset_id, entry.name)
    prof_sum["is_source_native"] = entry.is_source_native
    prof_sum["source_storage"] = entry.source_storage
    prof_sum["sheet_name"] = entry.sheet_name
    prof_sum["available_sheets"] = entry.available_sheets
    prof_sum["safe_display_path"] = entry.get_safe_path()

    res = knowledge.model_dump()
    res["profile_summary"] = prof_sum
    res["source_descriptor"] = entry.get_source_descriptor()
    res["is_source_native"] = entry.is_source_native
    res["source_storage"] = entry.source_storage
    res["sheet_name"] = entry.sheet_name
    res["available_sheets"] = entry.available_sheets
    res["safe_display_path"] = entry.get_safe_path()
    return res


@router.post("/{dataset_id}/refresh")
def refresh_dataset(dataset_id: str):
    """Refreshes the dataset from its original source file on disk.
    Resets drift status and recomputes profile and catalog metadata.
    """
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Dataset engine not available")

    entry = dataset_registry.get(dataset_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")

    if not os.path.exists(entry.file_path):
        raise HTTPException(status_code=404, detail=f"Original source file not found on disk: {entry.file_path}")

    df, load_result = dataset_loader.load(entry.file_path, sheet_name=entry.sheet_name)
    if not load_result.success or df is None:
        raise HTTPException(status_code=400, detail=load_result.error or "Failed to refresh dataset from disk")

    knowledge = _profiler.profile(
        df=df,
        dataset_id=dataset_id,
        name=entry.name,
        file_path=entry.file_path,
        format=entry.format,
        file_hash=load_result.file_hash
    )

    entry.row_count = load_result.row_count
    entry.column_count = load_result.column_count
    entry.file_hash = load_result.file_hash
    entry.source_file_mtime = os.path.getmtime(entry.file_path)
    entry.source_file_size = os.path.getsize(entry.file_path)
    entry.knowledge_model = knowledge.model_dump()
    entry.initial_df_hash = DatasetProfiler.compute_hash(df)
    entry.is_mutated = False
    entry.drift_detected = False
    entry.drift_reason = None
    if load_result.available_sheets:
        entry.available_sheets = load_result.available_sheets

    dataset_registry.register(dataset_id, entry)
    dataset_registry.update_dataframe(dataset_id, df)
    entry.is_mutated = False

    prof_sum = compute_profile_summary(df, dataset_id, entry.name)
    prof_sum["is_source_native"] = entry.is_source_native
    prof_sum["source_storage"] = entry.source_storage
    prof_sum["sheet_name"] = entry.sheet_name
    prof_sum["available_sheets"] = entry.available_sheets
    prof_sum["safe_display_path"] = entry.get_safe_path()

    res = knowledge.model_dump()
    res["profile_summary"] = prof_sum
    res["source_descriptor"] = entry.get_source_descriptor()
    res["is_source_native"] = entry.is_source_native
    res["source_storage"] = entry.source_storage
    res["sheet_name"] = entry.sheet_name
    res["available_sheets"] = entry.available_sheets
    res["safe_display_path"] = entry.get_safe_path()
    return res


@router.get("/{dataset_id}/drift-status")
def get_drift_status(dataset_id: str):
    """Inspects current source file state on disk and returns drift metadata."""
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Dataset engine not available")

    entry = dataset_registry.get(dataset_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")

    entry.check_drift()
    curr_mtime = os.path.getmtime(entry.file_path) if os.path.exists(entry.file_path) else None
    curr_size = os.path.getsize(entry.file_path) if os.path.exists(entry.file_path) else None

    return {
        "dataset_id": dataset_id,
        "is_source_native": entry.is_source_native,
        "source_storage": entry.source_storage,
        "source_file_path": entry.file_path,
        "safe_display_path": entry.get_safe_path(),
        "drift_detected": entry.drift_detected,
        "drift_reason": entry.drift_reason,
        "is_mutated": entry.is_mutated,
        "recorded_file_mtime": entry.source_file_mtime,
        "current_file_mtime": curr_mtime,
        "recorded_file_size": entry.source_file_size,
        "current_file_size": curr_size,
        "recorded_file_hash": entry.file_hash,
        "sheet_name": entry.sheet_name,
        "available_sheets": entry.available_sheets,
        "source_descriptor": entry.get_source_descriptor()
    }


@router.post("/upload")
def upload_dataset(file: UploadFile = File(...)):
    """Upload a dataset file then connect and profile it."""
    import uuid
    safe_filename = os.path.basename(file.filename or f"dataset_{uuid.uuid4().hex[:6]}.csv")
    dest_path = os.path.join(UPLOAD_DIR, safe_filename)
    try:
        with open(dest_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        return JSONResponse(status_code=500, content={
            "error": True, "error_code": "DATASET_INVALID",
            "message": f"File upload failed: {e}",
            "required_action": "Try uploading again."
        })

    ext = os.path.splitext(safe_filename)[1].lower().lstrip(".") or "csv"
    req = ConnectRequest(source_type=ext, file_path=dest_path)
    return connect_dataset(req)


@router.get("")
@router.get("/")
def list_datasets():
    """List all currently connected datasets."""
    if not DATASET_ENGINE_AVAILABLE:
        return []
    entries = dataset_registry.list_all()
    active_id = dataset_registry.get_active().dataset_id if dataset_registry.get_active() else None
    return [
        {
            "dataset_id": e.dataset_id,
            "name": e.name,
            "format": e.format,
            "row_count": e.row_count,
            "column_count": e.column_count,
            "loaded_at": e.loaded_at,
            "is_active": (e.dataset_id == active_id),
            "is_source_native": e.is_source_native,
            "source_storage": e.source_storage,
            "sheet_name": e.sheet_name,
            "available_sheets": e.available_sheets,
            "drift_detected": e.drift_detected,
            "safe_display_path": e.get_safe_path(),
            "source_descriptor": e.get_source_descriptor()
        }
        for e in entries
    ]


@router.get("/data")
def get_active_dataset_data(
    limit: int = Query(default=100, ge=1, le=10_000),
    dataset_id: Optional[str] = None,
):
    """Return a bounded, JSON-safe preview of the selected or active dataset.

    This is the canonical replacement for the retired ``/api/dataset/data``
    endpoint.  The endpoint never guesses a dataset: it uses an explicitly
    supplied id, or the registry's explicitly active dataset.
    """
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Dataset engine not available")

    entry = dataset_registry.get(dataset_id) if dataset_id else dataset_registry.get_active()
    if entry is None:
        raise HTTPException(status_code=404, detail="No active dataset. Connect and activate a dataset first.")

    df = dataset_registry.get_dataframe(entry.dataset_id)
    if df is None:
        raise HTTPException(status_code=500, detail=f"Dataset '{entry.dataset_id}' could not be loaded")

    # Pandas' JSON encoder gives the renderer JSON-safe nulls, timestamps and
    # numeric scalars without leaking NumPy objects across the API boundary.
    rows = json.loads(df.head(limit).to_json(orient="records", date_format="iso"))
    profile_summary = compute_profile_summary(df, entry.dataset_id, entry.name)
    profile_summary["is_source_native"] = entry.is_source_native
    profile_summary["source_storage"] = entry.source_storage
    profile_summary["sheet_name"] = entry.sheet_name
    profile_summary["available_sheets"] = entry.available_sheets
    profile_summary["safe_display_path"] = entry.get_safe_path()

    return {
        "dataset_id": entry.dataset_id,
        "rows": rows,
        "columns": list(df.columns),
        "row_count": int(len(df)),
        "returned_rows": len(rows),
        "profile": profile_summary,
        "source_descriptor": entry.get_source_descriptor(),
        "is_source_native": entry.is_source_native,
        "source_storage": entry.source_storage,
        "sheet_name": entry.sheet_name,
        "available_sheets": entry.available_sheets
    }


@router.get("/profile")
def get_active_dataset_profile(dataset_id: Optional[str] = None):
    """Return the real-time, mathematically computed data profile for the selected or active dataset."""
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Dataset engine not available")

    entry = dataset_registry.get(dataset_id) if dataset_id else dataset_registry.get_active()
    if entry is None:
        raise HTTPException(status_code=404, detail="No active dataset. Connect and activate a dataset first.")

    df = dataset_registry.get_dataframe(entry.dataset_id)
    if df is None:
        raise HTTPException(status_code=500, detail=f"Dataset '{entry.dataset_id}' could not be loaded")

    return compute_profile_summary(df, entry.dataset_id, entry.name)


@router.get("/{dataset_id}")
async def get_dataset(dataset_id: str):
    """Get full DatasetKnowledgeModel for a specific dataset."""
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Dataset engine not available")
    entry = dataset_registry.get(dataset_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")
    return entry.knowledge_model


@router.get("/{dataset_id}/profile")
async def get_dataset_profile(dataset_id: str):
    """Get the calculated data profile for a specific dataset."""
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Dataset engine not available")
    entry = dataset_registry.get(dataset_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")
    df = dataset_registry.get_dataframe(dataset_id)
    if df is not None:
        return compute_profile_summary(df, entry.dataset_id, entry.name)
    return entry.knowledge_model


@router.get("/{dataset_id}/relationships")
async def get_relationships(dataset_id: str):
    """Detect relationships between connected datasets. Returns proposals only — never auto-joins."""
    if not RELATIONSHIP_ENGINE_AVAILABLE:
        return []
    all_entries = dataset_registry.list_all()
    if len(all_entries) < 2:
        return []

    dfs = {}
    profiles = {}
    for entry in all_entries:
        df = dataset_registry.get_dataframe(entry.dataset_id)
        if df is not None:
            dfs[entry.dataset_id] = df
            profiles[entry.dataset_id] = entry.knowledge_model

    proposals = relationship_detector.detect(dfs, profiles)
    return [p.model_dump() for p in proposals]


@router.post("/{dataset_id}/relationships/{proposal_id}/approve")
async def approve_relationship(dataset_id: str, proposal_id: str):
    """User-initiated approval of a dataset relationship proposal."""
    return {"status": "approved", "proposal_id": proposal_id, "requires_user_confirmation": True}


@router.post("/{dataset_id}/activate")
async def activate_dataset(dataset_id: str):
    """Set a dataset as the active dataset for new queries."""
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Dataset engine not available")
    success = dataset_registry.set_active(dataset_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")
    return {"status": "activated", "dataset_id": dataset_id}


@router.delete("/{dataset_id}")
async def disconnect_dataset(dataset_id: str):
    """Disconnect and remove a dataset from the registry."""
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Dataset engine not available")
    dataset_registry.remove(dataset_id)
    return {"status": "disconnected", "dataset_id": dataset_id}


@router.post("/save-result")
def save_result_as_dataset(req: SaveAsDatasetRequest):
    """Save an analytical result table as a first-class registered dataset.
    
    Generates new dataset ID, calculates fingerprint, and records provenance parent.
    Never mutates or overwrites the source dataset.
    """
    if not DATASET_ENGINE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Dataset engine not available")
    
    if not req.columns or not req.rows:
        raise HTTPException(status_code=400, detail="Result table must contain non-empty columns and rows")
    
    import uuid
    # Construct DataFrame safely from records dicts or lists
    if len(req.rows) > 0 and isinstance(req.rows[0], dict):
        df = pd.DataFrame(req.rows)
        # Re-index to enforce column order
        cols_present = [c for c in req.columns if c in df.columns]
        df = df[cols_present]
    else:
        df = pd.DataFrame(req.rows, columns=req.columns)

    safe_name = "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in req.name).strip()
    if not safe_name.endswith(".csv"):
        safe_name = f"{safe_name}.csv"
    
    dataset_id = f"ds_{uuid.uuid4().hex[:8]}"
    dest_path = os.path.join(UPLOAD_DIR, f"{dataset_id}_{safe_name}")
    df.to_csv(dest_path, index=False)
    
    file_size = os.path.getsize(dest_path)
    import hashlib
    with open(dest_path, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    try:
        knowledge = _profiler.profile(
            df=df,
            dataset_id=dataset_id,
            name=safe_name,
            file_path=dest_path,
            format="csv",
            file_hash=file_hash
        )
    except Exception as prof_err:
        logger.error(f"Dataset profiling failed for saved result: {prof_err}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Profiling failed: {str(prof_err)}")

    from backend.core.dataset_registry import DatasetEntry
    entry = DatasetEntry(
        dataset_id=dataset_id,
        name=safe_name,
        file_path=dest_path,
        format="csv",
        row_count=len(df),
        column_count=len(df.columns),
        knowledge_model=knowledge.model_dump(),
        loaded_at=knowledge.created_at,
        file_hash=file_hash,
        is_source_native=False,
        source_storage="managed_upload"
    )
    dataset_registry.register(dataset_id, entry)
    dataset_registry.register(dataset_id, df)

    # Record provenance parent event if governance engine is active
    try:
        from backend.persistence.provenance_store import provenance_store
        provenance_store.record_event(
            dataset_id=dataset_id,
            dataset_name=safe_name,
            operation="save_result_as_dataset",
            capability="datasets",
            affected_columns=list(df.columns),
            parameters={
                "parent_dataset_id": req.parent_dataset_id,
                "source_request_id": req.source_request_id,
                "rows": len(df),
                "columns": list(df.columns),
                "file_hash": file_hash,
            },
            df_before=None,
            df_after=df,
            status="SUCCESS",
            code="",
            finding=f"Promoted query result to persistent dataset '{safe_name}' ({len(df):,} rows).",
            result_summary={"rows": len(df), "columns": list(df.columns), "file_hash": file_hash}
        )
    except Exception as prov_err:
        logger.warning(f"Failed to record result dataset provenance: {prov_err}")

    prof_sum = compute_profile_summary(df, dataset_id, safe_name)
    prof_sum["is_source_native"] = False
    prof_sum["source_storage"] = "promoted_result"
    return {
        "status": "SUCCEEDED",
        "dataset_id": dataset_id,
        "name": safe_name,
        "row_count": len(df),
        "column_count": len(df.columns),
        "file_hash": file_hash,
        "parent_dataset_id": req.parent_dataset_id,
        "is_source_native": False,
        "source_storage": "promoted_result",
        "profile_summary": prof_sum
    }

