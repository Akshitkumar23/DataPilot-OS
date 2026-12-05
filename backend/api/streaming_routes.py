"""
DataPilot OS — Out-of-Core Big Data Streaming API Router.
Pillar 3 Architecture: High-throughput out-of-core profiling, selective column pushdown,
and group-by aggregations directly against disk-backed Parquet and CSV files.
Provides sub-second analytical summaries for multi-gigabyte datasets with bounded RAM footprint.
"""
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from backend.agent.permissions import workspace_registry
from backend.agent.security import is_path_contained
from backend.api.datasets import UPLOAD_DIR, _consume_source_authorization, sanitize_dataset_path
from backend.core.dataset_registry import dataset_registry
from backend.ds_engine.streaming_engine import (
    AggregateRequest,
    MemoryGuard,
    StreamingAggregator,
    StreamingDatasetProfile,
    StreamingEngine,
    StreamingRecommendation,
    SystemMemoryInfo,
)
from backend.sql_engine.duckdb_manager import sanitize_value_for_json

router = APIRouter(prefix="/api/streaming", tags=["streaming"])

# Lazily create the shared engine so low-memory or low-disk conditions disable
# streaming requests without preventing the whole backend from starting.
_engine: Optional[StreamingEngine] = None
_aggregator: Optional[StreamingAggregator] = None
_engine_lock = threading.Lock()
_memory_guard = MemoryGuard()

VALID_DATASET_EXTENSIONS = frozenset({".csv", ".tsv", ".txt", ".parquet", ".pq"})
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _get_engine() -> StreamingEngine:
    global _engine, _aggregator
    if _engine is not None:
        return _engine
    with _engine_lock:
        if _engine is None:
            try:
                _engine = StreamingEngine()
                _aggregator = StreamingAggregator(engine=_engine)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"Streaming resources unavailable: {exc}") from exc
    return _engine


def _get_aggregator() -> StreamingAggregator:
    _get_engine()
    assert _aggregator is not None
    return _aggregator


class ProfileRequest(BaseModel):
    file_path: Optional[str] = Field(default=None, description="Direct file path on disk")
    dataset_id: Optional[str] = Field(default=None, description="Registered dataset ID")
    columns: Optional[List[str]] = Field(default=None, description="Specific columns to profile")
    source_authorization: Optional[str] = Field(default=None, description="Optional one-use source authorization token")


class ProjectRequest(BaseModel):
    file_path: Optional[str] = Field(default=None, description="Direct file path on disk")
    dataset_id: Optional[str] = Field(default=None, description="Registered dataset ID")
    columns: List[str] = Field(..., description="Columns to project and scan")
    limit: Optional[int] = Field(default=50, ge=0, description="Max rows to return")
    offset: int = Field(default=0, ge=0, description="Rows to skip")
    filter_clause: Optional[str] = Field(default=None, description="Optional SQL WHERE filter predicate")
    source_authorization: Optional[str] = Field(default=None, description="Optional one-use source authorization token")


class StreamingAggregateRequest(AggregateRequest):
    source_authorization: Optional[str] = Field(default=None, description="Optional one-use source authorization token")


def _is_authorized_streaming_path(resolved_path: str) -> bool:
    """Return True if resolved_path matches a registered dataset or an authorized directory."""
    target_norm = os.path.normcase(os.path.realpath(resolved_path))
    for entry in dataset_registry.list_all():
        if entry.file_path and os.path.exists(entry.file_path):
            if os.path.normcase(os.path.realpath(entry.file_path)) == target_norm:
                return True

    candidate_roots: List[str] = [
        os.path.join(_PROJECT_ROOT, "sample_datasets"),
        os.path.join(_PROJECT_ROOT, "data"),
        os.path.join(_PROJECT_ROOT, "backend", "data"),
        UPLOAD_DIR,
    ]
    data_dir = os.getenv("DATAPILOT_DATA_DIR", "").strip()
    if data_dir:
        candidate_roots.append(data_dir)
    candidate_roots.extend(workspace_registry.get_authorized_workspaces())

    return any(
        root and os.path.isdir(root) and is_path_contained(resolved_path, root)
        for root in candidate_roots
    )


def _resolve_target_file(
    file_path: Optional[str],
    dataset_id: Optional[str],
    source_authorization: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Resolves the physical disk file path from either dataset_id (via dataset_registry)
    or an authorized tabular file_path. Fails closed on unchecked filesystem paths.
    """
    if dataset_id:
        entry = dataset_registry.get(dataset_id)
        if not entry:
            raise HTTPException(
                status_code=404,
                detail=f"Dataset with ID '{dataset_id}' not found in dataset registry"
            )
        resolved_path = entry.file_path
        dataset_name = entry.name
        if not resolved_path or not os.path.exists(resolved_path):
            raise HTTPException(
                status_code=404,
                detail=f"Dataset file does not exist on disk: '{resolved_path}'"
            )
        return resolved_path, dataset_name

    if not file_path:
        raise HTTPException(
            status_code=400,
            detail="Either 'file_path' or 'dataset_id' must be provided"
        )

    clean_path = sanitize_dataset_path(file_path)
    ext = os.path.splitext(clean_path)[1].lower()
    if ext not in VALID_DATASET_EXTENSIONS:
        raise HTTPException(
            status_code=403,
            detail=f"Unsupported or unauthorized dataset extension '{ext or '(none)'}'"
        )

    resolved_path = os.path.realpath(os.path.abspath(clean_path))
    if not os.path.isfile(resolved_path):
        raise HTTPException(
            status_code=404,
            detail=f"Dataset file does not exist on disk: '{resolved_path}'"
        )

    if source_authorization is not None:
        _consume_source_authorization(source_authorization, resolved_path)
    elif not _is_authorized_streaming_path(resolved_path):
        raise HTTPException(
            status_code=403,
            detail=(
                "Access denied: streaming requires a registered dataset_id, valid source_authorization, "
                "or a file within an authorized workspace, sample_datasets/, or data/ directory."
            ),
        )

    return resolved_path, os.path.basename(resolved_path)


@router.get("/memory-status")
@router.get("/memory")
def get_memory_status() -> Dict[str, Any]:
    """
    Returns current host physical RAM status and recommended execution mode
    ('in_memory' or 'streaming').
    """
    mem = _memory_guard.get_memory_status()
    recommended_mode = "streaming" if mem.pressure_detected else "in_memory"
    res = mem.model_dump()
    res["recommended_mode"] = recommended_mode
    return res


@router.get("/resources")
def get_streaming_resources() -> Dict[str, Any]:
    """Return enforced DuckDB RAM/spill limits and measured live spill telemetry."""
    return _get_engine().resource_telemetry()


@router.get("/recommendation")
def get_streaming_recommendation(
    file_path: Optional[str] = Query(default=None, description="Path to dataset file"),
    dataset_id: Optional[str] = Query(default=None, description="Registered dataset ID"),
    threshold_ratio: Optional[float] = Query(default=None, description="RAM threshold fraction (e.g. 0.40)"),
    source_authorization: Optional[str] = Query(default=None, description="Optional one-use source authorization token"),
) -> StreamingRecommendation:
    """
    Evaluates whether a target dataset should be ingested in-memory or streamed out-of-core.
    """
    target_path, _ = _resolve_target_file(file_path, dataset_id, source_authorization=source_authorization)
    try:
        return _memory_guard.evaluate_ingest_strategy(
            file_path_or_size=target_path,
            threshold_ratio=threshold_ratio
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/profile", response_model=StreamingDatasetProfile)
def profile_dataset(request: ProfileRequest) -> StreamingDatasetProfile:
    """
    Computes complete out-of-core statistical profile for dataset directly from disk.
    """
    target_path, _ = _resolve_target_file(
        request.file_path,
        request.dataset_id,
        source_authorization=request.source_authorization,
    )
    try:
        return _get_aggregator().compute_column_summary(
            file_path=target_path,
            columns=request.columns
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Streaming profiling failed: {e}")


@router.post("/project")
def project_columns(request: ProjectRequest) -> Dict[str, Any]:
    """
    Executes columnar projection pushdown and pagination out-of-core directly against disk file.
    """
    if not request.columns:
        raise HTTPException(status_code=400, detail="Projection requires at least one column")

    target_path, _ = _resolve_target_file(
        request.file_path,
        request.dataset_id,
        source_authorization=request.source_authorization,
    )
    try:
        engine = _get_engine()
        df = engine.stream_projection(
            file_path=target_path,
            columns=request.columns,
            limit=request.limit,
            offset=request.offset,
            filter_clause=request.filter_clause
        )
        records = df.to_dict(orient="records")
        safe_records = [
            {k: sanitize_value_for_json(v) for k, v in record.items()}
            for record in records
        ]
        return {
            "columns": list(df.columns),
            "rows": safe_records,
            "limit": request.limit,
            "offset": request.offset,
            "row_count": len(safe_records),
            "resources": engine.resource_telemetry(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Streaming projection failed: {e}")


@router.post("/aggregate")
def aggregate_dataset(request: StreamingAggregateRequest) -> Dict[str, Any]:
    """
    Executes out-of-core grouped aggregations directly in DuckDB without loading dataset into RAM.
    """
    if not request.aggregations:
        raise HTTPException(status_code=400, detail="Aggregations mapping cannot be empty")

    target_path, _ = _resolve_target_file(
        request.file_path,
        request.dataset_id,
        source_authorization=request.source_authorization,
    )
    try:
        aggregator = _get_aggregator()
        records = aggregator.compute_group_aggregations(
            file_path=target_path,
            group_by=request.group_by,
            aggregations=request.aggregations,
            filter_clause=request.filter_clause
        )
        return {
            "records": records,
            "count": len(records),
            "resources": aggregator.engine.resource_telemetry(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Streaming aggregation failed: {e}")
