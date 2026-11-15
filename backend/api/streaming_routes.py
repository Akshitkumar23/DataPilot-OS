"""
DataPilot OS — Out-of-Core Big Data Streaming API Router.
Pillar 3 Architecture: High-throughput out-of-core profiling, selective column pushdown,
and group-by aggregations directly against disk-backed Parquet and CSV files.
Provides sub-second analytical summaries for multi-gigabyte datasets with bounded RAM footprint.
"""
import os
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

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

# Global shared engine & aggregator instances
_engine = StreamingEngine()
_aggregator = StreamingAggregator(engine=_engine)
_memory_guard = MemoryGuard()


class ProfileRequest(BaseModel):
    file_path: Optional[str] = Field(default=None, description="Direct file path on disk")
    dataset_id: Optional[str] = Field(default=None, description="Registered dataset ID")
    columns: Optional[List[str]] = Field(default=None, description="Specific columns to profile")


class ProjectRequest(BaseModel):
    file_path: Optional[str] = Field(default=None, description="Direct file path on disk")
    dataset_id: Optional[str] = Field(default=None, description="Registered dataset ID")
    columns: List[str] = Field(..., description="Columns to project and scan")
    limit: Optional[int] = Field(default=50, ge=0, description="Max rows to return")
    offset: int = Field(default=0, ge=0, description="Rows to skip")
    filter_clause: Optional[str] = Field(default=None, description="Optional SQL WHERE filter predicate")


def _resolve_target_file(file_path: Optional[str], dataset_id: Optional[str]) -> Tuple[str, str]:
    """
    Resolves the physical disk file path from either dataset_id (via dataset_registry)
    or direct file_path. Raises HTTPException(404) if not found or missing from disk.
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
    elif file_path:
        resolved_path = file_path
        dataset_name = os.path.basename(file_path)
    else:
        raise HTTPException(
            status_code=400,
            detail="Either 'file_path' or 'dataset_id' must be provided"
        )

    if not resolved_path or not os.path.exists(resolved_path):
        raise HTTPException(
            status_code=404,
            detail=f"Dataset file does not exist on disk: '{resolved_path}'"
        )

    return resolved_path, dataset_name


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


@router.get("/recommendation")
def get_streaming_recommendation(
    file_path: Optional[str] = Query(default=None, description="Path to dataset file"),
    dataset_id: Optional[str] = Query(default=None, description="Registered dataset ID"),
    threshold_ratio: Optional[float] = Query(default=None, description="RAM threshold fraction (e.g. 0.40)"),
) -> StreamingRecommendation:
    """
    Evaluates whether a target dataset should be ingested in-memory or streamed out-of-core.
    """
    target_path, _ = _resolve_target_file(file_path, dataset_id)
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
    target_path, _ = _resolve_target_file(request.file_path, request.dataset_id)
    try:
        return _aggregator.compute_column_summary(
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

    target_path, _ = _resolve_target_file(request.file_path, request.dataset_id)
    try:
        df = _engine.stream_projection(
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
            "row_count": len(safe_records)
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Streaming projection failed: {e}")


@router.post("/aggregate")
def aggregate_dataset(request: AggregateRequest) -> Dict[str, Any]:
    """
    Executes out-of-core grouped aggregations directly in DuckDB without loading dataset into RAM.
    """
    if not request.aggregations:
        raise HTTPException(status_code=400, detail="Aggregations mapping cannot be empty")

    target_path, _ = _resolve_target_file(request.file_path, request.dataset_id)
    try:
        records = _aggregator.compute_group_aggregations(
            file_path=target_path,
            group_by=request.group_by,
            aggregations=request.aggregations,
            filter_clause=request.filter_clause
        )
        return {
            "records": records,
            "count": len(records)
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Streaming aggregation failed: {e}")
