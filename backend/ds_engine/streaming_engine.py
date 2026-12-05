"""
DataPilot OS — Out-of-Core Big Data Engine & Memory Guard.
Pillar 3 Architecture: Eliminates single-RAM chokepoints (MemoryError) on large datasets (5GB–50GB).
Features:
- Dynamic platform-aware physical RAM inspection with zero-dependency ctypes/sysconf fallbacks.
- Intelligent IngestStrategy evaluation against a 40% RAM threshold.
- DuckDB zero-copy Parquet and CSV query execution directly against disk files.
- Columnar projection pushdown with SQL-injection proof sanitization.
- Memory-bounded chunk stream iterator yielding batched Pandas DataFrames.
- High-performance CSV-to-Parquet conversion with Snappy compression and custom row group sizing.
"""
import ctypes
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Union

import duckdb
import pandas as pd
from pydantic import BaseModel, Field

from backend.sql_engine.duckdb_manager import sanitize_value_for_json

# Try importing psutil if installed; otherwise MemoryGuard uses platform native fallbacks
try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    psutil = None
    _HAS_PSUTIL = False


_MIB = 1024 * 1024


class StreamingResourceError(RuntimeError):
    """A source-native query could not run inside its declared resource budget."""


def _parse_byte_limit(value: Optional[str], *, default: int) -> int:
    """Parse DuckDB-style byte limits without accepting ambiguous or negative values."""
    if value is None or not str(value).strip():
        return int(default)
    clean = str(value).strip().upper().replace(" ", "")
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(B|KB|KIB|MB|MIB|GB|GIB)?", clean)
    if not match:
        raise ValueError(f"Invalid byte limit: {value!r}")
    amount = float(match.group(1))
    unit = match.group(2) or "B"
    factors = {
        "B": 1,
        "KB": 1000,
        "KIB": 1024,
        "MB": 1000 ** 2,
        "MIB": 1024 ** 2,
        "GB": 1000 ** 3,
        "GIB": 1024 ** 3,
    }
    result = int(amount * factors[unit])
    if result <= 0:
        raise ValueError("Resource limits must be greater than zero")
    return result


@dataclass(frozen=True)
class DuckDBResourceBudget:
    """Resolved, enforceable resource settings for one streaming engine."""

    memory_limit_bytes: int
    available_memory_bytes: int
    memory_reserve_bytes: int
    spill_quota_bytes: int
    spill_free_bytes_at_start: int
    thread_count: int
    timeout_seconds: float

    def public_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==============================================================================
# Pydantic Domain Models
# ==============================================================================

class IngestStrategy(str, Enum):
    """Authoritative dataset ingestion and query strategy."""
    IN_MEMORY = "IN_MEMORY"
    STREAMING_PARQUET = "STREAMING_PARQUET"
    STREAMING_CSV = "STREAMING_CSV"
    CHUNKED_ITERATOR = "CHUNKED_ITERATOR"


class SystemMemoryInfo(BaseModel):
    """Snapshot of host system RAM metrics and memory pressure status."""
    total_bytes: int = Field(..., description="Total physical RAM in bytes")
    available_bytes: int = Field(..., description="Available physical RAM in bytes")
    used_bytes: int = Field(..., description="Used physical RAM in bytes")
    percent_used: float = Field(..., description="Percentage of physical RAM currently utilized (0-100)")
    pressure_detected: bool = Field(..., description="True if RAM utilization exceeds pressure threshold or reserve limit")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO8601 timestamp of memory reading"
    )


class StreamingRecommendation(BaseModel):
    """Engine decision record for loading or streaming a dataset."""
    strategy: IngestStrategy = Field(..., description="Recommended ingestion strategy")
    file_path: str = Field(..., description="Path or identifier of target dataset")
    file_size_bytes: int = Field(..., description="File size on disk in bytes")
    estimated_in_memory_bytes: int = Field(..., description="Decompressed in-memory size estimate")
    available_ram_bytes: int = Field(..., description="Available host RAM when evaluated")
    threshold_ratio: float = Field(..., description="Configured RAM fraction threshold (e.g. 0.40)")
    reason: str = Field(..., description="Human-readable rationale for chosen strategy")


class ProjectionSpec(BaseModel):
    """Specification for selective column projection and pagination pushdown."""
    columns: List[str] = Field(..., description="Requested column names to scan from disk")
    limit: Optional[int] = Field(default=None, ge=0, description="Maximum number of rows to return")
    offset: int = Field(default=0, ge=0, description="Number of rows to skip")
    filter_clause: Optional[str] = Field(default=None, description="Optional SQL predicate expression")


class StreamingColumnSummary(BaseModel):
    """Out-of-core statistical profile for a single dataset column."""
    name: str = Field(..., description="Column name")
    data_type: str = Field(..., description="DuckDB logical type")
    total_count: int = Field(..., description="Total row count")
    null_count: int = Field(..., description="Number of null values")
    null_percentage: float = Field(..., description="Percentage of null values (0-100)")
    distinct_count: Optional[int] = Field(default=None, description="Number of distinct non-null values")
    mean: Optional[float] = Field(default=None, description="Arithmetic mean for numeric columns")
    stddev: Optional[float] = Field(default=None, description="Bessel-corrected sample standard deviation (ddof=1)")
    variance: Optional[float] = Field(default=None, description="Bessel-corrected sample variance (ddof=1)")
    min: Optional[Any] = Field(default=None, description="Minimum value")
    max: Optional[Any] = Field(default=None, description="Maximum value")
    q25: Optional[float] = Field(default=None, description="25th percentile (first quartile)")
    q50: Optional[float] = Field(default=None, description="50th percentile (median)")
    q75: Optional[float] = Field(default=None, description="75th percentile (third quartile)")
    iqr: Optional[float] = Field(default=None, description="Interquartile range (q75 - q25)")
    top_frequencies: Optional[List[Dict[str, Any]]] = Field(default=None, description="Top most frequent categories and counts")


class StreamingDatasetProfile(BaseModel):
    """Complete out-of-core dataset profile computed with bounded memory."""
    file_path: str = Field(..., description="Dataset file path")
    dataset_name: str = Field(..., description="Dataset display name")
    row_count: int = Field(..., description="Total rows in dataset")
    column_count: int = Field(..., description="Total columns in dataset")
    columns_summary: List[StreamingColumnSummary] = Field(..., description="Per-column summary statistics")
    disk_size_bytes: int = Field(..., description="File size on disk in bytes")
    estimated_ram_bytes: int = Field(..., description="Decompressed in-memory size estimate in bytes")
    execution_time_ms: float = Field(..., description="Profiling query execution time in milliseconds")


class AggregateRequest(BaseModel):
    """Request payload for out-of-core grouped aggregations."""
    file_path: Optional[str] = Field(default=None, description="Target dataset file path")
    dataset_id: Optional[str] = Field(default=None, description="Target dataset ID from registry")
    group_by: Optional[List[str]] = Field(default=None, description="Grouping column names")
    aggregations: Dict[str, List[str]] = Field(..., description="Mapping of column name to list of aggregation functions")
    filter_clause: Optional[str] = Field(default=None, description="Optional SQL predicate expression")


# ==============================================================================
# Windows CTypes Memory Structure
# ==============================================================================

if sys.platform == "win32":
    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]


# ==============================================================================
# Dynamic Memory Guard & Strategy Decision Engine
# ==============================================================================

class MemoryGuard:
    """
    Monitors host system physical RAM and recommends memory-safe execution strategies.
    Features robust native fallbacks (Windows ctypes, Linux /proc/meminfo) so it never
    crashes even in minimal environments without psutil.
    """

    def __init__(
        self,
        pressure_percent_threshold: float = 85.0,
        min_reserve_bytes: int = 1024 * 1024 * 1024  # 1 GB minimum safety reserve
    ):
        self.pressure_percent_threshold = pressure_percent_threshold
        self.min_reserve_bytes = min_reserve_bytes

    def get_memory_status(self) -> SystemMemoryInfo:
        """
        Dynamically queries host physical memory metrics.
        Returns SystemMemoryInfo with pressure flags.
        """
        total_bytes = 0
        available_bytes = 0

        # Method 1: psutil if installed
        if _HAS_PSUTIL and psutil is not None:
            try:
                vm = psutil.virtual_memory()
                total_bytes = int(vm.total)
                available_bytes = int(vm.available)
            except Exception:
                total_bytes = 0
                available_bytes = 0

        # Method 2: Windows ctypes GlobalMemoryStatusEx
        if total_bytes <= 0 and sys.platform == "win32":
            try:
                stat = _MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    total_bytes = int(stat.ullTotalPhys)
                    available_bytes = int(stat.ullAvailPhys)
            except Exception:
                total_bytes = 0
                available_bytes = 0

        # Method 3: Linux /proc/meminfo or POSIX sysconf
        if total_bytes <= 0 and os.name == "posix":
            try:
                if os.path.exists("/proc/meminfo"):
                    meminfo = {}
                    with open("/proc/meminfo", "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.split(":")
                            if len(parts) == 2:
                                key = parts[0].strip()
                                val_str = parts[1].strip().split()[0]
                                meminfo[key] = int(val_str) * 1024  # kB to bytes
                    total_bytes = meminfo.get("MemTotal", 0)
                    available_bytes = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
                else:
                    page_size = os.sysconf("SC_PAGE_SIZE")
                    total_pages = os.sysconf("SC_PHYS_PAGES")
                    avail_pages = os.sysconf("SC_AVPHYS_PAGES") if hasattr(os, "sysconf_names") and "SC_AVPHYS_PAGES" in os.sysconf_names else total_pages // 2
                    total_bytes = page_size * total_pages
                    available_bytes = page_size * avail_pages
            except Exception:
                total_bytes = 0
                available_bytes = 0

        # Method 4: Safe environment fallback
        if total_bytes <= 0:
            total_bytes = 8 * 1024 * 1024 * 1024  # 8 GB fallback
            available_bytes = 4 * 1024 * 1024 * 1024  # 4 GB fallback

        used_bytes = max(0, total_bytes - available_bytes)
        percent_used = round((used_bytes / total_bytes) * 100.0, 2) if total_bytes > 0 else 0.0

        pressure_detected = bool(
            (percent_used >= self.pressure_percent_threshold) or
            (available_bytes < self.min_reserve_bytes)
        )

        return SystemMemoryInfo(
            total_bytes=total_bytes,
            available_bytes=available_bytes,
            used_bytes=used_bytes,
            percent_used=percent_used,
            pressure_detected=pressure_detected,
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    def evaluate_ingest_strategy(
        self,
        file_path_or_size: Union[str, int],
        format_hint: Optional[str] = None,
        threshold_ratio: Optional[float] = None,
        file_size_bytes: Optional[int] = None
    ) -> StreamingRecommendation:
        """
        Evaluates whether a dataset can be loaded into memory or requires streaming / chunking.

        Parameters:
        - file_path_or_size: Path to dataset file or simulated file size in bytes.
        - format_hint: Optional format ('parquet', 'csv', 'tsv', etc.).
        - threshold_ratio: Fraction of available RAM triggering streaming (default: 0.40 or DATAPILOT_MAX_RAM_PERCENT).
        - file_size_bytes: Explicit file size override for testing or remote datasets.
        """
        # Resolve file size and display path
        if isinstance(file_path_or_size, int):
            size = file_path_or_size
            path_str = f"simulated_{size}_bytes.{format_hint or 'parquet'}"
        else:
            path_str = str(file_path_or_size)
            if file_size_bytes is not None:
                size = file_size_bytes
            elif os.path.exists(path_str):
                size = os.path.getsize(path_str)
            else:
                # If path does not exist and no explicit size was given, check if it's a simulated string or raise
                if path_str.startswith("simulated"):
                    size = 100 * 1024 * 1024  # 100MB default simulated size
                else:
                    raise FileNotFoundError(f"Dataset file does not exist: {path_str}")

        # Resolve format
        if format_hint:
            fmt = format_hint.lower().strip(".")
        else:
            _, ext = os.path.splitext(path_str)
            fmt = ext.lower().strip(".")
        if not fmt:
            fmt = "parquet"

        # Columnar expansion multipliers (decompression inflation)
        # Parquet is heavily compressed (typically 4x-5x on disk)
        # CSV is text-encoded (typically 2x in memory due to native numerical/object dtypes)
        if fmt in ("parquet", "pq"):
            expansion_factor = 4.0
        elif fmt in ("csv", "tsv", "txt"):
            expansion_factor = 2.0
        else:
            expansion_factor = 2.5

        estimated_in_memory_bytes = int(size * expansion_factor)

        # Resolve RAM threshold ratio
        if threshold_ratio is None:
            env_thresh = os.environ.get("DATAPILOT_MAX_RAM_PERCENT")
            if env_thresh is not None:
                try:
                    cleaned = float(env_thresh.strip().rstrip("%"))
                    ratio = cleaned / 100.0 if cleaned > 1.0 else cleaned
                except (ValueError, TypeError):
                    ratio = 0.40
            else:
                ratio = 0.40
        else:
            ratio = threshold_ratio / 100.0 if threshold_ratio > 1.0 else threshold_ratio

        # Clamp ratio between 0.01 and 0.90
        ratio = max(0.01, min(0.90, ratio))

        # Check current RAM
        mem_status = self.get_memory_status()
        available_ram = mem_status.available_bytes
        max_allowed_in_memory = int(available_ram * ratio)

        # Strategy decision
        # Stream if estimated size exceeds the allowed RAM threshold, or if system is under severe pressure
        # and the dataset is larger than trivial size (>5MB) or cannot safely fit.
        needs_streaming = (estimated_in_memory_bytes > max_allowed_in_memory) or (
            mem_status.pressure_detected and estimated_in_memory_bytes > min(5 * 1024 * 1024, max_allowed_in_memory)
        )
        if needs_streaming:
            if fmt in ("parquet", "pq"):
                strategy = IngestStrategy.STREAMING_PARQUET
                reason = (
                    f"Estimated in-memory size ({estimated_in_memory_bytes / (1024**2):.1f} MB) "
                    f"exceeds {ratio * 100:.0f}% of available RAM ({max_allowed_in_memory / (1024**2):.1f} MB). "
                    "DuckDB zero-copy Parquet projection streaming recommended."
                )
            else:
                strategy = IngestStrategy.STREAMING_CSV
                reason = (
                    f"Estimated in-memory size ({estimated_in_memory_bytes / (1024**2):.1f} MB) "
                    f"exceeds {ratio * 100:.0f}% of available RAM ({max_allowed_in_memory / (1024**2):.1f} MB). "
                    "Chunked streaming ingestion recommended to avoid MemoryError."
                )
        else:
            strategy = IngestStrategy.IN_MEMORY
            reason = (
                f"Dataset estimated in-memory size ({estimated_in_memory_bytes / (1024**2):.1f} MB) "
                f"fits within available memory budget ({max_allowed_in_memory / (1024**2):.1f} MB)."
            )

        return StreamingRecommendation(
            strategy=strategy,
            file_path=path_str,
            file_size_bytes=size,
            estimated_in_memory_bytes=estimated_in_memory_bytes,
            available_ram_bytes=available_ram,
            threshold_ratio=round(ratio, 4),
            reason=reason
        )


# ==============================================================================
# DuckDB Zero-Copy Streaming Engine & Projection Pushdown
# ==============================================================================

class StreamingEngine:
    """
    Executes zero-copy analytical queries, projection pushdown, schema inspection,
    and chunked iteration directly against disk-backed Parquet and CSV files using DuckDB.
    Guarantees bounded RAM footprint and enables out-of-core disk spilling.
    """

    _FORBIDDEN_SQL_KEYWORDS: Set[str] = {
        "DROP", "DELETE", "ALTER", "TRUNCATE", "INSERT", "UPDATE",
        "EXEC", "EXECUTE", "CREATE", "GRANT", "REVOKE", "ATTACH", "COPY", "EXPORT"
    }

    def __init__(
        self,
        temp_directory: Optional[str] = None,
        memory_limit: Optional[str] = None,
        spill_quota: Optional[str] = None,
        memory_reserve_bytes: Optional[int] = None,
        thread_count: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
        run_id: Optional[str] = None,
    ):
        """
        Initializes in-process DuckDB engine configured for out-of-core streaming.
        """
        self._lock = threading.RLock()
        self._closed = False
        self._cancel_requested = threading.Event()
        self._active_queries = 0
        self._completed_queries = 0
        self._failed_queries = 0
        self._last_error: Optional[str] = None
        self._last_query_elapsed_ms = 0.0
        self.con = duckdb.connect(database=":memory:")

        # Each engine owns an isolated spill directory. Callers may supply a parent,
        # but never a shared query directory, so cleanup cannot affect another run.
        if temp_directory is None:
            spill_root = os.path.join(tempfile.gettempdir(), "datapilot_duckdb_spill")
        else:
            spill_root = os.path.abspath(temp_directory)
        os.makedirs(spill_root, exist_ok=True)
        safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id or uuid.uuid4().hex)
        self.temp_directory = tempfile.mkdtemp(prefix=f"run-{safe_run_id}-", dir=spill_root).replace("\\", "/")
        self._owns_temp_directory = True

        disk = shutil.disk_usage(self.temp_directory)
        default_spill_quota = max(64 * _MIB, min(10 * 1024 * _MIB, int(disk.free * 0.25)))
        configured_spill_limit = _parse_byte_limit(
            spill_quota or os.getenv("DATAPILOT_DUCKDB_SPILL_QUOTA"),
            default=default_spill_quota,
        )
        disk_reserve = int(os.getenv("DATAPILOT_DUCKDB_DISK_RESERVE_BYTES", str(512 * _MIB)))
        spill_limit = min(configured_spill_limit, max(0, int(disk.free) - max(0, disk_reserve)))
        if spill_limit < 64 * _MIB:
            self.close()
            raise StreamingResourceError(
                f"Insufficient spill disk: {disk.free} bytes free with a {disk_reserve}-byte reserve; "
                "at least 64 MiB of safe spill capacity is required. Free disk space or lower the query scope."
            )

        escaped_temp = self.temp_directory.replace("'", "''")
        self.con.execute(f"SET temp_directory = '{escaped_temp}';")

        # The memory limit is never allowed to exceed available RAM minus reserve.
        guard = MemoryGuard()
        mem_info = guard.get_memory_status()
        reserve = int(
            memory_reserve_bytes
            if memory_reserve_bytes is not None
            else os.getenv("DATAPILOT_DUCKDB_MEMORY_RESERVE_BYTES", str(1024 * _MIB))
        )
        safe_available = max(0, int(mem_info.available_bytes) - max(0, reserve))
        configured_ceiling = _parse_byte_limit(
            memory_limit or os.getenv("DATAPILOT_DUCKDB_MEMORY_LIMIT"),
            default=max(64 * _MIB, int(mem_info.available_bytes * 0.60)),
        )
        resolved_memory = min(configured_ceiling, safe_available)
        if resolved_memory < 64 * _MIB:
            self.close()
            raise StreamingResourceError(
                "Insufficient safe RAM for DuckDB streaming after reserving memory for Windows and DataPilot. "
                "Close other applications or reduce DATAPILOT_DUCKDB_MEMORY_RESERVE_BYTES."
            )

        resolved_threads = thread_count
        if resolved_threads is None:
            env_threads = os.getenv("DATAPILOT_DUCKDB_THREADS")
            resolved_threads = int(env_threads) if env_threads else max(1, min(4, (os.cpu_count() or 2) // 2))
        resolved_threads = max(1, min(int(resolved_threads), 8))
        resolved_timeout = float(
            timeout_seconds
            if timeout_seconds is not None
            else os.getenv("DATAPILOT_DUCKDB_TIMEOUT_SECONDS", "120")
        )
        if resolved_timeout <= 0:
            self.close()
            raise ValueError("DuckDB timeout_seconds must be greater than zero")

        self.memory_limit_bytes = resolved_memory
        self.memory_limit = f"{resolved_memory}B"
        self.spill_quota_bytes = spill_limit
        self.thread_count = resolved_threads
        self.timeout_seconds = resolved_timeout
        self.resource_budget = DuckDBResourceBudget(
            memory_limit_bytes=resolved_memory,
            available_memory_bytes=int(mem_info.available_bytes),
            memory_reserve_bytes=max(0, reserve),
            spill_quota_bytes=spill_limit,
            spill_free_bytes_at_start=int(disk.free),
            thread_count=resolved_threads,
            timeout_seconds=resolved_timeout,
        )

        self.con.execute(f"SET max_memory = '{self.memory_limit}';")
        self.con.execute(f"SET max_temp_directory_size = '{spill_limit}B';")
        self.con.execute(f"SET threads = {resolved_threads};")
        self.con.execute("SET preserve_insertion_order = false;")

    def _spill_bytes(self) -> int:
        total = 0
        try:
            for root, _, files in os.walk(self.temp_directory):
                for name in files:
                    try:
                        total += os.path.getsize(os.path.join(root, name))
                    except OSError:
                        continue
        except OSError:
            return 0
        return total

    def resource_telemetry(self) -> Dict[str, Any]:
        """Return measured limits and spill state; never report a static success flag."""
        spill_bytes = self._spill_bytes()
        return {
            **self.resource_budget.public_dict(),
            "spill_directory": self.temp_directory,
            "spill_bytes": spill_bytes,
            "spilling_active": bool(self._active_queries and spill_bytes > 0),
            "active_queries": self._active_queries,
            "completed_queries": self._completed_queries,
            "failed_queries": self._failed_queries,
            "last_query_elapsed_ms": self._last_query_elapsed_ms,
            "last_error": self._last_error,
            "cancel_requested": self._cancel_requested.is_set(),
        }

    def cancel(self) -> None:
        """Request cancellation and interrupt the active DuckDB connection when supported."""
        self._cancel_requested.set()
        interrupt = getattr(self.con, "interrupt", None)
        if callable(interrupt):
            interrupt()

    def _preflight_query(self) -> None:
        if self._closed:
            raise StreamingResourceError("Streaming engine is closed")
        if self._cancel_requested.is_set():
            raise StreamingResourceError("Streaming query cancelled before execution")
        disk = shutil.disk_usage(self.temp_directory)
        if disk.free < min(self.spill_quota_bytes, 16 * _MIB):
            raise StreamingResourceError(
                f"Insufficient spill disk ({disk.free} bytes free). Free disk space or reduce the query scope."
            )
        used = self._spill_bytes()
        if used > self.spill_quota_bytes:
            raise StreamingResourceError(
                f"DuckDB spill quota exceeded ({used} > {self.spill_quota_bytes} bytes). "
                "Reduce selected columns/groups or raise the configured quota."
            )

    def _translate_query_error(self, exc: Exception) -> StreamingResourceError:
        text = str(exc)
        lowered = text.lower()
        if "out of memory" in lowered or "memory limit" in lowered:
            return StreamingResourceError(
                f"DuckDB could not complete within the {self.memory_limit_bytes}-byte RAM limit. "
                "Reduce selected columns, filter earlier, or use a simpler aggregation."
            )
        if "temp" in lowered and ("space" in lowered or "limit" in lowered):
            return StreamingResourceError(
                f"DuckDB spill quota/disk exhausted ({self.spill_quota_bytes} bytes allowed). "
                "Free disk space or reduce the query scope."
            )
        if "interrupt" in lowered or "cancel" in lowered:
            return StreamingResourceError("Streaming query was cancelled")
        return StreamingResourceError(f"Source-native query failed safely: {text}")

    def _execute(self, sql: str, parameters: Optional[List[Any]] = None):
        """Execute one query under cancellation, RAM, spill, and elapsed-time accounting."""
        self._preflight_query()
        started = time.monotonic()
        timed_out = threading.Event()

        def _interrupt_on_timeout() -> None:
            timed_out.set()
            interrupt = getattr(self.con, "interrupt", None)
            if callable(interrupt):
                interrupt()

        timer = threading.Timer(self.timeout_seconds, _interrupt_on_timeout)
        timer.daemon = True
        self._active_queries += 1
        timer.start()
        try:
            result = self.con.execute(sql, parameters or [])
            elapsed = time.monotonic() - started
            self._last_query_elapsed_ms = round(elapsed * 1000.0, 2)
            if timed_out.is_set() or elapsed > self.timeout_seconds:
                raise StreamingResourceError(
                    f"Streaming query exceeded the {self.timeout_seconds:.1f}s time budget. "
                    "Reduce the query scope before retrying."
                )
            self._completed_queries += 1
            self._last_error = None
            return result
        except StreamingResourceError:
            self._failed_queries += 1
            raise
        except Exception as exc:
            self._failed_queries += 1
            translated = (
                StreamingResourceError(
                    f"Streaming query exceeded the {self.timeout_seconds:.1f}s time budget. "
                    "Reduce the query scope before retrying."
                )
                if timed_out.is_set()
                else self._translate_query_error(exc)
            )
            self._last_error = str(translated)
            raise translated from exc
        finally:
            timer.cancel()
            self._active_queries = max(0, self._active_queries - 1)

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        con = getattr(self, "con", None)
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
        if getattr(self, "_owns_temp_directory", False):
            shutil.rmtree(getattr(self, "temp_directory", ""), ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _validate_file_path(self, file_path: str) -> str:
        """
        Validates that target file exists on disk, is not empty, and returns normalized path.
        """
        if not file_path or not isinstance(file_path, str):
            raise ValueError(f"Invalid file path provided: {file_path}")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset file does not exist on disk: {file_path}")

        file_size = os.path.getsize(file_path)
        if file_size == 0:
            raise ValueError(f"Dataset file is empty or corrupted (0 bytes): {file_path}")

        return os.path.abspath(file_path).replace("\\", "/")

    def _detect_format(self, clean_path: str) -> str:
        """
        Identifies whether file is Parquet or CSV/text by extension and magic bytes.
        """
        _, ext = os.path.splitext(clean_path)
        ext_lower = ext.lower().strip(".")
        if ext_lower in ("parquet", "pq"):
            return "parquet"
        if ext_lower in ("csv", "tsv", "txt"):
            return "csv"

        # Inspect magic bytes for Parquet ('PAR1')
        try:
            with open(clean_path, "rb") as f:
                header = f.read(4)
                if header == b"PAR1":
                    return "parquet"
        except Exception:
            pass

        return "csv"

    def _get_reader_expression(self, file_path: str, format_type: Optional[str] = None) -> str:
        """
        Generates DuckDB table reader expression (read_parquet or read_csv_auto).
        """
        clean_path = self._validate_file_path(file_path)
        fmt = format_type or self._detect_format(clean_path)
        escaped_path = clean_path.replace("'", "''")

        if fmt == "parquet":
            return f"read_parquet('{escaped_path}')"
        return f"read_csv_auto('{escaped_path}')"

    def _sanitize_column_identifier(self, col_name: str, allowed_columns: Set[str]) -> str:
        """
        Validates column against allowed schema and escapes identifier for SQL execution.
        Prevents SQL injection via column name tampering.
        """
        if not col_name or not isinstance(col_name, str):
            raise ValueError(f"Column name must be a non-empty string, got: {type(col_name)}")

        col_clean = col_name.strip()
        if col_clean not in allowed_columns:
            raise ValueError(
                f"Requested column '{col_clean}' does not exist in dataset schema. "
                f"Available columns: {sorted(list(allowed_columns))}"
            )

        # Reject dangerous injection tokens in column names
        if ";" in col_clean or "--" in col_clean or "/*" in col_clean:
            raise ValueError(f"Potentially malicious column identifier rejected: '{col_clean}'")

        escaped = col_clean.replace('"', '""')
        return f'"{escaped}"'

    def _sanitize_filter_clause(self, filter_clause: Optional[str]) -> Optional[str]:
        """
        Sanitizes WHERE predicate expression to block stacked statements or destructive SQL.
        """
        if not filter_clause or not filter_clause.strip():
            return None

        clean_filter = filter_clause.strip()

        # Reject semicolons and comment tokens
        if ";" in clean_filter:
            raise ValueError(f"Semicolons are forbidden in filter predicate: '{filter_clause}'")
        if "--" in clean_filter or "/*" in clean_filter:
            raise ValueError(f"SQL comments are forbidden in filter predicate: '{filter_clause}'")

        # Check for dangerous uppercase keywords
        words = re.findall(r"\b[A-Za-z_]+\b", clean_filter)
        for word in words:
            if word.upper() in self._FORBIDDEN_SQL_KEYWORDS:
                raise ValueError(
                    f"Prohibited SQL keyword '{word.upper()}' detected in filter predicate: '{filter_clause}'"
                )

        return clean_filter

    def inspect_schema(self, file_path: str) -> Dict[str, str]:
        """
        Inspects dataset schema without materializing data rows in memory.
        Returns mapping of column name to DuckDB logical data type.
        """
        reader_expr = self._get_reader_expression(file_path)
        query = f"DESCRIBE SELECT * FROM {reader_expr}"

        try:
            with self._lock:
                result = self._execute(query).fetchall()
            schema: Dict[str, str] = {}
            for row in result:
                # row format: (column_name, column_type, null, key, default, extra)
                col_name = str(row[0])
                col_type = str(row[1])
                schema[col_name] = col_type
            return schema
        except Exception as e:
            raise ValueError(f"Failed to inspect dataset schema for '{file_path}': {e}") from e

    def stream_projection(
        self,
        file_path: str,
        columns: List[str],
        limit: Optional[int] = None,
        offset: int = 0,
        filter_clause: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Performs projection pushdown: scans and returns only requested columns from disk.
        Supports pagination (limit, offset) and predicate pushdown (filter_clause).
        """
        if not columns or not isinstance(columns, (list, tuple)):
            raise ValueError("Projection pushdown requires a non-empty list of column names")

        # Retrieve authoritative schema to validate requested columns
        schema = self.inspect_schema(file_path)
        allowed_cols = set(schema.keys())

        # Sanitize each requested column identifier
        escaped_cols = [self._sanitize_column_identifier(c, allowed_cols) for c in columns]
        cols_sql = ", ".join(escaped_cols)

        reader_expr = self._get_reader_expression(file_path)
        sql = f"SELECT {cols_sql} FROM {reader_expr}"

        # Apply predicate pushdown
        if filter_clause:
            clean_filter = self._sanitize_filter_clause(filter_clause)
            if clean_filter:
                sql += f" WHERE {clean_filter}"

        # Validate pagination bounds
        if limit is not None and limit < 0:
            raise ValueError(f"Limit must be non-negative, got: {limit}")
        if offset < 0:
            raise ValueError(f"Offset must be non-negative, got: {offset}")

        if limit is not None:
            sql += f" LIMIT {int(limit)} OFFSET {int(offset)}"
        elif offset > 0:
            sql += f" OFFSET {int(offset)}"

        try:
            with self._lock:
                return self._execute(sql).df()
        except Exception as e:
            raise ValueError(f"Failed executing streaming projection query: {e}") from e

    def stream_chunks(
        self,
        file_path: str,
        chunk_size: int = 50000,
        columns: Optional[List[str]] = None
    ) -> Iterator[pd.DataFrame]:
        """
        Memory-bounded streaming iterator yielding batched Pandas DataFrames directly from disk.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive integer, got: {chunk_size}")

        reader_expr = self._get_reader_expression(file_path)

        if columns:
            schema = self.inspect_schema(file_path)
            allowed_cols = set(schema.keys())
            escaped_cols = [self._sanitize_column_identifier(c, allowed_cols) for c in columns]
            cols_sql = ", ".join(escaped_cols)
        else:
            cols_sql = "*"

        sql = f"SELECT {cols_sql} FROM {reader_expr}"

        with self._lock:
            rel = self.con.query(sql)

        # Primary execution via Arrow Reader (batch_size capped)
        try:
            reader = rel.to_arrow_reader(batch_size=chunk_size)
            for batch in reader:
                df_chunk = batch.to_pandas()
                if not df_chunk.empty:
                    yield df_chunk
            return
        except Exception:
            pass

        # Fallback vector-based chunking if Arrow reader is unavailable
        buffer: List[pd.DataFrame] = []
        buffered_rows = 0

        while True:
            # DuckDB default vector is 2048 rows
            vectors_count = max(1, chunk_size // 2048)
            with self._lock:
                vec_df = rel.fetch_df_chunk(vectors_per_chunk=vectors_count)

            if vec_df is None or vec_df.empty:
                if buffer:
                    combined = pd.concat(buffer, ignore_index=True)
                    yield combined
                break

            buffer.append(vec_df)
            buffered_rows += len(vec_df)

            if buffered_rows >= chunk_size:
                combined = pd.concat(buffer, ignore_index=True)
                yield combined.iloc[:chunk_size]
                remainder = combined.iloc[chunk_size:]
                buffer = [remainder] if not remainder.empty else []
                buffered_rows = len(remainder)

    def convert_csv_to_parquet(
        self,
        csv_path: str,
        parquet_output_path: str,
        chunk_size: int = 100000
    ) -> str:
        """
        Zero-copy conversion of CSV file into snappy-compressed Parquet with partitioned row groups.
        """
        clean_csv = self._validate_file_path(csv_path)
        clean_parquet = os.path.abspath(parquet_output_path).replace("\\", "/")

        parent_dir = os.path.dirname(clean_parquet)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        escaped_csv = clean_csv.replace("'", "''")
        escaped_parquet = clean_parquet.replace("'", "''")

        sql = (
            f"COPY (SELECT * FROM read_csv_auto('{escaped_csv}')) "
            f"TO '{escaped_parquet}' "
            f"(FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE {int(chunk_size)});"
        )

        try:
            with self._lock:
                self._execute(sql)
            return parquet_output_path
        except Exception as e:
            raise ValueError(f"CSV to Parquet conversion failed: {e}") from e


# ==============================================================================
# Streaming Aggregator & Out-of-Core Profiler
# ==============================================================================

class StreamingAggregator:
    """
    Executes high-throughput out-of-core summary statistics, quantiles,
    and group-by aggregations directly against disk files using DuckDB streaming SQL.
    Guarantees Bessel-corrected sample statistics (ddof=1) and bounded memory.
    """

    ALLOWED_AGGREGATIONS: Dict[str, str] = {
        "avg": "AVG",
        "mean": "AVG",
        "sum": "SUM",
        "min": "MIN",
        "max": "MAX",
        "count": "COUNT",
        "stddev": "STDDEV_SAMP",
        "variance": "VAR_SAMP",
    }

    def __init__(self, engine: Optional[StreamingEngine] = None):
        self.engine = engine or StreamingEngine()

    def _classify_type(self, duckdb_type: str) -> str:
        """Categorizes DuckDB logical data type into semantic domain."""
        t = duckdb_type.upper()
        if any(k in t for k in ("INT", "FLOAT", "DOUBLE", "REAL", "DECIMAL", "NUMERIC")):
            return "numeric"
        elif any(k in t for k in ("DATE", "TIME", "TIMESTAMP", "INTERVAL")):
            return "temporal"
        elif "BOOL" in t:
            return "boolean"
        else:
            return "categorical"

    def compute_column_summary(
        self,
        file_path: str,
        columns: Optional[List[str]] = None
    ) -> StreamingDatasetProfile:
        """
        Computes comprehensive out-of-core summary statistics, quantiles,
        and distributions directly on disk files via DuckDB without loading full dataset into memory.
        """
        clean_path = self.engine._validate_file_path(file_path)
        disk_size = os.path.getsize(clean_path)

        guard = MemoryGuard()
        rec = guard.evaluate_ingest_strategy(clean_path)
        estimated_ram = rec.estimated_in_memory_bytes

        schema = self.engine.inspect_schema(clean_path)
        allowed_cols = set(schema.keys())

        if columns is not None:
            for c in columns:
                if c not in allowed_cols:
                    raise ValueError(
                        f"Requested column '{c}' does not exist in dataset schema. "
                        f"Available columns: {sorted(list(allowed_cols))}"
                    )
            target_cols = [c for c in columns if c in allowed_cols]
        else:
            target_cols = list(schema.keys())

        start_time = time.perf_counter()
        reader_expr = self.engine._get_reader_expression(clean_path)

        with self.engine._lock:
            count_res = self.engine._execute(f"SELECT COUNT(*) FROM {reader_expr}").fetchone()
            total_rows = int(count_res[0]) if count_res and count_res[0] is not None else 0

        columns_summary: List[StreamingColumnSummary] = []

        for col_name in target_cols:
            col_type = schema[col_name]
            col_category = self._classify_type(col_type)
            escaped_col = self.engine._sanitize_column_identifier(col_name, allowed_cols)

            if total_rows == 0:
                summary = StreamingColumnSummary(
                    name=col_name,
                    data_type=col_type,
                    total_count=0,
                    null_count=0,
                    null_percentage=0.0,
                    distinct_count=0,
                    mean=None,
                    stddev=None,
                    variance=None,
                    min=None,
                    max=None,
                    q25=None,
                    q50=None,
                    q75=None,
                    iqr=None,
                    top_frequencies=[] if col_category in ("categorical", "boolean") else None,
                )
                columns_summary.append(summary)
                continue

            if col_category == "numeric":
                query = (
                    f"SELECT COUNT({escaped_col}), COUNT(DISTINCT {escaped_col}), "
                    f"AVG({escaped_col}), VAR_SAMP({escaped_col}), STDDEV_SAMP({escaped_col}), "
                    f"MIN({escaped_col}), MAX({escaped_col}), "
                    f"QUANTILE_CONT({escaped_col}, [0.25, 0.5, 0.75]) "
                    f"FROM {reader_expr}"
                )
                with self.engine._lock:
                    row = self.engine._execute(query).fetchone()

                non_null_count = int(row[0]) if row and row[0] is not None else 0
                null_count = total_rows - non_null_count
                null_pct = round((null_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
                distinct_cnt = int(row[1]) if row and row[1] is not None else 0
                mean_val = float(row[2]) if row and row[2] is not None else None
                var_val = float(row[3]) if row and row[3] is not None else None
                std_val = float(row[4]) if row and row[4] is not None else None
                min_val = sanitize_value_for_json(row[5]) if row else None
                max_val = sanitize_value_for_json(row[6]) if row else None

                q25, q50, q75, iqr = None, None, None, None
                if row and row[7] is not None and isinstance(row[7], (list, tuple)) and len(row[7]) >= 3:
                    q25 = float(row[7][0]) if row[7][0] is not None else None
                    q50 = float(row[7][1]) if row[7][1] is not None else None
                    q75 = float(row[7][2]) if row[7][2] is not None else None
                    if q75 is not None and q25 is not None:
                        iqr = round(q75 - q25, 6)

                summary = StreamingColumnSummary(
                    name=col_name,
                    data_type=col_type,
                    total_count=total_rows,
                    null_count=null_count,
                    null_percentage=null_pct,
                    distinct_count=distinct_cnt,
                    mean=mean_val,
                    stddev=std_val,
                    variance=var_val,
                    min=min_val,
                    max=max_val,
                    q25=q25,
                    q50=q50,
                    q75=q75,
                    iqr=iqr,
                    top_frequencies=None,
                )
                columns_summary.append(summary)

            elif col_category in ("categorical", "boolean"):
                query = (
                    f"SELECT COUNT({escaped_col}), COUNT(DISTINCT {escaped_col}), "
                    f"MIN({escaped_col}), MAX({escaped_col}) "
                    f"FROM {reader_expr}"
                )
                freq_query = (
                    f"SELECT {escaped_col} AS val, COUNT(*) AS cnt "
                    f"FROM {reader_expr} WHERE {escaped_col} IS NOT NULL "
                    f"GROUP BY {escaped_col} ORDER BY cnt DESC LIMIT 10"
                )
                with self.engine._lock:
                    row = self.engine._execute(query).fetchone()
                    freq_rows = self.engine._execute(freq_query).fetchall()

                non_null_count = int(row[0]) if row and row[0] is not None else 0
                null_count = total_rows - non_null_count
                null_pct = round((null_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
                distinct_cnt = int(row[1]) if row and row[1] is not None else 0
                min_val = sanitize_value_for_json(row[2]) if row else None
                max_val = sanitize_value_for_json(row[3]) if row else None

                top_frequencies = [
                    {"value": sanitize_value_for_json(r[0]), "count": int(r[1])}
                    for r in freq_rows
                ]

                summary = StreamingColumnSummary(
                    name=col_name,
                    data_type=col_type,
                    total_count=total_rows,
                    null_count=null_count,
                    null_percentage=null_pct,
                    distinct_count=distinct_cnt,
                    mean=None,
                    stddev=None,
                    variance=None,
                    min=min_val,
                    max=max_val,
                    q25=None,
                    q50=None,
                    q75=None,
                    iqr=None,
                    top_frequencies=top_frequencies,
                )
                columns_summary.append(summary)

            else:  # Temporal
                query = (
                    f"SELECT COUNT({escaped_col}), COUNT(DISTINCT {escaped_col}), "
                    f"MIN({escaped_col}), MAX({escaped_col}) "
                    f"FROM {reader_expr}"
                )
                with self.engine._lock:
                    row = self.engine._execute(query).fetchone()

                non_null_count = int(row[0]) if row and row[0] is not None else 0
                null_count = total_rows - non_null_count
                null_pct = round((null_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
                distinct_cnt = int(row[1]) if row and row[1] is not None else 0
                min_val = sanitize_value_for_json(row[2]) if row else None
                max_val = sanitize_value_for_json(row[3]) if row else None

                summary = StreamingColumnSummary(
                    name=col_name,
                    data_type=col_type,
                    total_count=total_rows,
                    null_count=null_count,
                    null_percentage=null_pct,
                    distinct_count=distinct_cnt,
                    mean=None,
                    stddev=None,
                    variance=None,
                    min=min_val,
                    max=max_val,
                    q25=None,
                    q50=None,
                    q75=None,
                    iqr=None,
                    top_frequencies=None,
                )
                columns_summary.append(summary)

        execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        return StreamingDatasetProfile(
            file_path=clean_path,
            dataset_name=os.path.basename(clean_path),
            row_count=total_rows,
            column_count=len(schema),
            columns_summary=columns_summary,
            disk_size_bytes=disk_size,
            estimated_ram_bytes=estimated_ram,
            execution_time_ms=execution_time_ms,
        )

    def compute_group_aggregations(
        self,
        file_path: str,
        group_by: Optional[List[str]],
        aggregations: Dict[str, List[str]],
        filter_clause: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Builds and executes safe grouped aggregation query directly in DuckDB out-of-core.
        Supports: avg, mean, sum, min, max, count, stddev, variance.
        All identifiers are safely escaped to prevent SQL injection.
        """
        if not aggregations or not isinstance(aggregations, dict):
            raise ValueError("aggregations must be a non-empty dictionary mapping column names to function lists")

        clean_path = self.engine._validate_file_path(file_path)
        schema = self.engine.inspect_schema(clean_path)
        allowed_cols = set(schema.keys())

        select_parts: List[str] = []

        # Validate and sanitize group_by
        escaped_groups: List[str] = []
        if group_by:
            for g in group_by:
                if not g or not isinstance(g, str):
                    raise ValueError(f"Group by column must be non-empty string, got: {type(g)}")
                g_clean = g.strip()
                if g_clean not in allowed_cols:
                    raise ValueError(
                        f"Group by column '{g_clean}' does not exist in schema. "
                        f"Available columns: {sorted(list(allowed_cols))}"
                    )
                escaped = self.engine._sanitize_column_identifier(g_clean, allowed_cols)
                escaped_groups.append(escaped)
                select_parts.append(escaped)

        # Validate and sanitize aggregations
        for col, fns in aggregations.items():
            if not col or not isinstance(col, str):
                raise ValueError(f"Aggregation target column must be non-empty string: {type(col)}")
            col_clean = col.strip()
            if col_clean not in allowed_cols:
                raise ValueError(
                    f"Aggregation column '{col_clean}' does not exist in schema. "
                    f"Available columns: {sorted(list(allowed_cols))}"
                )
            if not fns or not isinstance(fns, list):
                raise ValueError(f"Aggregation functions for '{col_clean}' must be a non-empty list")

            escaped_col = self.engine._sanitize_column_identifier(col_clean, allowed_cols)

            for fn in fns:
                fn_lower = str(fn).lower().strip()
                if fn_lower not in self.ALLOWED_AGGREGATIONS:
                    raise ValueError(
                        f"Unsupported aggregation function '{fn}'. "
                        f"Allowed functions: {sorted(list(self.ALLOWED_AGGREGATIONS.keys()))}"
                    )
                sql_func = self.ALLOWED_AGGREGATIONS[fn_lower]
                alias_clean = f"{col_clean}_{fn_lower}".replace('"', '""')
                select_parts.append(f'{sql_func}({escaped_col}) AS "{alias_clean}"')

        reader_expr = self.engine._get_reader_expression(clean_path)
        select_sql = ", ".join(select_parts)
        sql = f"SELECT {select_sql} FROM {reader_expr}"

        if filter_clause:
            clean_filter = self.engine._sanitize_filter_clause(filter_clause)
            if clean_filter:
                sql += f" WHERE {clean_filter}"

        if escaped_groups:
            group_sql = ", ".join(escaped_groups)
            sql += f" GROUP BY {group_sql}"

        try:
            with self.engine._lock:
                df = self.engine._execute(sql).df()
            records = df.to_dict(orient="records")
            return [
                {k: sanitize_value_for_json(v) for k, v in record.items()}
                for record in records
            ]
        except Exception as e:
            raise ValueError(f"Failed executing streaming aggregation query: {e}") from e


class StreamingProfiler(StreamingAggregator):
    """
    Out-of-core streaming profiler for large Parquet and CSV datasets.
    """
    pass
