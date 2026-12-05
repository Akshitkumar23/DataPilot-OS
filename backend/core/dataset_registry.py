"""
DataPilot OS — Multi-Dataset Registry.
Singleton that holds all connected datasets in memory by ID.
No dataset is silently switched or auto-joined.
"""
import threading
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
import pandas as pd
import os
import logging
import uuid
from pathlib import Path

from backend.core.session_context import current_session
from backend.core.dataset_access import DEFAULT_MATERIALIZATION_POLICY
from backend.core.dataset_handle import DatasetHandle, source_fingerprint

class DatasetEntry(BaseModel):
    dataset_id: str
    name: str
    file_path: str
    format: str
    row_count: int
    column_count: int
    knowledge_model: Dict[str, Any]
    loaded_at: str
    file_hash: str
    initial_df_hash: Optional[str] = None
    is_mutated: bool = False
    source_file_mtime: Optional[float] = None
    source_file_size: Optional[int] = None
    sheet_name: Optional[str] = None
    available_sheets: List[str] = Field(default_factory=list)
    is_source_native: bool = True
    source_storage: str = "source_native"
    storage_mode: str = "materialized"
    estimated_materialized_bytes: int = 0
    mutation_version: int = 0
    streaming_capabilities: List[str] = Field(default_factory=list)
    drift_detected: bool = False
    drift_reason: Optional[str] = None

    def get_safe_path(self) -> str:
        """Returns safe, user-facing display path without disclosing private filesystem hierarchies."""
        if not self.file_path:
            return ""
        return os.path.basename(self.file_path)

    def get_source_descriptor(self) -> Dict[str, Any]:
        """Provides authoritative source metadata contract for UI badges and execution planner."""
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "file_path": self.file_path,
            "safe_display_path": self.get_safe_path(),
            "format": self.format,
            "sheet_name": self.sheet_name,
            "available_sheets": self.available_sheets,
            "is_source_native": self.is_source_native,
            "source_storage": self.source_storage,
            "storage_mode": self.storage_mode,
            "estimated_materialized_bytes": self.estimated_materialized_bytes,
            "mutation_version": self.mutation_version,
            "streaming_capabilities": list(self.streaming_capabilities),
            "is_mutated": self.is_mutated,
            "drift_detected": self.drift_detected,
            "drift_reason": self.drift_reason,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "file_hash": self.file_hash,
            "source_file_mtime": self.source_file_mtime,
            "source_file_size": self.source_file_size,
        }

    def check_drift(self) -> bool:
        """Inspects disk file state against recorded mtime, size, and hash without mutating dataset state."""
        if not self.file_path or not self.is_source_native:
            return False
        if not os.path.exists(self.file_path):
            self.drift_detected = True
            self.drift_reason = f"Source file missing or moved: {self.get_safe_path()}"
            return True
        try:
            curr_size = os.path.getsize(self.file_path)
            curr_mtime = os.path.getmtime(self.file_path)
            if self.source_file_size is not None and curr_size != self.source_file_size:
                self.drift_detected = True
                self.drift_reason = f"Source file size changed ({self.source_file_size} -> {curr_size} bytes)"
                return True
            if self.source_file_mtime is not None and abs(curr_mtime - self.source_file_mtime) > 1e-4:
                import hashlib
                sha = hashlib.sha256()
                with open(self.file_path, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        sha.update(chunk)
                new_hash = sha.hexdigest()
                if self.file_hash and new_hash != self.file_hash:
                    self.drift_detected = True
                    self.drift_reason = "Source file content modified externally on disk"
                    return True
        except Exception as e:
            self.drift_detected = True
            self.drift_reason = f"Error checking source file drift: {e}"
            return True
        self.drift_detected = False
        self.drift_reason = None
        return False

    def get_context(self) -> Dict[str, Any]:
        cols = []
        if isinstance(self.knowledge_model, dict):
            if "columns" in self.knowledge_model:
                c_val = self.knowledge_model["columns"]
                if isinstance(c_val, dict):
                    cols = list(c_val.keys())
                elif isinstance(c_val, list):
                    cols = c_val
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "columns": cols,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "knowledge_model": self.knowledge_model,
            "sheet_name": self.sheet_name,
            "is_source_native": self.is_source_native,
            "source_storage": self.source_storage,
            "safe_display_path": self.get_safe_path()
        }

class DatasetRegistry:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._init()
        return cls._instance

    def _init(self):
        self._datasets: Dict[str, DatasetEntry] = {}
        self._active_dataset_id: Optional[str] = None
        self._session_active_dataset: Dict[str, str] = {}
        self._registry_lock = threading.RLock()
        self._dataframes_cache: Dict[str, pd.DataFrame] = {}
        self._handles: Dict[str, DatasetHandle] = {}

    def register(self, dataset_id: str, entry: Any) -> None:
        with self._registry_lock:
            if isinstance(entry, DatasetHandle):
                self._handles[dataset_id] = entry
            elif isinstance(entry, pd.DataFrame):
                self._dataframes_cache[dataset_id] = entry
                # Sync into relation_catalog if entry exists
                d_entry = self._datasets.get(dataset_id)
                tbl_name = d_entry.name if d_entry else dataset_id
                from backend.sql_engine.relation_catalog import relation_catalog
                relation_catalog.register_dataset(dataset_id=dataset_id, name=tbl_name, df=entry, is_active=(self._active_dataset_id == dataset_id))
            else:
                self._datasets[dataset_id] = entry
                # If dataframe is already cached, sync to relation_catalog
                if dataset_id in self._dataframes_cache:
                    from backend.sql_engine.relation_catalog import relation_catalog
                    relation_catalog.register_dataset(dataset_id=dataset_id, name=entry.name, df=self._dataframes_cache[dataset_id], is_active=True)
            session = current_session()
            if session:
                self._session_active_dataset[session] = dataset_id
            else:
                self._active_dataset_id = dataset_id

    def register_handle(self, handle: DatasetHandle) -> None:
        self.register(handle.dataset_id, handle)

    def get_handle(self, dataset_id: str) -> Optional[DatasetHandle]:
        with self._registry_lock:
            return self._handles.get(dataset_id)

    def get(self, dataset_id: str) -> Optional[DatasetEntry]:
        with self._registry_lock:
            return self._datasets.get(dataset_id)

    def get_active(self) -> Optional[DatasetEntry]:
        with self._registry_lock:
            session = current_session()
            session_id = self._session_active_dataset.get(session) if session else None
            if session_id and session_id in self._datasets:
                return self._datasets[session_id]
            if self._active_dataset_id and self._active_dataset_id in self._datasets:
                return self._datasets[self._active_dataset_id]
            return None

    def set_active(self, dataset_id: str) -> bool:
        with self._registry_lock:
            if dataset_id in self._datasets:
                session = current_session()
                if session:
                    self._session_active_dataset[session] = dataset_id
                else:
                    self._active_dataset_id = dataset_id
                return True
            return False

    def list_all(self) -> List[DatasetEntry]:
        with self._registry_lock:
            return list(self._datasets.values())

    def remove(self, dataset_id: str) -> None:
        with self._registry_lock:
            if dataset_id in self._datasets:
                del self._datasets[dataset_id]
                if self._active_dataset_id == dataset_id:
                    self._active_dataset_id = None
            if dataset_id in self._dataframes_cache:
                del self._dataframes_cache[dataset_id]
            self._handles.pop(dataset_id, None)
            for session, active_id in list(self._session_active_dataset.items()):
                if active_id == dataset_id:
                    self._session_active_dataset.pop(session, None)
            from backend.sql_engine.relation_catalog import relation_catalog
            relation_catalog.unregister_dataset(dataset_id)

    unregister = remove

    def acquire_dataframe(
        self,
        dataset_id: str,
        *,
        reason: str,
        max_bytes: Optional[int] = None,
        required_columns: Optional[List[str]] = None,
        mutable: bool = False,
    ) -> Optional[pd.DataFrame]:
        with self._registry_lock:
            if dataset_id in self._dataframes_cache:
                cached = self._dataframes_cache[dataset_id]
                selected = cached.loc[:, required_columns] if required_columns else cached
                return selected.copy(deep=True) if mutable else selected
            entry = self.get(dataset_id)
            if not entry:
                return None

            handle = self._handles.get(dataset_id)
            if handle is not None:
                if not handle.validate_source():
                    raise RuntimeError("SOURCE_DRIFT_DETECTED: reconnect the dataset before materializing it.")
                DEFAULT_MATERIALIZATION_POLICY.admit(
                    handle.estimated_materialized_bytes,
                    reason=reason,
                    requested_max_bytes=max_bytes,
                )

            try:
                from backend.dataset_engine.loader import dataset_loader
                if entry.format.lower() in ["csv"]:
                    usecols = required_columns or None
                    df = pd.read_csv(entry.file_path, usecols=usecols)
                elif entry.format.lower() in ["json"]:
                    df = pd.read_json(entry.file_path)
                elif entry.format.lower() in ["parquet"]:
                    df = pd.read_parquet(entry.file_path, columns=required_columns)
                elif entry.format.lower() in ["xlsx", "xls"]:
                    df, _ = dataset_loader.load(entry.file_path, sheet_name=entry.sheet_name)
                    if df is None:
                        df = pd.read_excel(entry.file_path, sheet_name=entry.sheet_name)
                else:
                    return None
                    
                self._dataframes_cache[dataset_id] = df
                from backend.sql_engine.relation_catalog import relation_catalog
                relation_catalog.register_dataset(dataset_id=dataset_id, name=entry.name, df=df, is_active=(self._active_dataset_id == dataset_id))
                return df.copy(deep=True) if mutable else df
            except Exception as e:
                from backend.core.dataset_access import MaterializationBudgetExceeded
                if isinstance(e, MaterializationBudgetExceeded) or str(e).startswith("SOURCE_DRIFT_DETECTED"):
                    raise
                logging.error(f"Failed to load dataset {dataset_id}: {str(e)}")
                return None

    def get_dataframe(self, dataset_id: str) -> Optional[pd.DataFrame]:
        return self.acquire_dataframe(dataset_id, reason="legacy full-dataframe access")

    def update_dataframe(self, dataset_id: str, new_df: pd.DataFrame) -> bool:
        with self._registry_lock:
            handle = self._handles.get(dataset_id)
            if handle is not None:
                root = Path(os.getenv("DATAPILOT_DERIVED_DATA_DIR", ".datapilot/derived-datasets"))
                version = handle.mutation_version + 1
                target_dir = root / dataset_id
                target_dir.mkdir(parents=True, exist_ok=True)
                target = target_dir / f"v{version}.csv"
                staging = target_dir / f".{target.name}.{uuid.uuid4().hex}.tmp"
                try:
                    new_df.to_csv(staging, index=False)
                    os.replace(staging, target)
                    derived = handle.derived(
                        source_path=str(target),
                        fingerprint=source_fingerprint(str(target)),
                        format="csv",
                    )
                except Exception:
                    try:
                        staging.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
                self._handles[dataset_id] = derived
            self._dataframes_cache[dataset_id] = new_df
            entry = self._datasets.get(dataset_id)
            if entry:
                entry.is_mutated = True
                if handle is not None:
                    entry.file_path = derived.source_path
                    entry.file_hash = derived.fingerprint
                    entry.format = derived.format.upper()
                    entry.storage_mode = "derived"
                    entry.source_file_mtime = os.path.getmtime(derived.source_path)
                    entry.source_file_size = os.path.getsize(derived.source_path)
                entry.row_count = int(len(new_df))
                entry.column_count = int(len(new_df.columns))
                if isinstance(entry.knowledge_model, dict):
                    entry.knowledge_model["columns"] = list(new_df.columns)
                    entry.knowledge_model["row_count"] = int(len(new_df))
                    entry.knowledge_model["column_count"] = int(len(new_df.columns))
                from backend.sql_engine.relation_catalog import relation_catalog
                relation_catalog.register_dataset(dataset_id=dataset_id, name=entry.name, df=new_df, is_active=(self._active_dataset_id == dataset_id))
            return True

    def clear(self) -> None:
        with self._registry_lock:
            self._datasets.clear()
            self._active_dataset_id = None
            self._session_active_dataset.clear()
            self._dataframes_cache.clear()
            self._handles.clear()
            from backend.sql_engine.relation_catalog import relation_catalog
            relation_catalog.clear()

dataset_registry = DatasetRegistry()
