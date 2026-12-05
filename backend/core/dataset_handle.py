"""Immutable metadata for datasets that may remain source-backed."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple
import hashlib
import os


SOURCE_NATIVE_FORMATS = frozenset({"csv", "parquet"})


def canonical_source_path(path: str) -> str:
    resolved = Path(path).expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"Dataset source is not a file: {resolved}")
    return str(resolved)


def source_fingerprint(path: str) -> str:
    """Cheap drift fingerprint; avoids hashing multi-GB sources during connect."""
    canonical = canonical_source_path(path)
    stat = os.stat(canonical)
    raw = f"{os.path.normcase(canonical)}:{stat.st_size}:{stat.st_mtime_ns}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DatasetHandle:
    dataset_id: str
    source_path: str
    format: str
    fingerprint: str
    schema: Tuple[Tuple[str, str], ...] = ()
    row_count: Optional[int] = None
    estimated_materialized_bytes: int = 0
    storage_mode: str = "source_backed"
    selected_sheet: Optional[str] = None
    selected_table: Optional[str] = None
    mutation_version: int = 0
    supported_operations: Tuple[str, ...] = ("preview", "profile", "project", "filter", "aggregate")
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        canonical = canonical_source_path(self.source_path)
        object.__setattr__(self, "source_path", canonical)
        normalized_format = self.format.lower().lstrip(".")
        object.__setattr__(self, "format", normalized_format)
        if self.storage_mode not in {"source_backed", "materialized", "derived"}:
            raise ValueError(f"Unsupported storage mode: {self.storage_mode}")
        if self.estimated_materialized_bytes < 0 or self.mutation_version < 0:
            raise ValueError("Dataset sizes and versions cannot be negative")

    def validate_source(self) -> bool:
        return source_fingerprint(self.source_path) == self.fingerprint

    def derived(self, *, source_path: str, fingerprint: str, format: Optional[str] = None) -> "DatasetHandle":
        return replace(
            self,
            source_path=source_path,
            fingerprint=fingerprint,
            format=format or self.format,
            storage_mode="derived",
            mutation_version=self.mutation_version + 1,
            provenance={**dict(self.provenance), "parent_fingerprint": self.fingerprint},
        )

