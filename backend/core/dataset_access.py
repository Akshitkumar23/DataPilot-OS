"""Explicit admission boundary for full DataFrame materialization."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import os


class MaterializationBudgetExceeded(RuntimeError):
    def __init__(self, *, estimated_bytes: int, max_bytes: int, reason: str):
        self.estimated_bytes = int(estimated_bytes)
        self.max_bytes = int(max_bytes)
        self.reason = reason
        super().__init__(
            "MATERIALIZATION_APPROVAL_REQUIRED: "
            f"{reason} is estimated to need {estimated_bytes:,} bytes, above the {max_bytes:,}-byte budget. "
            "Use source-native preview/profile/aggregate, select fewer columns, or explicitly raise the budget."
        )


def available_memory_bytes() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return 512 * 1024 * 1024


@dataclass(frozen=True)
class MaterializationPolicy:
    configured_limit_bytes: int = int(os.getenv("DATAPILOT_MATERIALIZATION_LIMIT_BYTES", str(256 * 1024 * 1024)))
    reserve_bytes: int = int(os.getenv("DATAPILOT_MEMORY_RESERVE_BYTES", str(256 * 1024 * 1024)))

    def effective_limit(self, requested_max_bytes: Optional[int] = None) -> int:
        safe_available = max(0, available_memory_bytes() - self.reserve_bytes)
        limits = [self.configured_limit_bytes, safe_available]
        if requested_max_bytes is not None:
            limits.append(max(0, int(requested_max_bytes)))
        return max(0, min(limits))

    def admit(self, estimated_bytes: int, *, reason: str, requested_max_bytes: Optional[int] = None) -> int:
        limit = self.effective_limit(requested_max_bytes)
        if estimated_bytes > limit:
            raise MaterializationBudgetExceeded(
                estimated_bytes=estimated_bytes,
                max_bytes=limit,
                reason=reason,
            )
        return limit


DEFAULT_MATERIALIZATION_POLICY = MaterializationPolicy()
