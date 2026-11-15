"""
DataPilot OS — Task Evidence & Provenance Ledger.
Inspired by REA's (Reverse Engineer Anything) EvidenceLedger architecture.
Provides immutable, typed recording of observed facts, source locations,
limitations, and verification results across both workspace and data science domains.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


from backend.agent.security import redact_secrets


class EvidenceConfidence(str, Enum):
    OBSERVED = "OBSERVED"      # Directly measured from disk, OS process, or dataset
    DERIVED = "DERIVED"        # Mathematically computed from verified observations
    INFERRED = "INFERRED"      # Proposed by semantic model, awaiting verification
    UNKNOWN = "UNKNOWN"        # Insufficient data or coverage to establish fact


def _redact_evidence_data(obj: Any) -> Any:
    """Recursively redacts secrets in observed evidence values."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    elif isinstance(obj, dict):
        res = {}
        for k, v in obj.items():
            k_lower = str(k).lower()
            if any(term in k_lower for term in ("token", "password", "passwd", "secret", "api_key", "apikey", "credential")):
                res[k] = "[REDACTED_TOKEN]" if "token" in k_lower else "[REDACTED_SECRET]"
            else:
                res[k] = _redact_evidence_data(v)
        return res
    elif isinstance(obj, list):
        return [_redact_evidence_data(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(_redact_evidence_data(v) for v in obj)
    return obj


@dataclass
class EvidenceItem:
    evidence_id: str
    fact_type: str              # e.g., "file_sha256", "process_exit", "column_profile", "diff_computed"
    domain: str                 # "WORKSPACE" | "DATA_SCIENCE"
    source: str                 # File path, command string, or dataset identifier
    observed_data: Any
    confidence: EvidenceConfidence = EvidenceConfidence.OBSERVED
    task_id: Optional[str] = None
    trace_id: Optional[str] = None
    step_id: Optional[str] = None
    limitations: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "task_id": self.task_id,
            "trace_id": self.trace_id,
            "step_id": self.step_id,
            "fact_type": self.fact_type,
            "domain": self.domain,
            "source": self.source,
            "observed_data": self.observed_data,
            "confidence": self.confidence.value,
            "limitations": self.limitations,
            "timestamp": self.timestamp,
        }


class EvidenceLedger:
    """Task-scoped ledger collecting immutable factual evidence throughout execution."""
    def __init__(self, task_id: str, trace_id: Optional[str] = None):
        self.task_id = task_id
        self.trace_id = trace_id or f"trace_{task_id.replace('task_', '')}"
        self._items: List[EvidenceItem] = []

    def record(
        self,
        fact_type: str,
        domain: str,
        source: str,
        observed_data: Any,
        confidence: EvidenceConfidence = EvidenceConfidence.OBSERVED,
        limitations: Optional[str] = None,
        step_id: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> EvidenceItem:
        import uuid
        item = EvidenceItem(
            evidence_id=f"evi_{uuid.uuid4().hex[:8]}",
            task_id=self.task_id,
            trace_id=trace_id or self.trace_id,
            step_id=step_id,
            fact_type=fact_type,
            domain=domain,
            source=redact_secrets(source) if source else "",
            observed_data=_redact_evidence_data(observed_data),
            confidence=confidence,
            limitations=limitations,
        )
        self._items.append(item)
        return item

    def get_items(self) -> List[EvidenceItem]:
        return list(self._items)

    def export_summary(self) -> List[Dict[str, Any]]:
        return [item.to_dict() for item in self._items]
