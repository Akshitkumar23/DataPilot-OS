"""Safe, target-bound Windows desktop automation primitives."""

from .contracts import (
    Bounds,
    DesktopAction,
    DesktopEvidence,
    DesktopObservation,
    DesktopSelector,
    DesktopWindowRef,
)
from .policy import DesktopLease, DesktopPolicy, PolicyDecision

__all__ = [
    "Bounds",
    "DesktopAction",
    "DesktopEvidence",
    "DesktopLease",
    "DesktopObservation",
    "DesktopPolicy",
    "DesktopSelector",
    "DesktopWindowRef",
    "PolicyDecision",
]
