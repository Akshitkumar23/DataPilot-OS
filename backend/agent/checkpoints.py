"""Removed RAM checkpoint compatibility shim.

Workspace mutations are protected by the durable effect journal.  Keeping an
independent in-memory rollback system would make restart behavior misleading.
"""

from __future__ import annotations

from typing import Any


class WorkspaceCheckpointStore:
    def _removed(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("RAM checkpoints were removed; use the durable effect journal.")

    capture = has_checkpoint = summarize = undo_run = _removed
