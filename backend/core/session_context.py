"""Per-session isolation for shared registries.

The workspace and dataset registries are process-wide singletons. Concurrent
Copilot sessions, subagent workers, and auto-resolution each want their own
"active workspace/dataset" without clobbering one another. Callers wrap their
scope in :func:`use_session`; registry reads/writes made inside the scope see
the session's state, while global state stays untouched for everyone else.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Iterator, Optional

_workspace_session: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "datapilot_workspace_session", default=None
)


def current_session() -> Optional[str]:
    return _workspace_session.get()


def set_session(session_id: Optional[str]):
    return _workspace_session.set(str(session_id) if session_id else None)


def reset_session(token) -> None:
    try:
        _workspace_session.reset(token)
    except ValueError:
        # Token escaped its originating context (e.g. worker-thread copy); fail safe.
        _workspace_session.set(None)


@contextmanager
def use_session(session_id: Optional[str]) -> Iterator[None]:
    token = set_session(session_id)
    try:
        yield
    finally:
        reset_session(token)
