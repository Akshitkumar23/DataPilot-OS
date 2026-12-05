"""
DataPilot OS — Persistent Local Chat Thread Store.
Stores Copilot conversation threads locally in SQLite (WAL mode) under `.datapilot/chat_threads.db`.
Thread-safe via `threading.RLock()` and injectable `db_path` for isolated testing.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

_DEFAULT_THREADS_DB = ".datapilot/chat_threads.db"


class ChatThreadStore:
    """Thread-safe SQLite (WAL) store for persistent Copilot chat threads."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        self._db_path_override: Optional[Path] = (
            Path(db_path).expanduser().resolve() if db_path is not None else None
        )
        self._lock = threading.RLock()
        self._initialized_paths: set[str] = set()
        if self._db_path_override is not None:
            with self._lock:
                with contextlib.closing(self._connect()):
                    pass

    @property
    def db_path(self) -> Path:
        if self._db_path_override is not None:
            return self._db_path_override
        env_path = os.getenv("DATAPILOT_CHAT_THREADS_DB", "").strip()
        return Path(env_path or _DEFAULT_THREADS_DB).expanduser().resolve()

    def _connect(self) -> sqlite3.Connection:
        target = self.db_path
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 10000")
        key = str(target)
        if key not in self._initialized_paths:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_threads (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    dataset_id TEXT,
                    dataset_name TEXT,
                    workspace_path TEXT,
                    model TEXT,
                    messages_json TEXT NOT NULL,
                    message_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_threads_updated ON chat_threads(updated_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_threads_dataset ON chat_threads(dataset_id, updated_at DESC)"
            )
            conn.commit()
            self._initialized_paths.add(key)
        return conn

    @staticmethod
    def _validate_thread_id(thread_id: Any) -> str:
        if not isinstance(thread_id, str):
            raise ValueError("thread_id must be a non-empty string.")
        cleaned = thread_id.strip()
        if not cleaned or "\x00" in cleaned or len(cleaned) > 255:
            raise ValueError("thread_id must be 1-255 characters and cannot be empty.")
        return cleaned

    @staticmethod
    def _validate_title(title: Any) -> str:
        if not isinstance(title, str):
            raise ValueError("title must be a non-empty string.")
        cleaned = title.strip()
        if not cleaned or "\x00" in cleaned:
            raise ValueError("title must be a non-empty string.")
        return cleaned[:500]

    @staticmethod
    def _row_to_summary(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "thread_id": row["thread_id"],
            "title": row["title"],
            "dataset_id": row["dataset_id"],
            "dataset_name": row["dataset_name"],
            "workspace_path": row["workspace_path"],
            "model": row["model"],
            "message_count": int(row["message_count"] or 0),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_threads(
        self,
        dataset_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        try:
            eff_limit = max(1, min(int(limit), 500))
        except (TypeError, ValueError) as exc:
            raise ValueError("limit must be a positive integer.") from exc

        clean_ds = str(dataset_id).strip() if dataset_id is not None and str(dataset_id).strip() else None
        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                if clean_ds is not None:
                    rows = conn.execute(
                        """
                        SELECT thread_id, title, dataset_id, dataset_name, workspace_path,
                               model, message_count, created_at, updated_at
                        FROM chat_threads
                        WHERE dataset_id = ?
                        ORDER BY updated_at DESC, rowid DESC
                        LIMIT ?
                        """,
                        (clean_ds, eff_limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT thread_id, title, dataset_id, dataset_name, workspace_path,
                               model, message_count, created_at, updated_at
                        FROM chat_threads
                        ORDER BY updated_at DESC, rowid DESC
                        LIMIT ?
                        """,
                        (eff_limit,),
                    ).fetchall()
                return [self._row_to_summary(r) for r in rows]

    def get_thread(self, thread_id: str) -> Optional[Dict[str, Any]]:
        if not isinstance(thread_id, str) or not thread_id.strip() or "\x00" in thread_id:
            return None
        clean_id = thread_id.strip()
        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                row = conn.execute(
                    """
                    SELECT thread_id, title, dataset_id, dataset_name, workspace_path,
                           model, messages_json, message_count, created_at, updated_at
                    FROM chat_threads
                    WHERE thread_id = ?
                    """,
                    (clean_id,),
                ).fetchone()
                if row is None:
                    return None
                messages = json.loads(row["messages_json"])
                if not isinstance(messages, list):
                    raise ValueError(f"Corrupt messages_json for thread '{clean_id}'.")
                record = self._row_to_summary(row)
                record["messages"] = messages
                return record

    def upsert_thread(
        self,
        thread_id: str,
        title: str,
        messages: List[Dict[str, Any]],
        dataset_id: Optional[str] = None,
        dataset_name: Optional[str] = None,
        workspace_path: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_id = self._validate_thread_id(thread_id)
        clean_title = self._validate_title(title)
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ValueError("messages must be a list of message objects.")

        messages_json = json.dumps(messages, ensure_ascii=False, default=str)
        msg_count = len(messages)
        now = datetime.now(timezone.utc).isoformat()

        clean_ds = str(dataset_id).strip() if isinstance(dataset_id, str) and dataset_id.strip() else None
        clean_ds_name = str(dataset_name).strip() if isinstance(dataset_name, str) and dataset_name.strip() else None
        clean_ws = str(workspace_path).strip() if isinstance(workspace_path, str) and workspace_path.strip() else None
        clean_model = str(model).strip() if isinstance(model, str) and model.strip() else None

        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                conn.execute(
                    """
                    INSERT INTO chat_threads (
                        thread_id, title, dataset_id, dataset_name, workspace_path,
                        model, messages_json, message_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(thread_id) DO UPDATE SET
                        title = excluded.title,
                        dataset_id = excluded.dataset_id,
                        dataset_name = excluded.dataset_name,
                        workspace_path = excluded.workspace_path,
                        model = excluded.model,
                        messages_json = excluded.messages_json,
                        message_count = excluded.message_count,
                        updated_at = excluded.updated_at
                    """,
                    (
                        clean_id,
                        clean_title,
                        clean_ds,
                        clean_ds_name,
                        clean_ws,
                        clean_model,
                        messages_json,
                        msg_count,
                        now,
                        now,
                    ),
                )
                conn.commit()
            saved = self.get_thread(clean_id)
            if saved is None:
                raise RuntimeError(f"Failed to retrieve persisted thread '{clean_id}'.")
            return saved

    def delete_thread(self, thread_id: str) -> bool:
        if not isinstance(thread_id, str) or not thread_id.strip() or "\x00" in thread_id:
            return False
        clean_id = thread_id.strip()
        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                cur = conn.execute("DELETE FROM chat_threads WHERE thread_id = ?", (clean_id,))
                conn.commit()
                return cur.rowcount > 0


chat_thread_store = ChatThreadStore()
