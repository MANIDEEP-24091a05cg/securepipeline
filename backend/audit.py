"""Audit logger storing non-sensitive metadata in SQLite."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AuditLogger:
    """Append-only SQLite audit log that never stores raw sensitive values."""

    def __init__(self, db_path: Path) -> None:
        """Initialize the audit_logs table in SQLite."""
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured for safe concurrent access."""
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Create the audit_logs table if it does not already exist."""
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        entity_types TEXT NOT NULL,
                        tokens TEXT NOT NULL,
                        entity_count INTEGER NOT NULL,
                        provider TEXT,
                        mode TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_audit_session
                    ON audit_logs (session_id, id)
                    """
                )

    def log_event(
        self,
        session_id: str,
        event_type: str,
        entities: Sequence[dict[str, str]],
        provider: str | None = None,
        mode: str | None = None,
    ) -> None:
        """Record an audit entry containing only timestamps, types, tokens, counts, and provider."""
        # Extract strictly type and token so raw values can never enter the audit log.
        tokens = [str(item["token"]) for item in entities if "token" in item]
        entity_types = list(
            dict.fromkeys(str(item["type"]) for item in entities if "type" in item)
        )
        now = datetime.now(timezone.utc).isoformat()

        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO audit_logs (
                        timestamp, session_id, event_type,
                        entity_types, tokens, entity_count, provider, mode
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        session_id,
                        event_type,
                        json.dumps(entity_types),
                        json.dumps(tokens),
                        len(tokens),
                        provider,
                        mode,
                    ),
                )

    def get_session_audit(self, session_id: str) -> list[dict[str, Any]]:
        """Return chronological audit records for the given session_id."""
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, session_id, event_type,
                       entity_types, tokens, entity_count, provider, mode
                FROM audit_logs
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

        return [
            {
                "id": row["id"],
                "timestamp": row["timestamp"],
                "session_id": row["session_id"],
                "event_type": row["event_type"],
                "entity_types": json.loads(row["entity_types"]),
                "tokens": json.loads(row["tokens"]),
                "entity_count": row["entity_count"],
                "provider": row["provider"],
                "mode": row["mode"],
            }
            for row in rows
        ]
