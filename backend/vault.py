"""Encrypted per-session token vault backed by SQLite and Fernet."""

from __future__ import annotations

import re
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

TOKEN_PARSE_RE = re.compile(r"^\[\[([A-Z][A-Z0-9_]*)_(\d+)\]\]$")


def normalize_value(value: str) -> str:
    """Normalize an entity value for consistent per-session token mapping."""
    return " ".join(value.strip().split()).casefold()


def format_token(entity_type: str, index: int) -> str:
    """Format a canonical placeholder token such as [[PERSON_1]]."""
    clean_type = re.sub(r"[^A-Z0-9_]", "_", entity_type.strip().upper())
    return f"[[{clean_type}_{index}]]"


class Vault:
    """Thread-safe encrypted storage mapping session tokens to sensitive values."""

    def __init__(self, db_path: Path, vault_key: str) -> None:
        """Initialize the SQLite schema and Fernet cipher."""
        if not vault_key:
            raise ValueError("VAULT_KEY must be set to initialize the encrypted vault.")
        try:
            self._fernet = Fernet(vault_key.encode("utf-8"))
        except Exception as exc:
            raise ValueError("VAULT_KEY is not a valid Fernet key.") from exc

        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # Per-session caches populated lazily from SQLite so consistency survives restarts.
        self._norm_to_token: dict[str, dict[str, str]] = {}
        self._token_to_value: dict[str, dict[str, str]] = {}
        self._type_counters: dict[str, dict[str, int]] = {}
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured for safe concurrent use."""
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Create vault and session tables if they do not exist."""
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS vault (
                        session_id TEXT NOT NULL,
                        token TEXT NOT NULL,
                        entity_type TEXT NOT NULL,
                        encrypted_value TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (session_id, token)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_vault_session
                    ON vault (session_id)
                    """
                )

    def create_session(self, session_id: str | None = None) -> str:
        """Create and persist a new session ID, returning it."""
        sid = session_id or str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT OR IGNORE INTO sessions (session_id, created_at) VALUES (?, ?)",
                    (sid, now),
                )
        return sid

    def session_exists(self, session_id: str) -> bool:
        """Return True if the session has been registered or has vault entries."""
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ? LIMIT 1",
                (session_id,),
            ).fetchone()
            if row is not None:
                return True
            vault_row = conn.execute(
                "SELECT 1 FROM vault WHERE session_id = ? LIMIT 1",
                (session_id,),
            ).fetchone()
            return vault_row is not None

    def _ensure_session_loaded(self, session_id: str) -> None:
        """Load a session's encrypted mappings into the in-memory cache if not cached."""
        if session_id in self._token_to_value:
            return

        norm_map: dict[str, str] = {}
        token_map: dict[str, str] = {}
        counters: dict[str, int] = {}

        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT token, entity_type, encrypted_value
                FROM vault
                WHERE session_id = ?
                ORDER BY created_at ASC
                """,
                (session_id,),
            ).fetchall()

        for row in rows:
            token = row["token"]
            entity_type = row["entity_type"]
            raw_value = self._decrypt(row["encrypted_value"])
            token_map[token] = raw_value
            norm_map.setdefault(normalize_value(raw_value), token)

            match = TOKEN_PARSE_RE.match(token)
            if match:
                idx = int(match.group(2))
                counters[entity_type] = max(counters.get(entity_type, 0), idx)

        self._norm_to_token[session_id] = norm_map
        self._token_to_value[session_id] = token_map
        self._type_counters[session_id] = counters

    def _encrypt(self, plaintext: str) -> str:
        """Encrypt a plaintext string with Fernet."""
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")

    def _decrypt(self, ciphertext: str) -> str:
        """Decrypt a Fernet ciphertext string."""
        try:
            return self._fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
        except InvalidToken as exc:
            raise ValueError("Failed to decrypt vault entry; VAULT_KEY mismatch or corrupt data.") from exc

    def get_or_create_token(
        self, session_id: str, entity_type: str, raw_value: str
    ) -> tuple[str, bool]:
        """Return (token, is_new) for raw_value within session_id, persisting if new."""
        norm = normalize_value(raw_value)
        clean_type = re.sub(r"[^A-Z0-9_]", "_", entity_type.strip().upper())

        with self._lock:
            self._ensure_session_loaded(session_id)
            norm_map = self._norm_to_token[session_id]
            if norm in norm_map:
                return norm_map[norm], False

            counters = self._type_counters[session_id]
            next_idx = counters.get(clean_type, 0) + 1
            counters[clean_type] = next_idx
            token = format_token(clean_type, next_idx)

            now = datetime.now(timezone.utc).isoformat()
            encrypted = self._encrypt(raw_value)

            with closing(self._connect()) as conn:
                with conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO sessions (session_id, created_at) VALUES (?, ?)",
                        (session_id, now),
                    )
                    conn.execute(
                        """
                        INSERT INTO vault (session_id, token, entity_type, encrypted_value, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (session_id, token, clean_type, encrypted, now),
                    )

            norm_map[norm] = token
            self._token_to_value[session_id][token] = raw_value
            return token, True

    def get_value(self, session_id: str, token: str) -> str | None:
        """Return the decrypted raw value for token in session_id, or None if missing."""
        with self._lock:
            self._ensure_session_loaded(session_id)
            return self._token_to_value[session_id].get(token)

    def get_session_map(self, session_id: str) -> dict[str, str]:
        """Return a copy of {token: decrypted_value} for all tokens in session_id."""
        with self._lock:
            self._ensure_session_loaded(session_id)
            return dict(self._token_to_value[session_id])

    def list_session_tokens(self, session_id: str) -> list[dict[str, str]]:
        """Return token metadata (without raw values) for session_id."""
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT token, entity_type, created_at
                FROM vault
                WHERE session_id = ?
                ORDER BY created_at ASC
                """,
                (session_id,),
            ).fetchall()
        return [
            {
                "token": row["token"],
                "entity_type": row["entity_type"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def delete_session(self, session_id: str) -> bool:
        """Delete all vault rows and session metadata for session_id."""
        with self._lock:
            self._norm_to_token.pop(session_id, None)
            self._token_to_value.pop(session_id, None)
            self._type_counters.pop(session_id, None)

            with closing(self._connect()) as conn:
                with conn:
                    vault_cur = conn.execute(
                        "DELETE FROM vault WHERE session_id = ?",
                        (session_id,),
                    )
                    sess_cur = conn.execute(
                        "DELETE FROM sessions WHERE session_id = ?",
                        (session_id,),
                    )
                    return (vault_cur.rowcount + sess_cur.rowcount) > 0
