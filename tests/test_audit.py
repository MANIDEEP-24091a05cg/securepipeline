"""Unit tests for the non-sensitive SQLite audit logger."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from cryptography.fernet import Fernet

from backend.audit import AuditLogger
from backend.vault import Vault


def test_audit_records_metadata_without_raw_values(tmp_path: Path) -> None:
    """Audit log stores only types, tokens, counts, provider, mode, and timestamps."""
    db_path = tmp_path / "gateway.db"
    audit = AuditLogger(db_path)

    audit.log_event(
        session_id="sess-1",
        event_type="chat",
        entities=[
            {"type": "PERSON", "token": "[[PERSON_1]]", "value": "SECRET_SHOULD_NOT_PERSIST"},
            {"type": "AMOUNT", "token": "[[AMOUNT_1]]"},
            {"type": "PERSON", "token": "[[PERSON_2]]"},
        ],
        provider="gemini",
        mode="finance",
    )

    records = audit.get_session_audit("sess-1")
    assert len(records) == 1
    rec = records[0]
    assert rec["session_id"] == "sess-1"
    assert rec["event_type"] == "chat"
    assert rec["entity_types"] == ["PERSON", "AMOUNT"]
    assert rec["tokens"] == ["[[PERSON_1]]", "[[AMOUNT_1]]", "[[PERSON_2]]"]
    assert rec["entity_count"] == 3
    assert rec["provider"] == "gemini"
    assert rec["mode"] == "finance"

    # Confirm the forbidden raw field never hit SQLite.
    conn = sqlite3.connect(db_path)
    try:
        raw_dump = str(conn.execute("SELECT * FROM audit_logs").fetchall())
    finally:
        conn.close()
    assert "SECRET_SHOULD_NOT_PERSIST" not in raw_dump


def test_audit_records_survive_vault_session_deletion(tmp_path: Path) -> None:
    """Deleting a session in Vault must not remove audit records."""
    db_path = tmp_path / "gateway.db"
    vault = Vault(db_path, Fernet.generate_key().decode("utf-8"))
    audit = AuditLogger(db_path)

    sid = vault.create_session()
    token, _ = vault.get_or_create_token(sid, "EMAIL_ADDRESS", "fake.user@example.com")
    audit.log_event(
        session_id=sid,
        event_type="chat",
        entities=[{"type": "EMAIL_ADDRESS", "token": token}],
        provider="groq",
        mode="general",
    )

    assert vault.delete_session(sid) is True
    records = audit.get_session_audit(sid)
    assert len(records) == 1
    assert records[0]["tokens"] == ["[[EMAIL_ADDRESS_1]]"]
