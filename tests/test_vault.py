"""Unit tests for the encrypted SQLite vault."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

from backend.vault import Vault


@pytest.fixture()
def vault_key() -> str:
    """Generate an ephemeral Fernet key for fake test data."""
    return Fernet.generate_key().decode("utf-8")


def test_vault_encrypts_values_and_increments_per_type(tmp_path: Path, vault_key: str) -> None:
    """Tokens increment per type per session and raw values are never stored plaintext in SQLite."""
    db_path = tmp_path / "vault.db"
    vault = Vault(db_path, vault_key)
    sid = vault.create_session()

    t1, new1 = vault.get_or_create_token(sid, "PERSON", "Aarav Mehta")
    t2, new2 = vault.get_or_create_token(sid, "PERSON", "Priya Nair")
    t3, new3 = vault.get_or_create_token(sid, "AMOUNT", "₹1,25,000.50")

    assert (t1, new1) == ("[[PERSON_1]]", True)
    assert (t2, new2) == ("[[PERSON_2]]", True)
    assert (t3, new3) == ("[[AMOUNT_1]]", True)

    # Verify raw sensitive text is encrypted in SQLite.
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT token, entity_type, encrypted_value FROM vault WHERE session_id = ?",
            (sid,),
        ).fetchall()
    finally:
        conn.close()

    assert len(rows) == 3
    joined_cipher = " ".join(r[2] for r in rows)
    assert "Aarav Mehta" not in joined_cipher
    assert "Priya Nair" not in joined_cipher
    assert "1,25,000.50" not in joined_cipher

    assert vault.get_value(sid, "[[PERSON_1]]") == "Aarav Mehta"
    assert vault.get_session_map(sid) == {
        "[[PERSON_1]]": "Aarav Mehta",
        "[[PERSON_2]]": "Priya Nair",
        "[[AMOUNT_1]]": "₹1,25,000.50",
    }


def test_vault_normalizes_values_and_persists_across_restarts(tmp_path: Path, vault_key: str) -> None:
    """Normalized equivalent values map to the same token across turns and Vault reloads."""
    db_path = tmp_path / "vault.db"
    vault1 = Vault(db_path, vault_key)
    sid = vault1.create_session()

    first, is_new_1 = vault1.get_or_create_token(sid, "PERSON", "Aarav   Mehta")
    second, is_new_2 = vault1.get_or_create_token(sid, "PERSON", "  aarav mehta ")

    assert first == "[[PERSON_1]]"
    assert is_new_1 is True
    assert second == "[[PERSON_1]]"
    assert is_new_2 is False

    # Simulate backend restart with a fresh Vault instance reading the same DB.
    vault2 = Vault(db_path, vault_key)
    third, is_new_3 = vault2.get_or_create_token(sid, "PERSON", "AARAV MEHTA")
    fourth, is_new_4 = vault2.get_or_create_token(sid, "PERSON", "Vikram Rao")

    assert (third, is_new_3) == ("[[PERSON_1]]", False)
    assert (fourth, is_new_4) == ("[[PERSON_2]]", True)


def test_vault_normalizes_ravi_kumar_variants_to_single_token(tmp_path: Path, vault_key: str) -> None:
    """Whitespace and case variants of 'Ravi Kumar' must resolve to a single token."""
    vault = Vault(tmp_path / "vault.db", vault_key)
    sid = vault.create_session()

    t1, new1 = vault.get_or_create_token(sid, "PERSON", "Ravi Kumar")
    t2, new2 = vault.get_or_create_token(sid, "PERSON", "ravi  kumar")
    t3, new3 = vault.get_or_create_token(sid, "PERSON", " RAVI KUMAR ")

    assert t1 == t2 == t3 == "[[PERSON_1]]"
    assert (new1, new2, new3) == (True, False, False)


def test_vault_same_value_in_two_sessions_gets_independent_tokens(
    tmp_path: Path, vault_key: str
) -> None:
    """Two sessions storing the same value must maintain isolated token mappings."""
    vault = Vault(tmp_path / "vault.db", vault_key)
    s1 = vault.create_session()
    s2 = vault.create_session()

    # Advance PERSON counter in s1 first so s1 and s2 assign different indices.
    vault.get_or_create_token(s1, "PERSON", "Other Person")
    tok_s1, _ = vault.get_or_create_token(s1, "PERSON", "Ravi Kumar")
    tok_s2, _ = vault.get_or_create_token(s2, "PERSON", "Ravi Kumar")

    assert tok_s1 == "[[PERSON_2]]"
    assert tok_s2 == "[[PERSON_1]]"
    assert vault.get_value(s1, "[[PERSON_1]]") == "Other Person"
    assert vault.get_value(s2, "[[PERSON_2]]") is None


def test_vault_session_isolation_and_deletion(tmp_path: Path, vault_key: str) -> None:
    """Sessions have independent counters and delete_session removes all session vault rows."""
    db_path = tmp_path / "vault.db"
    vault = Vault(db_path, vault_key)
    s1 = vault.create_session()
    s2 = vault.create_session()

    t_s1, _ = vault.get_or_create_token(s1, "PAN", "ABCDE1234F")
    t_s2, _ = vault.get_or_create_token(s2, "PAN", "ABCDE1234F")

    assert t_s1 == "[[PAN_1]]"
    assert t_s2 == "[[PAN_1]]"
    assert vault.session_exists(s1) is True

    tokens_meta = vault.list_session_tokens(s1)
    assert len(tokens_meta) == 1
    assert set(tokens_meta[0].keys()) == {"token", "entity_type", "created_at"}

    assert vault.delete_session(s1) is True
    assert vault.session_exists(s1) is False
    assert vault.get_session_map(s1) == {}
    # Other session remains intact.
    assert vault.get_value(s2, "[[PAN_1]]") == "ABCDE1234F"


def test_vault_rejects_invalid_key(tmp_path: Path) -> None:
    """Vault initialization must fail loudly if VAULT_KEY is missing or malformed."""
    with pytest.raises(ValueError):
        Vault(tmp_path / "vault.db", "")
    with pytest.raises(ValueError):
        Vault(tmp_path / "vault.db", "not-a-valid-fernet-key")
