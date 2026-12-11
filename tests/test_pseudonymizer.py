"""Unit tests for overlap resolution, sanitization, leak checking, and restoration."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from cryptography.fernet import Fernet

from backend.audit import AuditLogger
from backend.pseudonymizer import DetectionSpan, Pseudonymizer, resolve_overlaps
from backend.vault import Vault


def _make_pseudonymizer(tmp_path: Path) -> tuple[Vault, Pseudonymizer]:
    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    return vault, Pseudonymizer(vault, leak_check_threshold=0.6)


def test_resolve_overlaps_prefers_score_then_length_and_respects_protected() -> None:
    """Overlap resolution keeps higher score, longer span on ties, and protected spans always win."""
    spans = [
        # Protected legal span [0, 11) "Section 420"
        DetectionSpan(start=0, end=11, entity_type="LEGAL_REF", score=0.5, protected=True),
        # Overlapping detection inside protected span must be dropped
        DetectionSpan(start=8, end=11, entity_type="BANK_ACCOUNT", score=0.99, protected=False),
        # Tie on score -> longer span [15, 30) wins over [15, 22)
        DetectionSpan(start=15, end=22, entity_type="PERSON", score=0.85),
        DetectionSpan(start=15, end=30, entity_type="PERSON", score=0.85),
        # Higher score wins over longer span: [35, 42) score 0.95 beats [32, 45) score 0.70
        DetectionSpan(start=32, end=45, entity_type="LOCATION", score=0.70),
        DetectionSpan(start=35, end=42, entity_type="PAN", score=0.95),
    ]

    resolved = resolve_overlaps(spans, text_length=60)
    assert resolved == [
        DetectionSpan(start=15, end=30, entity_type="PERSON", score=0.85),
        DetectionSpan(start=35, end=42, entity_type="PAN", score=0.95),
    ]


def test_sanitize_and_tolerant_restore(tmp_path: Path, caplog) -> None:
    """Sanitize masks entities consistently and restore tolerates whitespace/case variations."""
    vault, pseudo = _make_pseudonymizer(tmp_path)
    sid = vault.create_session()

    text = "Pay Aarav Mehta Rs. 5,000 and email aarav mehta? No, send to Aarav   Mehta."

    def stub_detector(sample: str) -> list[DetectionSpan]:
        hits: list[DetectionSpan] = []
        for needle, etype in [
            ("Aarav Mehta", "PERSON"),
            ("Aarav   Mehta", "PERSON"),
            ("Rs. 5,000", "AMOUNT"),
        ]:
            idx = sample.find(needle)
            if idx != -1:
                hits.append(DetectionSpan(idx, idx + len(needle), etype, 0.9))
        return hits

    result = pseudo.sanitize(sid, text, stub_detector)

    assert "Aarav" not in result.sanitized_text
    assert "Rs. 5,000" not in result.sanitized_text
    assert result.sanitized_text.count("[[PERSON_1]]") == 2
    assert "[[AMOUNT_1]]" in result.sanitized_text
    assert [e.to_dict() for e in result.entities] == [
        {"type": "PERSON", "token": "[[PERSON_1]]"},
        {"type": "AMOUNT", "token": "[[AMOUNT_1]]"},
    ]

    # LLM responds with messy spacing/casing and one hallucinated unknown token.
    llm_output = "Send [[ amount_1 ]] to [[  PERSON _ 1 ]] and copy [[UNKNOWN_9]]."
    with caplog.at_level(logging.WARNING):
        restored = pseudo.restore(sid, llm_output)

    assert restored == "Send Rs. 5,000 to Aarav Mehta and copy [[UNKNOWN_9]]."
    assert "[[UNKNOWN_9]]" in caplog.text


def test_sanitize_leak_check_catches_residual_high_score_entity(tmp_path: Path) -> None:
    """Second-pass leak check masks entities >= 0.6 that survived pass 1 and ignores < 0.6."""
    vault, pseudo = _make_pseudonymizer(tmp_path)
    sid = vault.create_session()

    text = "Contact Bob at SECRET_TOK_999 or note lowconf."
    calls = {"count": 0}

    def two_pass_detector(sample: str) -> list[DetectionSpan]:
        calls["count"] += 1
        if calls["count"] == 1:
            idx = sample.find("Bob")
            return [DetectionSpan(idx, idx + 3, "PERSON", 0.9)] if idx != -1 else []

        # Pass 2 (leak check): finds SECRET_TOK_999 (>= 0.6) and lowconf (< 0.6)
        spans: list[DetectionSpan] = []
        sec_idx = sample.find("SECRET_TOK_999")
        if sec_idx != -1:
            spans.append(DetectionSpan(sec_idx, sec_idx + len("SECRET_TOK_999"), "API_KEY", 0.75))
        low_idx = sample.find("lowconf")
        if low_idx != -1:
            spans.append(DetectionSpan(low_idx, low_idx + len("lowconf"), "PERSON", 0.45))
        return spans

    result = pseudo.sanitize(sid, text, two_pass_detector)

    assert calls["count"] == 2
    assert result.sanitized_text == "Contact [[PERSON_1]] at [[API_KEY_1]] or note lowconf."
    assert [e.to_dict() for e in result.entities] == [
        {"type": "PERSON", "token": "[[PERSON_1]]"},
        {"type": "API_KEY", "token": "[[API_KEY_1]]"},
    ]


def test_same_value_gets_same_token_across_three_sanitize_calls(tmp_path: Path) -> None:
    """Three separate sanitize() calls in one session reuse the same token for normalized matches."""
    vault, pseudo = _make_pseudonymizer(tmp_path)
    sid = vault.create_session()

    def detector(sample: str) -> list[DetectionSpan]:
        for candidate in ("Ravi Kumar", "ravi  kumar", " RAVI KUMAR "):
            idx = sample.find(candidate)
            if idx != -1:
                return [DetectionSpan(idx, idx + len(candidate), "PERSON", 0.9)]
        return []

    r1 = pseudo.sanitize(sid, "Client is Ravi Kumar.", detector)
    r2 = pseudo.sanitize(sid, "Follow up with ravi  kumar tomorrow.", detector)
    r3 = pseudo.sanitize(sid, "Invoice for RAVI KUMAR approved.", detector)

    assert r1.sanitized_text == "Client is [[PERSON_1]]."
    assert r2.sanitized_text == "Follow up with [[PERSON_1]] tomorrow."
    assert r3.sanitized_text == "Invoice for [[PERSON_1]] approved."
    assert r1.entities[0].token == r2.entities[0].token == r3.entities[0].token == "[[PERSON_1]]"


def test_restore_handles_person_1_and_person_10_without_collision(tmp_path: Path) -> None:
    """Restoration must distinguish [[PERSON_1]] from [[PERSON_10]] and tolerate spacing/case."""
    vault, pseudo = _make_pseudonymizer(tmp_path)
    sid = vault.create_session()

    for idx in range(1, 11):
        vault.get_or_create_token(sid, "PERSON", f"Fake User {idx}")

    restored = pseudo.restore(
        sid,
        "First: [[PERSON_1]], Tenth: [[PERSON_10]], Tolerant: [[ person_1 ]], Missing: [[PERSON_99]].",
    )

    assert (
        restored
        == "First: Fake User 1, Tenth: Fake User 10, Tolerant: Fake User 1, Missing: [[PERSON_99]]."
    )


def test_restore_is_scoped_to_session_id(tmp_path: Path) -> None:
    """Tokens belonging to one session must never be restored when restoring for another session."""
    vault, pseudo = _make_pseudonymizer(tmp_path)
    s1 = vault.create_session()
    s2 = vault.create_session()

    vault.get_or_create_token(s1, "PERSON", "Ravi Kumar")
    vault.get_or_create_token(s1, "AMOUNT", "₹99,000")
    vault.get_or_create_token(s2, "PERSON", "Neha Verma")

    # [[PERSON_1]] maps to s2's own value; [[AMOUNT_1]] belongs only to s1 and stays untouched.
    restored_s2 = pseudo.restore(s2, "User [[PERSON_1]] owes [[AMOUNT_1]].")
    assert restored_s2 == "User Neha Verma owes [[AMOUNT_1]]."


def test_no_raw_values_leak_to_sanitized_text_database_or_logs(tmp_path: Path, caplog) -> None:
    """Raw sensitive values must not appear in sanitized output, any DB table, or logs."""
    db_path = tmp_path / "gateway.db"
    vault = Vault(db_path, Fernet.generate_key().decode("utf-8"))
    audit = AuditLogger(db_path)
    pseudo = Pseudonymizer(vault, leak_check_threshold=0.6)
    sid = vault.create_session()

    secret_name = "Ravi Kumar"
    secret_pan = "ABCDE1234F"
    raw_prompt = f"Check PAN {secret_pan} for {secret_name}."

    def detector(sample: str) -> list[DetectionSpan]:
        spans: list[DetectionSpan] = []
        for val, etype in ((secret_pan, "PAN"), (secret_name, "PERSON")):
            idx = sample.find(val)
            if idx != -1:
                spans.append(DetectionSpan(idx, idx + len(val), etype, 0.95))
        return spans

    with caplog.at_level(logging.DEBUG):
        sanitized = pseudo.sanitize(sid, raw_prompt, detector)
        audit.log_event(
            session_id=sid,
            event_type="chat",
            entities=[e.to_dict() for e in sanitized.entities],
            provider="gemini",
            mode="general",
        )
        # Also trigger warning path in restore()
        _ = pseudo.restore(sid, "Reply for [[PERSON_1]] and [[UNKNOWN_42]].")

    assert secret_name not in sanitized.sanitized_text
    assert secret_pan not in sanitized.sanitized_text
    assert secret_name not in caplog.text
    assert secret_pan not in caplog.text

    conn = sqlite3.connect(db_path)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        all_db_text = " ".join(
            str(conn.execute(f"SELECT * FROM {table}").fetchall())
            for table in tables
        )
    finally:
        conn.close()

    assert secret_name not in all_db_text
    assert secret_pan not in all_db_text
