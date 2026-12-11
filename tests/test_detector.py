"""Tests for custom recognizers, domain modes, legal protected spans, and detector + pseudonymizer."""

from __future__ import annotations

from pathlib import Path

import pytest
import spacy
from cryptography.fernet import Fernet

from backend.detector import DomainMode, SensitiveDataDetector
from backend.pseudonymizer import Pseudonymizer, resolve_overlaps
from backend.recognizers import compute_verhoeff_check_digit, is_valid_verhoeff
from backend.vault import Vault

_TEST_SPACY_MODEL = (
    "en_core_web_lg" if spacy.util.is_package("en_core_web_lg") else "en_core_web_sm"
)


@pytest.fixture(scope="module")
def detector() -> SensitiveDataDetector:
    """Load spaCy + Presidio once for the detector test module (prefers en_core_web_lg)."""
    return SensitiveDataDetector(
        internal_domains=("acme.test",),
        spacy_model=_TEST_SPACY_MODEL,
        load_gliner=False,
    )


def _detected_types(detector: SensitiveDataDetector, text: str, mode: DomainMode = DomainMode.GENERAL) -> set[str]:
    spans = resolve_overlaps(detector.detect(text, mode=mode), text_length=len(text))
    return {s.entity_type for s in spans}


def _make_fake_aadhaar(prefix11: str) -> str:
    """Build a synthetic 12-digit number with a valid Verhoeff check digit."""
    return prefix11 + compute_verhoeff_check_digit(prefix11)


def _make_invalid_aadhaar(prefix11: str) -> str:
    """Build a synthetic 12-digit number guaranteed to fail Verhoeff."""
    valid_digit = int(compute_verhoeff_check_digit(prefix11))
    bad_digit = (valid_digit + 1) % 10
    return f"{prefix11}{bad_digit}"


def test_aadhaar_verhoeff_valid_and_invalid(detector: SensitiveDataDetector) -> None:
    """Valid Verhoeff Aadhaar numbers are detected; invalid checksums and invoice numbers are not."""
    valid_1 = _make_fake_aadhaar("23456789012")
    valid_2_raw = _make_fake_aadhaar("98765432101")
    valid_2_grouped = f"{valid_2_raw[:4]} {valid_2_raw[4:8]} {valid_2_raw[8:]}"

    assert is_valid_verhoeff(valid_1) is True
    assert is_valid_verhoeff(valid_2_raw) is True
    assert "AADHAAR" in _detected_types(detector, f"Aadhaar: {valid_1}")
    assert "AADHAAR" in _detected_types(detector, f"UIDAI {valid_2_grouped}")

    # Invalid leading digit (starts with 1) and invalid checksum
    bad_lead = _make_fake_aadhaar("12345678901")
    bad_invoice_no = _make_invalid_aadhaar("34567890123")
    assert is_valid_verhoeff(bad_invoice_no) is False
    assert "AADHAAR" not in _detected_types(detector, f"Aadhaar: {bad_lead}")
    assert "AADHAAR" not in _detected_types(detector, f"Invoice No: {bad_invoice_no}")


@pytest.mark.parametrize(
    ("entity_type", "valid_samples", "invalid_samples"),
    [
        (
            "PAN",
            ("PAN: ABCDE1234F", "Tax ID PQRST9876K"),
            ("Code 12345ABCD6", "Ref ABCD12345F"),
        ),
        (
            "GSTIN",
            ("GSTIN 27ABCDE1234F1Z5", "Tax invoice 29XYZAB5678C2ZA"),
            ("GST 27ABCDE1234F1X5", "ID 99ABC1234F1Z5"),
        ),
        (
            "IFSC",
            ("IFSC SBIN0001234", "Branch code HDFC0009876"),
            ("Code SBIN1001234", "Code SBI0001234"),
        ),
        (
            "UPI_ID",
            ("Pay via UPI rahul.k@okicici", "VPA 9876543210@ybl"),
            ("Email rahul@example.com", "Short a@okicici"),
        ),
        (
            "IN_PHONE",
            ("Call +91-9876543210", "Mobile: 8765432109"),
            ("Ref 5123456789", "Short 987654321"),
        ),
        (
            "BANK_ACCOUNT",
            ("Account No: 123456789012", "A/C 987654321"),
            ("Order Ref 123456789012", "Account No: 12345678"),
        ),
        (
            "AMOUNT",
            ("Total ₹1,25,000.50", "Fee Rs. 500", "Paid $1,200.00", "Amount 45000 INR"),
            ("Count 500", "Currency INR only"),
        ),
        (
            "API_KEY",
            ("aws=AKIAIOSFODNN7EXAMPLE", "key=sk-proj-fakeTestKey9876543210", "ghp_FakeToken1234567890abcdef1234", "AIzaSyFakeGoogleApiKey1234567890123"),
            ("AKIA1234", "sk-short"),
        ),
        (
            "SECRET",
            (
                "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJmYWtlIn0.dGVzdHNpZ25hdHVyZQ",
                'db_password = "xK9#mP2vL7qR4zN1"',
            ),
            (
                'db_password = "placeholder"',
                "postgres://fakeuser@db.example.com/app",
            ),
        ),
        (
            "MEDICAL_RECORD_NO",
            ("MRN: MRN-2025-88412", "Patient ID: 9948210"),
            ("Batch 9948210", "MRN: 123"),
        ),
        (
            "INTERNAL_HOSTNAME",
            ("Host db-prod.corp.internal", "Service api.acme.test"),
            ("Public site example.com", "Local localhost"),
        ),
    ],
)
def test_custom_entity_valid_and_invalid_examples(
    detector: SensitiveDataDetector,
    entity_type: str,
    valid_samples: tuple[str, ...],
    invalid_samples: tuple[str, ...],
) -> None:
    """Each custom recognizer must detect >=2 valid samples and ignore >=2 invalid samples."""
    for sample in valid_samples:
        assert entity_type in _detected_types(detector, sample), f"Expected {entity_type} in {sample!r}"
    for sample in invalid_samples:
        assert entity_type not in _detected_types(detector, sample), f"Unexpected {entity_type} in {sample!r}"


def test_ordinary_email_is_not_detected_as_upi_id(detector: SensitiveDataDetector) -> None:
    """Ordinary email addresses must be detected as EMAIL_ADDRESS and never UPI_ID."""
    types = _detected_types(detector, "Send receipt to priya.sharma@example.com for UPI check.")
    assert "EMAIL_ADDRESS" in types
    assert "UPI_ID" not in types


def test_legal_mode_preserves_statutes_citations_and_non_dob_dates(
    detector: SensitiveDataDetector, tmp_path: Path
) -> None:
    """Legal citations, sections, and notice deadlines stay unmasked while PII and DOB are masked."""
    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    pseudo = Pseudonymizer(vault)
    sid = vault.create_session()

    legal_text = (
        "Notice issued on 15/03/2026 to Vikram Rao (DOB: 14/07/1988) under "
        "Section 138 of the Negotiable Instruments Act, 1881 read with IPC and Order VII Rule 11. "
        "Relied on (2019) 5 SCC 123 and AIR 1973 SC 1461. Reply within 15 days by 30/03/2026."
    )

    result = pseudo.sanitize(
        sid,
        legal_text,
        lambda s: detector.detect(s, mode=DomainMode.LEGAL),
    )

    assert "Section 138 of the Negotiable Instruments Act, 1881" in result.sanitized_text
    assert "Order VII Rule 11" in result.sanitized_text
    assert "(2019) 5 SCC 123" in result.sanitized_text
    assert "AIR 1973 SC 1461" in result.sanitized_text
    assert "15/03/2026" in result.sanitized_text
    assert "30/03/2026" in result.sanitized_text
    assert "Vikram Rao" not in result.sanitized_text
    assert "14/07/1988" not in result.sanitized_text


def test_code_mode_masks_secrets_ips_hostnames_and_keeps_identifiers(
    detector: SensitiveDataDetector, tmp_path: Path
) -> None:
    """Code mode catches sk- keys, postgres DSNs, private IPs, and internal hosts without mangling code."""
    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    pseudo = Pseudonymizer(vault)
    sid = vault.create_session()

    code_snippet = (
        "def calculatePremium(clientName: str, baseRate: float) -> float:\n"
        "    # Contact Alice on 2026-01-15 in Mumbai\n"
        '    openai_key = "sk-proj-fakeCodeKey1234567890"\n'
        '    dsn = "postgres://fakeuser:FakePass99@db-prod.corp.internal:5432/billing"\n'
        '    internal_ip = "10.24.18.9"\n'
        '    local_url = "http://localhost:8000"\n'
        '    loopback = "127.0.0.1"\n'
        "    return baseRate * 1.18\n"
    )

    result = pseudo.sanitize(
        sid,
        code_snippet,
        lambda s: detector.detect(s, mode=DomainMode.CODE),
    )

    assert "calculatePremium" in result.sanitized_text
    assert "clientName" in result.sanitized_text
    assert "Alice" in result.sanitized_text  # PERSON disabled in code mode
    assert "Mumbai" in result.sanitized_text  # LOCATION disabled in code mode
    assert "2026-01-15" in result.sanitized_text  # DATE_TIME disabled in code mode
    assert "localhost" in result.sanitized_text
    assert "127.0.0.1" in result.sanitized_text
    assert "sk-proj-fakeCodeKey1234567890" not in result.sanitized_text
    assert "postgres://fakeuser:FakePass99@db-prod.corp.internal:5432/billing" not in result.sanitized_text
    assert "10.24.18.9" not in result.sanitized_text


def test_medical_mode_masks_identity_and_mrn_but_keeps_clinical_terms(
    detector: SensitiveDataDetector, tmp_path: Path
) -> None:
    """Medical mode masks patient identity and MRN while keeping diagnoses and medications."""
    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    pseudo = Pseudonymizer(vault)
    sid = vault.create_session()

    note = (
        "Patient Priya Nair (MRN: MRN-2025-88412, DOB: 05/04/1990) "
        "diagnosed with hypertension and type 2 diabetes; prescribed metformin 500mg and amlodipine 5mg; "
        "complains of persistent fatigue."
    )

    result = pseudo.sanitize(
        sid,
        note,
        lambda s: detector.detect(s, mode=DomainMode.MEDICAL),
    )

    assert "Priya Nair" not in result.sanitized_text
    assert "MRN-2025-88412" not in result.sanitized_text
    assert "05/04/1990" not in result.sanitized_text
    assert "hypertension" in result.sanitized_text
    assert "type 2 diabetes" in result.sanitized_text
    assert "metformin" in result.sanitized_text
    assert "amlodipine" in result.sanitized_text
    assert "persistent fatigue" in result.sanitized_text


def test_end_to_end_detector_and_pseudonymizer_on_fake_invoice(
    detector: SensitiveDataDetector, tmp_path: Path
) -> None:
    """End-to-end sanitization + restoration on a fake invoice leaves zero raw PII in sanitized text."""
    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    pseudo = Pseudonymizer(vault)
    sid = vault.create_session()

    fake_aadhaar = _make_fake_aadhaar("45678901234")
    invoice = (
        f"Invoice issued to Vikram Rao (PAN: ABCDE1234F, Aadhaar: {fake_aadhaar}). "
        "GSTIN: 27ABCDE1234F1Z5. Email: vikram.rao@example.com, Phone: +91-9876543210. "
        "Pay ₹1,25,000.50 to Account No: 987654321012 (IFSC: SBIN0001234) or UPI vikram@okaxis."
    )

    sanitized = pseudo.sanitize(
        sid,
        invoice,
        lambda s: detector.detect(s, mode=DomainMode.FINANCE),
    )

    sensitive_values = [
        "Vikram Rao",
        "ABCDE1234F",
        fake_aadhaar,
        "27ABCDE1234F1Z5",
        "vikram.rao@example.com",
        "+91-9876543210",
        "₹1,25,000.50",
        "987654321012",
        "SBIN0001234",
        "vikram@okaxis",
    ]
    for raw_val in sensitive_values:
        assert raw_val not in sanitized.sanitized_text, f"Raw value leaked: {raw_val}"

    assert pseudo.restore(sid, sanitized.sanitized_text) == invoice
