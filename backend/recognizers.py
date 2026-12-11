"""Custom Presidio recognizers, Verhoeff validator, and legal protected-span matcher."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from presidio_analyzer import EntityRecognizer, Pattern, PatternRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NlpArtifacts

# Verhoeff algorithm lookup tables for Aadhaar checksum validation.
_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV: tuple[int, ...] = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_UPI_EXCLUDED_HANDLES = frozenset({"localhost", "localdomain", "internal", "local", "lan", "corp"})

_BANK_CONTEXT_RE = re.compile(
    r"\b(?:account(?:\s+(?:no|num|number))?|a/c|ac\s*no|acc(?:\s*no)?|acct|bank|ifsc|savings|current)\b",
    re.IGNORECASE,
)

_MRN_CONTEXT_RE = re.compile(
    r"\b(?:mrn|uhid|patient\s*(?:id|no|number)|medical\s*record(?:\s*no|\s*number)?|hospital\s*id|reg(?:istration)?\s*no|opd|ipd)\b",
    re.IGNORECASE,
)

_SECRET_ASSIGNMENT_RE = re.compile(
    r"""(?ix)
    \b([A-Za-z0-9_]*(?:api_?key|secret|token|password|passwd|pwd|private_?key|access_?key|auth_?key)[A-Za-z0-9_]*)\b
    \s*(?:=|:)\s*
    (["'])([^\r\n"']{8,256})\2
    """
)

_SECRET_PLACEHOLDER_WORDS = frozenset(
    {
        "placeholder",
        "changeme",
        "example",
        "your-api-key-here",
        "your_api_key",
        "replace-with-key",
        "localhost",
        "development",
        "production",
        "undefined",
    }
)

# Legal reference patterns that must remain unmasked in legal mode.
_LEGAL_PROTECTED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:Section|Sec\.?|Article|Art\.?)\s+\d+[A-Za-z]?(?:\(\d+\))?(?:\([a-z]+\))?"),
    re.compile(r"\bOrder\s+[IVXLCDM\d]+(?:\s+Rule\s+\d+[A-Za-z]?)?"),
    re.compile(r"\bRule\s+\d+[A-Za-z]?(?:\(\d+\))?"),
    re.compile(r"\b(?:the\s+)?(?:[A-Z][A-Za-z&.\-]+\s+){1,6}Act(?:,\s*\d{4}|\s+\d{4})?\b"),
    re.compile(r"\b(?:IPC|CrPC|Cr\.P\.C\.|CPC|C\.P\.C\.|BNS|BNSS|BSA|IEA|NIA)\b"),
    re.compile(r"\(\d{4}\)\s+\d+\s+[A-Z]{2,8}(?:\s*\([A-Za-z]+\))?\s+\d+"),
    re.compile(r"\bAIR\s+\d{4}\s+[A-Z]{2,8}\s+\d+\b"),
)


def is_valid_verhoeff(number: str) -> bool:
    """Return True if the numeric string passes the Verhoeff checksum."""
    if not number or not number.isdigit():
        return False
    checksum = 0
    for idx, ch in enumerate(reversed(number)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[idx % 8][int(ch)]]
    return checksum == 0


def compute_verhoeff_check_digit(partial_number: str) -> str:
    """Compute the Verhoeff check digit for a numeric prefix (useful for synthetic test IDs)."""
    if not partial_number or not partial_number.isdigit():
        raise ValueError("partial_number must contain only digits")
    checksum = 0
    for idx, ch in enumerate(reversed(partial_number)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[checksum])


def _shannon_entropy(value: str) -> float:
    """Calculate Shannon entropy in bits per character."""
    if not value:
        return 0.0
    length = len(value)
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_high_entropy_secret(candidate: str) -> bool:
    """Return True when a candidate assignment value looks like a real secret/token."""
    cleaned = candidate.strip()
    if len(cleaned) < 12:
        return False
    lowered = cleaned.lower()
    if lowered in _SECRET_PLACEHOLDER_WORDS or (lowered.startswith("[[") and lowered.endswith("]]")):
        return False
    if " " in cleaned or re.fullmatch(r"[a-z]+(?:_[a-z]+)+", cleaned):
        return False

    char_classes = sum(
        [
            any(c.islower() for c in cleaned),
            any(c.isupper() for c in cleaned),
            any(c.isdigit() for c in cleaned),
            any(not c.isalnum() for c in cleaned),
        ]
    )
    return char_classes >= 2 and _shannon_entropy(cleaned) >= 3.0


def find_legal_protected_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) intervals for legal citations, sections, and statutes."""
    spans: list[tuple[int, int]] = []
    for pattern in _LEGAL_PROTECTED_PATTERNS:
        for match in pattern.finditer(text):
            spans.append((match.start(), match.end()))
    return spans


class AadhaarRecognizer(PatternRecognizer):
    """Detects 12-digit Indian Aadhaar numbers validated by the Verhoeff checksum."""

    def __init__(self) -> None:
        patterns = [
            Pattern(
                name="aadhaar_12_digits",
                regex=r"(?<!\d)[2-9]\d{3}(?:[\s\-]?\d{4}){2}(?!\d)",
                score=0.75,
            )
        ]
        super().__init__(
            supported_entity="AADHAAR",
            patterns=patterns,
            context=["aadhaar", "aadhar", "uid", "uidai", "ekyc", "kyc"],
            supported_language="en",
        )

    def validate_result(self, pattern_text: str) -> bool | None:
        """Validate 12-digit length, leading digit 2-9, and Verhoeff checksum."""
        digits = re.sub(r"[\s\-]", "", pattern_text)
        if len(digits) != 12 or not digits.isdigit() or digits[0] in {"0", "1"}:
            return False
        return None if is_valid_verhoeff(digits) else False


class UpiIdRecognizer(PatternRecognizer):
    """Detects Indian UPI VPAs while excluding ordinary email domains."""

    def __init__(self) -> None:
        patterns = [
            Pattern(
                name="upi_vpa",
                regex=(
                    r"(?<![a-zA-Z0-9.\-_])[a-zA-Z0-9.\-_]{2,256}@[a-zA-Z]{2,64}"
                    r"(?!(?:\.[a-zA-Z0-9]|[a-zA-Z0-9\-_]))"
                ),
                score=0.8,
            )
        ]
        super().__init__(
            supported_entity="UPI_ID",
            patterns=patterns,
            context=["upi", "vpa", "bhim", "gpay", "phonepe", "paytm", "pay"],
            supported_language="en",
        )

    def validate_result(self, pattern_text: str) -> bool | None:
        """Reject non-UPI handles such as localhost/local domains."""
        if "@" not in pattern_text:
            return False
        _, handle = pattern_text.rsplit("@", 1)
        if handle.lower() in _UPI_EXCLUDED_HANDLES:
            return False
        return None


class BankAccountRecognizer(EntityRecognizer):
    """Detects 9-18 digit bank account numbers only when near account context words."""

    _DIGITS_RE = re.compile(r"(?<!\d)\d{9,18}(?!\d)")

    def __init__(self) -> None:
        super().__init__(
            supported_entities=["BANK_ACCOUNT"],
            supported_language="en",
            name="BankAccountRecognizer",
        )

    def load(self) -> None:
        """No external assets required."""

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        """Emit BANK_ACCOUNT only when account context words appear nearby."""
        if "BANK_ACCOUNT" not in entities:
            return []

        results: list[RecognizerResult] = []
        for match in self._DIGITS_RE.finditer(text):
            win_start = max(0, match.start() - 60)
            win_end = min(len(text), match.end() + 25)
            window = text[win_start:win_end]
            if _BANK_CONTEXT_RE.search(window):
                results.append(
                    RecognizerResult(
                        entity_type="BANK_ACCOUNT",
                        start=match.start(),
                        end=match.end(),
                        score=0.92,
                    )
                )
        return results


class MedicalRecordRecognizer(EntityRecognizer):
    """Detects MRN, UHID, and patient record identifiers near medical context words."""

    _MRN_VALUE_RE = re.compile(r"\b(?:[A-Z]{1,5}[\-/])?\d{5,12}\b|\b[A-Z]{2,5}[\-/]\d{3,10}(?:[\-/]\d{2,6})?\b")

    def __init__(self) -> None:
        super().__init__(
            supported_entities=["MEDICAL_RECORD_NO"],
            supported_language="en",
            name="MedicalRecordRecognizer",
        )

    def load(self) -> None:
        """No external assets required."""

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        """Emit MEDICAL_RECORD_NO only when MRN/UHID/patient ID context is nearby."""
        if "MEDICAL_RECORD_NO" not in entities:
            return []

        results: list[RecognizerResult] = []
        for match in self._MRN_VALUE_RE.finditer(text):
            win_start = max(0, match.start() - 45)
            win_end = min(len(text), match.end() + 15)
            window = text[win_start:win_end]
            if _MRN_CONTEXT_RE.search(window):
                results.append(
                    RecognizerResult(
                        entity_type="MEDICAL_RECORD_NO",
                        start=match.start(),
                        end=match.end(),
                        score=0.85,
                    )
                )
        return results


class SecretAssignmentRecognizer(EntityRecognizer):
    """Detects high-entropy string values assigned to key/secret/token/password variables."""

    def __init__(self) -> None:
        super().__init__(
            supported_entities=["SECRET"],
            supported_language="en",
            name="SecretAssignmentRecognizer",
        )

    def load(self) -> None:
        """No external assets required."""

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        """Mask only the assigned secret literal so surrounding code remains syntactically valid."""
        if "SECRET" not in entities:
            return []

        results: list[RecognizerResult] = []
        for match in _SECRET_ASSIGNMENT_RE.finditer(text):
            secret_value = match.group(3)
            if _is_high_entropy_secret(secret_value):
                results.append(
                    RecognizerResult(
                        entity_type="SECRET",
                        start=match.start(3),
                        end=match.end(3),
                        score=0.88,
                    )
                )
        return results


def _build_internal_hostname_recognizer(internal_domains: Sequence[str]) -> PatternRecognizer:
    """Build recognizer for internal hostnames (.internal, .local, etc. and INTERNAL_DOMAINS)."""
    suffixes = ["internal", "local", "corp", "lan", "intranet", "private"]
    patterns = [
        Pattern(
            name="internal_tld_hostname",
            regex=(
                r"\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)+"
                r"(?:" + "|".join(suffixes) + r")\b"
            ),
            score=0.85,
        )
    ]

    cleaned_domains = [d.strip().lower().lstrip(".") for d in internal_domains if d.strip()]
    if cleaned_domains:
        escaped = "|".join(re.escape(domain) for domain in cleaned_domains)
        patterns.append(
            Pattern(
                name="configured_internal_domain",
                regex=rf"\b(?:[a-zA-Z0-9\-]+\.)*(?:{escaped})\b",
                score=0.85,
            )
        )

    return PatternRecognizer(
        supported_entity="INTERNAL_HOSTNAME",
        patterns=patterns,
        context=["host", "hostname", "endpoint", "server", "db", "url", "http", "https"],
        supported_language="en",
        name="InternalHostnameRecognizer",
    )


def build_custom_recognizers(internal_domains: Sequence[str] = ()) -> list[EntityRecognizer]:
    """Instantiate all custom recognizers for registration in Presidio's RecognizerRegistry."""
    pan_recognizer = PatternRecognizer(
        supported_entity="PAN",
        patterns=[Pattern(name="indian_pan", regex=r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", score=0.75)],
        context=["pan", "permanent account", "income tax", "tax", "kyc"],
        supported_language="en",
        name="PanRecognizer",
    )

    gstin_recognizer = PatternRecognizer(
        supported_entity="GSTIN",
        patterns=[
            Pattern(
                name="indian_gstin",
                regex=r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b",
                score=0.92,
            )
        ],
        context=["gstin", "gst", "tax invoice", "invoice"],
        supported_language="en",
        name="GstinRecognizer",
    )

    ifsc_recognizer = PatternRecognizer(
        supported_entity="IFSC",
        patterns=[Pattern(name="indian_ifsc", regex=r"\b[A-Z]{4}0[A-Z0-9]{6}\b", score=0.85)],
        context=["ifsc", "neft", "rtgs", "imps", "bank", "branch"],
        supported_language="en",
        name="IfscRecognizer",
    )

    in_phone_recognizer = PatternRecognizer(
        supported_entity="IN_PHONE",
        patterns=[
            Pattern(
                name="in_phone_country_code",
                regex=r"(?<!\d)\+91[\-\s]?[6-9]\d{9}(?!\d)",
                score=0.90,
            ),
            Pattern(
                name="in_phone_mobile",
                regex=r"(?<!\d)[6-9]\d{9}(?!\d)",
                score=0.65,
            ),
        ],
        context=["phone", "mobile", "mob", "cell", "contact", "call", "whatsapp", "tel"],
        supported_language="en",
        name="InPhoneRecognizer",
    )

    amount_recognizer = PatternRecognizer(
        supported_entity="AMOUNT",
        patterns=[
            Pattern(
                name="currency_prefix_amount",
                regex=(
                    r"(?:₹|\$|€|(?i:\b(?:Rs\.?|INR|USD|EUR)))"
                    r"\s*(?:\d{1,2}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/-)?"
                ),
                score=0.88,
            ),
            Pattern(
                name="currency_suffix_amount",
                regex=(
                    r"(?<!\d)(?:\d{1,2}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
                    r"(?:\s*(?i:INR|USD|EUR|Rs\.?)\b|\s+(?i:rupees?|dollars?|euros?)\b|/-)"
                ),
                score=0.85,
            ),
        ],
        context=["total", "amount", "invoice", "payable", "due", "fee", "salary", "price", "cost", "balance"],
        supported_language="en",
        name="AmountRecognizer",
    )

    api_key_recognizer = PatternRecognizer(
        supported_entity="API_KEY",
        patterns=[
            Pattern(name="aws_access_key", regex=r"\bAKIA[0-9A-Z]{16}\b", score=0.95),
            Pattern(
                name="openai_sk_key",
                regex=r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_\-]{12,}\b",
                score=0.95,
            ),
            Pattern(
                name="github_token",
                regex=r"\b(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{20,}\b",
                score=0.95,
            ),
            Pattern(name="google_api_key", regex=r"\bAIza[0-9A-Za-z\-_]{20,}\b", score=0.95),
        ],
        context=["api", "key", "token", "secret", "credential", "bearer"],
        supported_language="en",
        name="ApiKeyRecognizer",
    )

    secret_recognizer = PatternRecognizer(
        supported_entity="SECRET",
        patterns=[
            Pattern(
                name="jwt_token",
                regex=r"\beyJ[A-Za-z0-9_\-]{6,}\.eyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\b",
                score=0.95,
            ),
            Pattern(
                name="pem_private_key",
                regex=r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]+?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
                score=0.98,
            ),
            Pattern(
                name="connection_string_with_password",
                regex=r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqps?|mssql)://[^\s:/?#]+:[^\s@/?#]+@[^\s\"'`<>]+",
                score=0.95,
            ),
        ],
        context=["secret", "password", "token", "jwt", "private", "dsn", "connection"],
        supported_language="en",
        name="SecretRecognizer",
    )

    private_ip_recognizer = PatternRecognizer(
        supported_entity="IP_ADDRESS",
        patterns=[
            Pattern(
                name="rfc1918_private_ipv4",
                regex=(
                    r"(?<!\d)(?:"
                    r"10\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)|"
                    r"172\.(?:1[6-9]|2\d|3[01])\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)|"
                    r"192\.168\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)"
                    r")(?!\d)"
                ),
                score=0.90,
            )
        ],
        context=["ip", "host", "server", "addr", "endpoint", "vpc"],
        supported_language="en",
        name="PrivateIpRecognizer",
    )

    vehicle_reg_recognizer = PatternRecognizer(
        supported_entity="VEHICLE_REG",
        patterns=[
            Pattern(
                name="indian_vehicle_reg",
                regex=(
                    r"\b(?:AN|AP|AR|AS|BH|BR|CG|CH|DD|DL|DN|GA|GJ|HP|HR|JH|JK|KA|KL|LA|LD|"
                    r"MH|ML|MN|MP|MZ|NL|OD|OR|PB|PY|RJ|SK|TN|TR|TS|UK|UP|WB)"
                    r"[\s\-]?\d{1,2}[\s\-]?[A-Z]{1,3}[\s\-]?\d{4}\b"
                ),
                score=0.85,
            ),
            Pattern(
                name="uk_vehicle_reg",
                regex=r"\b[A-Z]{2}\d{2}\s?[A-Z]{3}\b",
                score=0.85,
            ),
        ],
        context=["plate", "vehicle", "car", "reg", "registration", "number plate", "license plate"],
        supported_language="en",
        name="VehicleRegRecognizer",
    )

    return [
        AadhaarRecognizer(),
        pan_recognizer,
        gstin_recognizer,
        ifsc_recognizer,
        UpiIdRecognizer(),
        in_phone_recognizer,
        BankAccountRecognizer(),
        amount_recognizer,
        api_key_recognizer,
        secret_recognizer,
        SecretAssignmentRecognizer(),
        MedicalRecordRecognizer(),
        private_ip_recognizer,
        vehicle_reg_recognizer,
        _build_internal_hostname_recognizer(internal_domains),
    ]
