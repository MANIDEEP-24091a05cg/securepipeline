"""Sanitization, overlap resolution, leak checking, and tolerant token restoration."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from backend.vault import TOKEN_PARSE_RE, Vault

logger = logging.getLogger(__name__)

# Matches placeholder tokens tolerantly (spaces inside brackets, any case).
TOLERANT_TOKEN_RE = re.compile(r"\[\[\s*([A-Za-z][A-Za-z0-9_]*?)\s*_\s*(\d+)\s*\]\]")
# Matches exact canonical placeholders already present in text so we never double-mask them.
CANONICAL_TOKEN_RE = re.compile(r"\[\[[A-Z][A-Z0-9_]*_\d+\]\]")


@dataclass(frozen=True)
class DetectionSpan:
    """A single detected entity or protected span within text."""

    start: int
    end: int
    entity_type: str
    score: float
    protected: bool = False


@dataclass(frozen=True)
class TokenReference:
    """Public metadata for a pseudonymized entity token (contains no raw value)."""

    type: str
    token: str

    def to_dict(self) -> dict[str, str]:
        """Serialize to API-friendly dictionary."""
        return {"type": self.type, "token": self.token}


@dataclass(frozen=True)
class SanitizeResult:
    """Output of sanitizing text before sending it to a cloud LLM."""

    sanitized_text: str
    entities: list[TokenReference]


DetectorFn = Callable[[str], Sequence[DetectionSpan]]


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Return True if half-open intervals [a_start, a_end) and [b_start, b_end) overlap."""
    return a_start < b_end and b_start < a_end


def resolve_overlaps(
    spans: Sequence[DetectionSpan],
    text_length: int | None = None,
) -> list[DetectionSpan]:
    """Resolve overlapping detections: protected spans win, else highest score, then longest span."""
    valid_spans: list[DetectionSpan] = []
    for span in spans:
        if span.start < 0 or span.end <= span.start:
            continue
        if text_length is not None and span.end > text_length:
            continue
        valid_spans.append(span)

    protected = [s for s in valid_spans if s.protected]
    candidates = [
        s
        for s in valid_spans
        if not s.protected
        and not any(_overlaps(s.start, s.end, p.start, p.end) for p in protected)
    ]

    # Sort by highest confidence score, then longest span, then earliest start.
    candidates.sort(key=lambda s: (-s.score, -(s.end - s.start), s.start))

    accepted: list[DetectionSpan] = []
    for candidate in candidates:
        if any(_overlaps(candidate.start, candidate.end, acc.start, acc.end) for acc in accepted):
            continue
        accepted.append(candidate)

    accepted.sort(key=lambda s: s.start)
    return accepted


def _existing_token_protected_spans(text: str) -> list[DetectionSpan]:
    """Return protected spans covering existing [[TYPE_N]] placeholders in text."""
    return [
        DetectionSpan(
            start=match.start(),
            end=match.end(),
            entity_type="PLACEHOLDER",
            score=1.0,
            protected=True,
        )
        for match in CANONICAL_TOKEN_RE.finditer(text)
    ]


class Pseudonymizer:
    """Coordinates span replacement, leak checking, and tolerant restoration using a Vault."""

    def __init__(self, vault: Vault, leak_check_threshold: float = 0.6) -> None:
        """Initialize the pseudonymizer with a Vault and leak-check score threshold."""
        self._vault = vault
        self._leak_check_threshold = leak_check_threshold

    def _replace_spans(
        self,
        session_id: str,
        text: str,
        spans: Sequence[DetectionSpan],
        seen_tokens: dict[str, TokenReference],
    ) -> str:
        """Replace resolved, non-overlapping spans in text with vault tokens."""
        if not spans:
            return text

        parts: list[str] = []
        cursor = 0
        for span in spans:
            if span.start < cursor:
                continue
            raw_value = text[span.start : span.end]
            token, _ = self._vault.get_or_create_token(session_id, span.entity_type, raw_value)
            parts.append(text[cursor : span.start])
            parts.append(token)
            cursor = span.end
            if token not in seen_tokens:
                match = TOKEN_PARSE_RE.match(token)
                resolved_type = match.group(1) if match else span.entity_type
                seen_tokens[token] = TokenReference(type=resolved_type, token=token)

        parts.append(text[cursor:])
        return "".join(parts)

    def sanitize(
        self,
        session_id: str,
        text: str,
        detect_fn: DetectorFn,
    ) -> SanitizeResult:
        """Sanitize text with detect_fn and perform a mandatory second-pass leak check."""
        if not text:
            return SanitizeResult(sanitized_text=text, entities=[])

        seen_tokens: dict[str, TokenReference] = {}

        # Pass 1: protect existing tokens, resolve overlaps, and mask detected spans.
        pass1_spans = list(detect_fn(text)) + _existing_token_protected_spans(text)
        resolved_pass1 = resolve_overlaps(pass1_spans, text_length=len(text))
        sanitized = self._replace_spans(session_id, text, resolved_pass1, seen_tokens)

        # Pass 2 (Leak check): re-run detector on outgoing text and mask anything >= threshold.
        pass2_raw = [
            s
            for s in detect_fn(sanitized)
            if s.protected or s.score >= self._leak_check_threshold
        ]
        pass2_spans = pass2_raw + _existing_token_protected_spans(sanitized)
        resolved_pass2 = resolve_overlaps(pass2_spans, text_length=len(sanitized))
        if resolved_pass2:
            sanitized = self._replace_spans(session_id, sanitized, resolved_pass2, seen_tokens)

        return SanitizeResult(
            sanitized_text=sanitized,
            entities=list(seen_tokens.values()),
        )

    def restore(self, session_id: str, text: str) -> str:
        """Restore [[TYPE_N]] tokens in text from the vault, leaving unknown tokens untouched."""
        if not text:
            return text

        token_map = self._vault.get_session_map(session_id)

        def _substitute(match: re.Match[str]) -> str:
            canonical = f"[[{match.group(1).upper()}_{match.group(2)}]]"
            if canonical in token_map:
                return token_map[canonical]
            logger.warning("Unknown token %s encountered during restoration for session %s", canonical, session_id)
            return match.group(0)

        return TOLERANT_TOKEN_RE.sub(_substitute, text)
