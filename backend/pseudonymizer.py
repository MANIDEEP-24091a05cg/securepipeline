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
# Matches user manual override spans wrapped in {{ ... }}.
MANUAL_OVERRIDE_RE = re.compile(r"\{\{([^{}]+?)\}\}")


@dataclass(frozen=True)
class DetectionSpan:
    """A single detected entity or protected span within text."""

    start: int
    end: int
    entity_type: str
    score: float
    protected: bool = False
    recognizer_name: str = ""


@dataclass(frozen=True)
class CandidateDiagnostic:
    """Diagnostic record for a candidate detection span (UI omits raw_value)."""

    entity_type: str
    recognizer_name: str
    score: float
    kept: bool
    drop_reason: str | None = None
    token: str | None = None
    raw_value: str | None = None

    def to_public_dict(self) -> dict[str, object]:
        """Serialize diagnostic fields safe for API/UI display (never includes raw_value)."""
        return {
            "entity_type": self.entity_type,
            "recognizer_name": self.recognizer_name,
            "score": round(float(self.score), 4),
            "kept": self.kept,
            "drop_reason": self.drop_reason,
            "token": self.token,
        }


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


def _build_whole_term_pattern(term: str) -> re.Pattern[str] | None:
    """Build a case-insensitive regex matching term on whole-word boundaries where applicable."""
    parts = term.strip().split()
    if not parts:
        return None
    body = r"\s+".join(re.escape(part) for part in parts)
    prefix = r"(?<!\w)" if (parts[0][0].isalnum() or parts[0][0] == "_") else ""
    suffix = r"(?!\w)" if (parts[-1][-1].isalnum() or parts[-1][-1] == "_") else ""
    return re.compile(f"{prefix}{body}{suffix}", re.IGNORECASE)


def _token_entity_type(token: str, fallback: str) -> str:
    """Extract entity type from canonical token format [[TYPE_N]]."""
    match = TOKEN_PARSE_RE.match(token)
    return match.group(1) if match else fallback


class Pseudonymizer:
    """Coordinates span replacement, leak checking, and tolerant restoration using a Vault."""

    def __init__(self, vault: Vault, leak_check_threshold: float = 0.6) -> None:
        """Initialize the pseudonymizer with a Vault and leak-check score threshold."""
        self._vault = vault
        self._leak_check_threshold = leak_check_threshold

    def tokenize_value(self, session_id: str, entity_type: str, raw_value: str) -> str:
        """Store or recall a consistent [[TYPE_N]] token for a single extracted value."""
        token, _ = self._vault.get_or_create_token(session_id, entity_type, raw_value)
        return token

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
                seen_tokens[token] = TokenReference(
                    type=_token_entity_type(token, span.entity_type),
                    token=token,
                )

        parts.append(text[cursor:])
        return "".join(parts)

    def _apply_manual_overrides(
        self,
        session_id: str,
        text: str,
        seen_tokens: dict[str, TokenReference],
    ) -> str:
        """Replace {{value}} manual overrides with [[MANUAL_N]], removing braces."""
        protected = _existing_token_protected_spans(text)
        parts: list[str] = []
        cursor = 0

        for match in MANUAL_OVERRIDE_RE.finditer(text):
            if any(_overlaps(match.start(), match.end(), p.start, p.end) for p in protected):
                continue
            inner = match.group(1).strip()
            if not inner:
                continue
            token, _ = self._vault.get_or_create_token(session_id, "MANUAL", inner)
            parts.append(text[cursor : match.start()])
            parts.append(token)
            cursor = match.end()
            if token not in seen_tokens:
                seen_tokens[token] = TokenReference(
                    type=_token_entity_type(token, "MANUAL"),
                    token=token,
                )

        if cursor == 0:
            return text
        parts.append(text[cursor:])
        return "".join(parts)

    def _apply_deny_terms(
        self,
        session_id: str,
        text: str,
        deny_terms: Sequence[str],
        seen_tokens: dict[str, TokenReference],
    ) -> str:
        """Replace case-insensitive whole-word deny_terms with [[CUSTOM_N]]."""
        cleaned_terms = sorted(
            {t.strip() for t in deny_terms if t and t.strip()},
            key=len,
            reverse=True,
        )
        if not cleaned_terms:
            return text

        spans: list[DetectionSpan] = list(_existing_token_protected_spans(text))
        for term in cleaned_terms:
            pattern = _build_whole_term_pattern(term)
            if pattern is None:
                continue
            for match in pattern.finditer(text):
                spans.append(
                    DetectionSpan(
                        start=match.start(),
                        end=match.end(),
                        entity_type="CUSTOM",
                        score=1.0,
                    )
                )

        resolved = resolve_overlaps(spans, text_length=len(text))
        return self._replace_spans(session_id, text, resolved, seen_tokens)

    def _apply_vault_recall(
        self,
        session_id: str,
        text: str,
        seen_tokens: dict[str, TokenReference],
    ) -> str:
        """Mask any previously vaulted value for this session wherever it reappears."""
        token_map = self._vault.get_session_map(session_id)
        if not token_map:
            return text

        ordered_entries = sorted(
            token_map.items(),
            key=lambda item: len(item[1]),
            reverse=True,
        )

        protected = _existing_token_protected_spans(text)
        candidates: list[tuple[int, int, str]] = []
        for token, raw_value in ordered_entries:
            pattern = _build_whole_term_pattern(raw_value)
            if pattern is None:
                continue
            for match in pattern.finditer(text):
                if any(_overlaps(match.start(), match.end(), p.start, p.end) for p in protected):
                    continue
                candidates.append((match.start(), match.end(), token))

        if not candidates:
            return text

        # Prefer longer spans first, then earlier start, avoiding overlaps.
        candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
        accepted: list[tuple[int, int, str]] = []
        for start, end, token in candidates:
            if any(_overlaps(start, end, a_start, a_end) for a_start, a_end, _ in accepted):
                continue
            accepted.append((start, end, token))

        accepted.sort(key=lambda item: item[0])
        parts: list[str] = []
        cursor = 0
        for start, end, token in accepted:
            parts.append(text[cursor:start])
            parts.append(token)
            cursor = end
            if token not in seen_tokens:
                seen_tokens[token] = TokenReference(
                    type=_token_entity_type(token, "CUSTOM"),
                    token=token,
                )
        parts.append(text[cursor:])
        return "".join(parts)

    def sanitize(
        self,
        session_id: str,
        text: str,
        detect_fn: DetectorFn,
        leak_threshold: float | None = None,
        deny_terms: Sequence[str] = (),
        pre_dropped_diagnostics: Sequence[CandidateDiagnostic] = (),
        diagnostics_out: list[CandidateDiagnostic] | None = None,
    ) -> SanitizeResult:
        """Sanitize text in order: {{}} -> deny_terms -> vault recall -> detector -> leak check."""
        result, _ = self.sanitize_with_spans(
            session_id=session_id,
            text=text,
            detect_fn=detect_fn,
            leak_threshold=leak_threshold,
            deny_terms=deny_terms,
            pre_dropped_diagnostics=pre_dropped_diagnostics,
            diagnostics_out=diagnostics_out,
        )
        return result

    def sanitize_with_spans(
        self,
        session_id: str,
        text: str,
        detect_fn: DetectorFn,
        leak_threshold: float | None = None,
        deny_terms: Sequence[str] = (),
        pre_dropped_diagnostics: Sequence[CandidateDiagnostic] = (),
        diagnostics_out: list[CandidateDiagnostic] | None = None,
    ) -> tuple[SanitizeResult, list[tuple[int, int, str]]]:
        """Sanitize text and also return original-text (start, end, token) spans where possible."""
        if not text:
            return SanitizeResult(sanitized_text=text, entities=[]), []

        seen_tokens: dict[str, TokenReference] = {}
        effective_threshold = (
            self._leak_check_threshold if leak_threshold is None else leak_threshold
        )

        # a. Manual overrides {{...}} -> [[MANUAL_N]]
        working = self._apply_manual_overrides(session_id, text, seen_tokens)
        if diagnostics_out is not None:
            for ref in seen_tokens.values():
                val = self._vault.get_value(session_id, ref.token)
                diagnostics_out.append(
                    CandidateDiagnostic(
                        entity_type=ref.type,
                        recognizer_name="ManualOverride",
                        score=1.0,
                        kept=True,
                        token=ref.token,
                        raw_value=val,
                    )
                )
        prior_tokens = set(seen_tokens.keys())

        # b. Explicit deny-list terms -> [[CUSTOM_N]]
        working = self._apply_deny_terms(session_id, working, deny_terms, seen_tokens)
        if diagnostics_out is not None:
            for tok, ref in seen_tokens.items():
                if tok not in prior_tokens:
                    diagnostics_out.append(
                        CandidateDiagnostic(
                            entity_type=ref.type,
                            recognizer_name="DenyList",
                            score=1.0,
                            kept=True,
                            token=ref.token,
                            raw_value=self._vault.get_value(session_id, ref.token),
                        )
                    )
            prior_tokens = set(seen_tokens.keys())

        # c. Vault recall for any previously masked value in this session
        working = self._apply_vault_recall(session_id, working, seen_tokens)
        if diagnostics_out is not None:
            for tok, ref in seen_tokens.items():
                if tok not in prior_tokens:
                    diagnostics_out.append(
                        CandidateDiagnostic(
                            entity_type=ref.type,
                            recognizer_name="VaultRecall",
                            score=1.0,
                            kept=True,
                            token=ref.token,
                            raw_value=self._vault.get_value(session_id, ref.token),
                        )
                    )

        # d & e. Detector pass + overlap resolution on remaining unprotected text
        detected_raw = list(detect_fn(working))
        protected_pass1 = _existing_token_protected_spans(working) + [
            s for s in detected_raw if s.protected
        ]
        pass1_spans = detected_raw + _existing_token_protected_spans(working)
        resolved_pass1 = resolve_overlaps(pass1_spans, text_length=len(working))

        # Capture token mapping per resolved span so diagnostics report exact assigned tokens.
        span_tokens: dict[tuple[int, int, str], str] = {}
        parts: list[str] = []
        cursor = 0
        for span in resolved_pass1:
            if span.start < cursor:
                continue
            raw_value = working[span.start : span.end]
            token, _ = self._vault.get_or_create_token(session_id, span.entity_type, raw_value)
            parts.append(working[cursor : span.start])
            parts.append(token)
            cursor = span.end
            span_tokens[(span.start, span.end, span.entity_type)] = token
            if token not in seen_tokens:
                seen_tokens[token] = TokenReference(
                    type=_token_entity_type(token, span.entity_type),
                    token=token,
                )
        parts.append(working[cursor:])
        sanitized = "".join(parts) if resolved_pass1 else working

        if diagnostics_out is not None:
            diagnostics_out.extend(pre_dropped_diagnostics)
            for cand in detected_raw:
                if cand.protected:
                    continue
                key = (cand.start, cand.end, cand.entity_type)
                rec_name = cand.recognizer_name or cand.entity_type
                if key in span_tokens:
                    diagnostics_out.append(
                        CandidateDiagnostic(
                            entity_type=cand.entity_type,
                            recognizer_name=rec_name,
                            score=cand.score,
                            kept=True,
                            drop_reason=None,
                            token=span_tokens[key],
                            raw_value=working[cand.start : cand.end],
                        )
                    )
                else:
                    overlapped_protected = any(
                        _overlaps(cand.start, cand.end, p.start, p.end)
                        for p in protected_pass1
                    )
                    diagnostics_out.append(
                        CandidateDiagnostic(
                            entity_type=cand.entity_type,
                            recognizer_name=rec_name,
                            score=cand.score,
                            kept=False,
                            drop_reason="protected span" if overlapped_protected else "lost overlap",
                            token=None,
                            raw_value=working[cand.start : cand.end],
                        )
                    )

        # Leak check pass on outgoing text using the same threshold
        pass2_detected = list(detect_fn(sanitized))
        pass2_raw = [
            s
            for s in pass2_detected
            if s.protected or s.score >= effective_threshold
        ]
        pass2_spans = pass2_raw + _existing_token_protected_spans(sanitized)
        resolved_pass2 = resolve_overlaps(pass2_spans, text_length=len(sanitized))
        if resolved_pass2:
            prior_pass2 = set(seen_tokens.keys())
            sanitized = self._replace_spans(session_id, sanitized, resolved_pass2, seen_tokens)
            if diagnostics_out is not None:
                for tok, ref in seen_tokens.items():
                    if tok not in prior_pass2:
                        diagnostics_out.append(
                            CandidateDiagnostic(
                                entity_type=ref.type,
                                recognizer_name="LeakCheck",
                                score=effective_threshold,
                                kept=True,
                                token=ref.token,
                                raw_value=self._vault.get_value(session_id, ref.token),
                            )
                        )

        # Map each stored vaulted value found in the original text to its token for box masking.
        original_spans: list[tuple[int, int, str]] = []
        token_map = self._vault.get_session_map(session_id)
        for token_ref in seen_tokens.values():
            raw_val = token_map.get(token_ref.token)
            if not raw_val:
                continue
            pattern = _build_whole_term_pattern(raw_val)
            if pattern is None:
                continue
            for match in pattern.finditer(text):
                original_spans.append((match.start(), match.end(), token_ref.token))

        return (
            SanitizeResult(
                sanitized_text=sanitized,
                entities=list(seen_tokens.values()),
            ),
            original_spans,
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
