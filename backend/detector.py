"""Domain-aware PII/secret detector built once at startup around Presidio and spaCy."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from enum import Enum
from typing import Any

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider

from backend.pseudonymizer import DetectionSpan
from backend.recognizers import build_custom_recognizers, find_legal_protected_spans

logger = logging.getLogger(__name__)


class DomainMode(str, Enum):
    """Supported domain masking profiles."""

    GENERAL = "general"
    FINANCE = "finance"
    LEGAL = "legal"
    MEDICAL = "medical"
    CODE = "code"


_FULL_ENTITY_SET: tuple[str, ...] = (
    # Presidio built-ins
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "LOCATION",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
    "DATE_TIME",
    # Custom recognizers
    "AADHAAR",
    "PAN",
    "GSTIN",
    "IFSC",
    "UPI_ID",
    "IN_PHONE",
    "BANK_ACCOUNT",
    "AMOUNT",
    "API_KEY",
    "SECRET",
    "MEDICAL_RECORD_NO",
    "INTERNAL_HOSTNAME",
)

_CODE_ENTITY_SET: tuple[str, ...] = (
    "EMAIL_ADDRESS",
    "IP_ADDRESS",
    "PHONE_NUMBER",
    "IN_PHONE",
    "API_KEY",
    "SECRET",
    "INTERNAL_HOSTNAME",
)

MODE_ENTITIES: dict[DomainMode, tuple[str, ...]] = {
    DomainMode.GENERAL: _FULL_ENTITY_SET,
    DomainMode.FINANCE: _FULL_ENTITY_SET,
    DomainMode.LEGAL: _FULL_ENTITY_SET,
    DomainMode.MEDICAL: _FULL_ENTITY_SET,
    DomainMode.CODE: _CODE_ENTITY_SET,
}

_DOB_PREFIX_RE = re.compile(
    r"\b(?:dob|d\.o\.b\.?|date\s+of\s+birth|birth\s*date|birthday|born)\b",
    re.IGNORECASE,
)
_DOB_SUFFIX_RE = re.compile(
    r"^\s*(?:\(\s*)?(?:dob|d\.o\.b\.?|birth\s*date)\b",
    re.IGNORECASE,
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_FIELD_LABEL_FALSE_POSITIVES = frozenset(
    {"aadhaar", "aadhar", "gstin", "pan", "ifsc", "upi", "mrn", "uhid", "dob"}
)

# GLiNER entity labels used only when use_gliner=True; medical mode keeps diagnoses/medications unmasked.
_GLINER_DEFAULT_LABELS: dict[str, str] = {
    "person": "PERSON",
    "address": "LOCATION",
    "organization": "LOCATION",
}
_GLINER_MEDICAL_LABELS: dict[str, str] = {
    "person": "PERSON",
    "patient": "PERSON",
    "doctor": "PERSON",
    "address": "LOCATION",
}


def parse_mode(mode: str | DomainMode) -> DomainMode:
    """Normalize a domain mode string into a DomainMode enum."""
    if isinstance(mode, DomainMode):
        return mode
    try:
        return DomainMode(mode.strip().lower())
    except ValueError as exc:
        raise ValueError(f"Unsupported domain mode: {mode!r}") from exc


class SensitiveDataDetector:
    """Wraps Presidio (spaCy en_core_web_lg) and optional GLiNER loaded once at startup."""

    def __init__(
        self,
        internal_domains: Sequence[str] = (),
        spacy_model: str = "en_core_web_lg",
        load_gliner: bool = False,
        gliner_model_name: str = "urchade/gliner_small-v2.1",
        min_score: float = 0.35,
    ) -> None:
        """Initialize spaCy NLP engine, Presidio registry/analyzer, and optional GLiNER."""
        self._min_score = min_score
        self._internal_domains = tuple(internal_domains)

        nlp_config = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": spacy_model}],
            "ner_model_configuration": {
                "labels_to_ignore": [
                    "CARDINAL",
                    "ORDINAL",
                    "MONEY",
                    "LAW",
                    "QUANTITY",
                    "PERCENT",
                    "WORK_OF_ART",
                    "EVENT",
                    "LANGUAGE",
                    "PRODUCT",
                    "NORP",
                    "FAC",
                    "ORG",
                    "TIME",
                ]
            },
        }
        nlp_engine = NlpEngineProvider(nlp_configuration=nlp_config).create_engine()

        registry = RecognizerRegistry()
        registry.load_predefined_recognizers(nlp_engine=nlp_engine)
        for recognizer in build_custom_recognizers(internal_domains=self._internal_domains):
            registry.add_recognizer(recognizer)

        self._analyzer = AnalyzerEngine(
            nlp_engine=nlp_engine,
            registry=registry,
            supported_languages=["en"],
        )

        self._gliner: Any = None
        if load_gliner:
            from gliner import GLiNER

            self._gliner = GLiNER.from_pretrained(gliner_model_name)

    def _has_dob_context(self, text: str, start: int, end: int) -> bool:
        """Return True if a DATE_TIME span is preceded by DOB/birth context or immediately tagged (DOB)."""
        prefix = text[max(0, start - 35) : start]
        # Only inspect within the current clause/line before the date.
        for sep in ("\n", ".", ";", ")"):
            if sep in prefix:
                prefix = prefix.rsplit(sep, 1)[-1]
        if _DOB_PREFIX_RE.search(prefix):
            return True

        suffix = text[end : min(len(text), end + 16)]
        return bool(_DOB_SUFFIX_RE.match(suffix))

    def _detect_gliner(self, text: str, mode: DomainMode) -> list[DetectionSpan]:
        """Run optional GLiNER pass when loaded and requested (never in code mode)."""
        if self._gliner is None or mode == DomainMode.CODE:
            return []

        label_map = (
            _GLINER_MEDICAL_LABELS if mode == DomainMode.MEDICAL else _GLINER_DEFAULT_LABELS
        )
        predictions = self._gliner.predict_entities(text, list(label_map.keys()), threshold=0.5)
        spans: list[DetectionSpan] = []
        for pred in predictions:
            mapped_type = label_map.get(str(pred.get("label", "")).lower())
            if not mapped_type:
                continue
            spans.append(
                DetectionSpan(
                    start=int(pred["start"]),
                    end=int(pred["end"]),
                    entity_type=mapped_type,
                    score=float(pred.get("score", 0.6)),
                )
            )
        return spans

    def detect(
        self,
        text: str,
        mode: str | DomainMode = DomainMode.GENERAL,
        use_gliner: bool = False,
    ) -> list[DetectionSpan]:
        """Detect sensitive entities (and legal protected spans in legal mode) in text."""
        if not text:
            return []

        domain_mode = parse_mode(mode)
        active_entities = list(MODE_ENTITIES[domain_mode])

        raw_results = self._analyzer.analyze(
            text=text,
            language="en",
            entities=active_entities,
            score_threshold=self._min_score,
        )

        email_intervals = [
            (r.start, r.end) for r in raw_results if r.entity_type == "EMAIL_ADDRESS"
        ]

        spans: list[DetectionSpan] = []
        for res in raw_results:
            matched_text = text[res.start : res.end]

            # Keep dates only when accompanied by DOB/birth context.
            if res.entity_type == "DATE_TIME" and not self._has_dob_context(text, res.start, res.end):
                continue

            # Never mask loopback addresses or localhost.
            if res.entity_type == "IP_ADDRESS" and matched_text.strip().lower() in _LOOPBACK_HOSTS:
                continue

            # Ignore ID field-label words mistakenly tagged as PERSON by small NER models.
            if (
                res.entity_type == "PERSON"
                and matched_text.strip().rstrip(":").lower() in _FIELD_LABEL_FALSE_POSITIVES
            ):
                continue

            # Let EMAIL_ADDRESS win cleanly over an overlapping INTERNAL_HOSTNAME sub-span.
            if res.entity_type == "INTERNAL_HOSTNAME" and any(
                e_start <= res.start and res.end <= e_end for e_start, e_end in email_intervals
            ):
                continue

            spans.append(
                DetectionSpan(
                    start=res.start,
                    end=res.end,
                    entity_type=res.entity_type,
                    score=float(res.score),
                )
            )

        if use_gliner:
            if self._gliner is None:
                logger.warning("GLiNER requested for detection, but GLiNER model was not loaded at startup.")
            else:
                spans.extend(self._detect_gliner(text, domain_mode))

        if domain_mode == DomainMode.LEGAL:
            for p_start, p_end in find_legal_protected_spans(text):
                spans.append(
                    DetectionSpan(
                        start=p_start,
                        end=p_end,
                        entity_type="LEGAL_REFERENCE",
                        score=1.0,
                        protected=True,
                    )
                )

        return spans
