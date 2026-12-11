"""FastAPI backend for Privacy Gateway / ShieldAI."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import spacy
from cryptography.fernet import Fernet
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.audit import AuditLogger
from backend.config import Settings, get_settings
from backend.detector import DomainMode, SensitiveDataDetector, parse_mode
from backend.file_parser import FileValidationError, detect_extension, parse_document_bytes
from backend.image_masker import (
    SUPPORTED_IMAGE_EXTENSIONS,
    OcrFn,
    VisionRedactors,
    configure_tesseract,
    is_tesseract_configured,
    load_vision_redactors,
    mask_image_bytes,
    rebuild_text_and_boxes,
    run_tesseract_ocr,
    strip_image_metadata,
)
from backend.llm_client import LLMClient, LLMUnavailableError
from backend.math_engine import evaluate_response
from backend.pseudonymizer import Pseudonymizer
from backend.vault import Vault

logger = logging.getLogger(__name__)

SENSITIVITY_THRESHOLDS: dict[str, float] = {
    "low": 0.75,
    "medium": 0.6,
    "high": 0.4,
}


def resolve_sensitivity_threshold(sensitivity: str) -> float:
    """Map low/medium/high sensitivity label to its detection and leak-check threshold."""
    key = sensitivity.strip().lower()
    if key not in SENSITIVITY_THRESHOLDS:
        raise ValueError(
            f"Unsupported sensitivity {sensitivity!r}. Must be one of: low, medium, high."
        )
    return SENSITIVITY_THRESHOLDS[key]


def _parse_upload_deny_terms(raw_terms: list[str]) -> list[str]:
    """Normalize multipart deny_terms supplied as repeated fields or a JSON array string."""
    parsed: list[str] = []
    for item in raw_terms:
        stripped = item.strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            try:
                loaded = json.loads(stripped)
                if isinstance(loaded, list):
                    parsed.extend(str(x).strip() for x in loaded if str(x).strip())
                    continue
            except Exception:
                pass
        parsed.append(stripped)
    return parsed


class SessionCreateResponse(BaseModel):
    """Response payload for POST /session."""

    session_id: str


class HealthResponse(BaseModel):
    """Response payload for GET /health (never includes secret keys)."""

    status: str
    gemini_configured: bool
    gemini_model: str
    groq_configured: bool
    groq_model: str


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    session_id: str
    message: str = Field(..., min_length=1)
    mode: str = "general"
    use_gliner: bool = False
    sensitivity: str = "medium"
    deny_terms: list[str] = Field(default_factory=list)


class EntityItem(BaseModel):
    """Pseudonymized entity reference."""

    type: str
    token: str


class CalculationItem(BaseModel):
    """Locally evaluated <calc> expression."""

    expression_with_tokens: str
    result: str


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    answer: str
    sanitized_prompt: str
    raw_llm_response: str
    entities: list[EntityItem]
    provider: str
    latency_ms: int
    calculations: list[CalculationItem] = Field(default_factory=list)
    notice: str | None = None


class AuditResponse(BaseModel):
    """Response payload for GET /session/{session_id}/audit."""

    session_id: str
    records: list[dict[str, Any]]


class DeleteSessionResponse(BaseModel):
    """Response payload for DELETE /session/{session_id}."""

    deleted: bool
    session_id: str


class UploadResponse(BaseModel):
    """Response payload for POST /upload."""

    upload_id: str
    filename: str
    file_type: str
    entities: list[EntityItem]
    sanitized_preview: str
    sanitized_text: str = ""
    page_count: int = 1
    extracted_chars: int = 0
    masked_image_base64: str | None = None


@dataclass
class GatewayState:
    """Shared application components loaded once at FastAPI startup."""

    settings: Settings
    vault: Vault
    audit: AuditLogger
    pseudonymizer: Pseudonymizer
    detector: SensitiveDataDetector
    llm_client: LLMClient
    ocr_fn: OcrFn | None = None
    vision_redactors: VisionRedactors | None = None
    histories: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    pending_documents: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    pending_images: dict[str, bytes] = field(default_factory=dict)


def _resolve_vault_key(settings: Settings) -> str:
    """Return configured VAULT_KEY or generate an ephemeral key if unset."""
    if settings.vault_key:
        return settings.vault_key
    logger.warning("VAULT_KEY is not set; generating an ephemeral Fernet key for this process.")
    return Fernet.generate_key().decode("utf-8")


def _select_spacy_model() -> str:
    """Prefer en_core_web_lg as specified, falling back to en_core_web_sm if not installed yet."""
    if spacy.util.is_package("en_core_web_lg"):
        return "en_core_web_lg"
    logger.warning(
        "spaCy model 'en_core_web_lg' is not installed; falling back to 'en_core_web_sm'."
    )
    return "en_core_web_sm"


def create_app(
    settings: Settings | None = None,
    detector: SensitiveDataDetector | None = None,
    llm_client: LLMClient | None = None,
    ocr_fn: OcrFn | None = None,
    vision_redactors: VisionRedactors | None = None,
) -> FastAPI:
    """Construct the FastAPI application and load NLP/vault/LLM/vision components once at startup."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        cfg = settings or get_settings()
        cfg.ensure_data_dir()
        configure_tesseract(cfg.tesseract_cmd)
        vault_key = _resolve_vault_key(cfg)
        vault = Vault(cfg.db_path, vault_key)
        audit = AuditLogger(cfg.db_path)
        pseudonymizer = Pseudonymizer(vault, leak_check_threshold=cfg.leak_check_threshold)
        loaded_detector = detector or SensitiveDataDetector(
            internal_domains=cfg.internal_domains,
            spacy_model=_select_spacy_model(),
            load_gliner=True,
        )
        loaded_llm = llm_client or LLMClient(cfg)
        loaded_vision = vision_redactors or load_vision_redactors()

        app_instance.state.gateway = GatewayState(
            settings=cfg,
            vault=vault,
            audit=audit,
            pseudonymizer=pseudonymizer,
            detector=loaded_detector,
            llm_client=loaded_llm,
            ocr_fn=ocr_fn,
            vision_redactors=loaded_vision,
        )
        yield

    application = FastAPI(title="ShieldAI", lifespan=lifespan)

    @application.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled server error on %s: %s", request.url.path, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal error occurred while processing your request."},
        )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        state: GatewayState = request.app.state.gateway
        return HealthResponse(
            status="ok",
            gemini_configured=bool(state.settings.gemini_api_key),
            gemini_model=state.settings.gemini_model,
            groq_configured=bool(state.settings.groq_api_key),
            groq_model=state.settings.groq_model,
        )

    @application.post("/session", response_model=SessionCreateResponse)
    def create_session(request: Request) -> SessionCreateResponse:
        state: GatewayState = request.app.state.gateway
        session_id = state.vault.create_session()
        state.histories[session_id] = []
        return SessionCreateResponse(session_id=session_id)

    @application.post("/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        state: GatewayState = request.app.state.gateway

        if not state.vault.session_exists(payload.session_id):
            raise HTTPException(status_code=404, detail="Session not found.")

        try:
            domain_mode = parse_mode(payload.mode)
            threshold = resolve_sensitivity_threshold(payload.sensitivity)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # 1 & 2. Manual overrides, deny_terms, vault recall, detection, and leak check.
        logger.info("Processing /chat request (deny_terms_count=%d)", len(payload.deny_terms))
        sanitized = state.pseudonymizer.sanitize(
            payload.session_id,
            payload.message,
            lambda text: state.detector.detect(
                text,
                mode=domain_mode,
                use_gliner=payload.use_gliner,
                score_threshold=threshold,
            ),
            leak_threshold=threshold,
            deny_terms=payload.deny_terms,
        )

        # Enable formula mode in all modes except code whenever AMOUNT tokens exist in session.
        session_tokens = state.vault.list_session_tokens(payload.session_id)
        has_amounts = any(item["entity_type"] == "AMOUNT" for item in session_tokens)
        formula_mode = (domain_mode != DomainMode.CODE) and has_amounts

        history = state.histories.setdefault(payload.session_id, [])
        pending_docs = state.pending_documents.pop(payload.session_id, [])
        pending_image = state.pending_images.pop(payload.session_id, None)

        if pending_docs:
            doc_context = "\n\n".join(
                f"[Uploaded file: {doc['filename']}]\n{doc['sanitized_text']}"
                for doc in pending_docs
            )
            outgoing_prompt = f"{doc_context}\n\n{sanitized.sanitized_text}"
        else:
            outgoing_prompt = sanitized.sanitized_text

        # 3. Cloud LLM call (Gemini primary + retry, Groq text fallback).
        try:
            llm_resp = state.llm_client.generate(
                sanitized_message=outgoing_prompt,
                history=history,
                mode=domain_mode.value,
                formula_mode=formula_mode,
                image_bytes=pending_image,
            )
        except LLMUnavailableError as exc:
            # Preserve nothing sensitive; return clean 503.
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        # 4. Evaluate <calc> tags BEFORE restoration when formula mode is active.
        if formula_mode:
            math_result = evaluate_response(payload.session_id, llm_resp.text, state.vault)
            evaluated_text = math_result.text
            calculations = [CalculationItem(**calc) for calc in math_result.calculations]
        else:
            evaluated_text = llm_resp.text
            calculations = []

        # 5. Restore [[TYPE_N]] tokens from the session vault.
        restored_answer = state.pseudonymizer.restore(payload.session_id, evaluated_text)

        # Store strictly tokenized turns in server-side history (never restored or computed raw amounts).
        history.append({"role": "user", "content": outgoing_prompt})
        history.append({"role": "assistant", "content": llm_resp.text})

        # 6. Audit metadata only (no raw values).
        entity_dicts = [e.to_dict() for e in sanitized.entities]
        state.audit.log_event(
            session_id=payload.session_id,
            event_type="chat",
            entities=entity_dicts,
            provider=llm_resp.provider,
            mode=domain_mode.value,
        )

        return ChatResponse(
            answer=restored_answer,
            sanitized_prompt=outgoing_prompt,
            raw_llm_response=llm_resp.text,
            entities=[EntityItem(**item) for item in entity_dicts],
            provider=llm_resp.provider,
            latency_ms=llm_resp.latency_ms,
            calculations=calculations,
            notice=llm_resp.notice,
        )

    @application.post("/upload", response_model=UploadResponse)
    async def upload_file(
        request: Request,
        session_id: str = Form(...),
        mode: str = Form("general"),
        sensitivity: str = Form("medium"),
        use_gliner: bool = Form(False),
        deny_terms: list[str] = Form(default=[]),
        file: UploadFile = File(...),
    ) -> UploadResponse:
        state: GatewayState = request.app.state.gateway

        if not state.vault.session_exists(session_id):
            raise HTTPException(status_code=404, detail="Session not found.")

        try:
            domain_mode = parse_mode(mode)
            threshold = resolve_sensitivity_threshold(sensitivity)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        parsed_deny_terms = _parse_upload_deny_terms(deny_terms)
        logger.info("Processing /upload request (deny_terms_count=%d)", len(parsed_deny_terms))

        raw_bytes = await file.read()
        filename = file.filename or "upload"
        ext = detect_extension(filename)

        if ext in SUPPORTED_IMAGE_EXTENSIONS:
            try:
                img_result = mask_image_bytes(
                    filename=filename,
                    raw_bytes=raw_bytes,
                    session_id=session_id,
                    pseudonymizer=state.pseudonymizer,
                    detect_fn=lambda text: state.detector.detect(
                        text,
                        mode=domain_mode,
                        use_gliner=use_gliner,
                        score_threshold=threshold,
                    ),
                    leak_threshold=threshold,
                    ocr_fn=state.ocr_fn,
                    vision_redactors=state.vision_redactors,
                    deny_terms=parsed_deny_terms,
                )
            except FileValidationError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

            state.pending_images[session_id] = img_result.masked_png_bytes
            if img_result.sanitized_ocr_text:
                state.pending_documents.setdefault(session_id, []).append(
                    {
                        "filename": f"{img_result.filename} (OCR)",
                        "file_type": img_result.file_type,
                        "sanitized_text": img_result.sanitized_ocr_text,
                    }
                )

            entity_dicts = [e.to_dict() for e in img_result.entities]
            state.audit.log_event(
                session_id=session_id,
                event_type="upload",
                entities=entity_dicts,
                provider=None,
                mode=domain_mode.value,
            )

            return UploadResponse(
                upload_id=str(uuid.uuid4()),
                filename=img_result.filename,
                file_type=img_result.file_type,
                entities=[EntityItem(**item) for item in entity_dicts],
                sanitized_preview=img_result.sanitized_ocr_text[:500],
                sanitized_text=img_result.sanitized_ocr_text,
                page_count=1,
                extracted_chars=len(img_result.sanitized_ocr_text),
                masked_image_base64=img_result.masked_image_base64,
            )

        page_ocr_fn = None
        if state.ocr_fn is not None or is_tesseract_configured(state.settings.tesseract_cmd):
            def _ocr_pdf_page(png_bytes: bytes) -> str:
                clean_img = strip_image_metadata(png_bytes, "pdf_page.png")
                ocr_runner = state.ocr_fn or run_tesseract_ocr
                text, _ = rebuild_text_and_boxes(ocr_runner(clean_img))
                return text

            page_ocr_fn = _ocr_pdf_page

        try:
            parsed = parse_document_bytes(filename, raw_bytes, page_ocr_fn=page_ocr_fn)
        except FileValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        sanitized = state.pseudonymizer.sanitize(
            session_id,
            parsed.text,
            lambda text: state.detector.detect(
                text,
                mode=domain_mode,
                use_gliner=use_gliner,
                score_threshold=threshold,
            ),
            leak_threshold=threshold,
            deny_terms=parsed_deny_terms,
        )

        state.pending_documents.setdefault(session_id, []).append(
            {
                "filename": parsed.filename,
                "file_type": parsed.file_type,
                "sanitized_text": sanitized.sanitized_text,
            }
        )

        entity_dicts = [e.to_dict() for e in sanitized.entities]
        state.audit.log_event(
            session_id=session_id,
            event_type="upload",
            entities=entity_dicts,
            provider=None,
            mode=domain_mode.value,
        )

        return UploadResponse(
            upload_id=str(uuid.uuid4()),
            filename=parsed.filename,
            file_type=parsed.file_type,
            entities=[EntityItem(**item) for item in entity_dicts],
            sanitized_preview=sanitized.sanitized_text[:500],
            sanitized_text=sanitized.sanitized_text,
            page_count=parsed.page_count,
            extracted_chars=len(parsed.text),
            masked_image_base64=None,
        )

    @application.get("/session/{session_id}/audit", response_model=AuditResponse)
    def get_session_audit(session_id: str, request: Request) -> AuditResponse:
        state: GatewayState = request.app.state.gateway
        records = state.audit.get_session_audit(session_id)
        return AuditResponse(session_id=session_id, records=records)

    @application.delete("/session/{session_id}", response_model=DeleteSessionResponse)
    def delete_session(session_id: str, request: Request) -> DeleteSessionResponse:
        state: GatewayState = request.app.state.gateway
        had_history = session_id in state.histories
        had_docs = session_id in state.pending_documents
        had_image = session_id in state.pending_images
        state.histories.pop(session_id, None)
        state.pending_documents.pop(session_id, None)
        state.pending_images.pop(session_id, None)
        deleted_db = state.vault.delete_session(session_id)

        if not (deleted_db or had_history or had_docs or had_image):
            raise HTTPException(status_code=404, detail="Session not found.")

        return DeleteSessionResponse(deleted=True, session_id=session_id)

    return application


app = create_app()
