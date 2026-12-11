"""FastAPI backend for Privacy Gateway / ShieldAI."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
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
    ManualRegionBox,
    OcrFn,
    VisionRedactors,
    apply_manual_regions,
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
from backend.pseudonymizer import CandidateDiagnostic, Pseudonymizer, SanitizeResult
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


def _write_detection_debug_log(
    data_dir: Path,
    session_id: str,
    source: str,
    diagnostics: Sequence[CandidateDiagnostic],
) -> None:
    """Append raw-value detection diagnostics strictly to gitignored data/detection_debug.log."""
    if not diagnostics:
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "detection_debug.log"
    timestamp = datetime.now(timezone.utc).isoformat()
    with log_path.open("a", encoding="utf-8") as fh:
        for diag in diagnostics:
            entry = {
                "timestamp": timestamp,
                "session_id": session_id,
                "source": source,
                **diag.to_public_dict(),
                "raw_value": diag.raw_value,
            }
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _run_sanitize_with_debug(
    state: GatewayState,
    session_id: str,
    text: str,
    domain_mode: DomainMode,
    use_gliner: bool,
    threshold: float,
    deny_terms: Sequence[str],
    debug: bool,
    source: str,
) -> tuple[SanitizeResult, list[DetectionDetailItem]]:
    """Run sanitization and optionally collect Presidio decision-process diagnostics."""
    if not debug:
        sanitized = state.pseudonymizer.sanitize(
            session_id,
            text,
            lambda sample: state.detector.detect(
                sample,
                mode=domain_mode,
                use_gliner=use_gliner,
                score_threshold=threshold,
            ),
            leak_threshold=threshold,
            deny_terms=deny_terms,
        )
        return sanitized, []

    pre_dropped: list[CandidateDiagnostic] = []
    diagnostics_out: list[CandidateDiagnostic] = []
    first_call = {"done": False}

    def _detect_with_diag(sample: str):
        if not first_call["done"]:
            first_call["done"] = True
            spans, dropped = state.detector.detect_with_diagnostics(
                sample,
                mode=domain_mode,
                use_gliner=use_gliner,
                score_threshold=threshold,
            )
            pre_dropped.extend(dropped)
            return spans
        return state.detector.detect(
            sample,
            mode=domain_mode,
            use_gliner=use_gliner,
            score_threshold=threshold,
        )

    sanitized = state.pseudonymizer.sanitize(
        session_id,
        text,
        _detect_with_diag,
        leak_threshold=threshold,
        deny_terms=deny_terms,
        pre_dropped_diagnostics=pre_dropped,
        diagnostics_out=diagnostics_out,
    )
    _write_detection_debug_log(state.settings.data_dir, session_id, source, diagnostics_out)
    details = [DetectionDetailItem(**d.to_public_dict()) for d in diagnostics_out]
    return sanitized, details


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
    debug: bool = False


class DetectionDetailItem(BaseModel):
    """Diagnostic candidate entry exposed to UI when debug=True (never contains raw values)."""

    entity_type: str
    recognizer_name: str
    score: float
    kept: bool
    drop_reason: str | None = None
    token: str | None = None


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
    detection_details: list[DetectionDetailItem] = Field(default_factory=list)


class AuditResponse(BaseModel):
    """Response payload for GET /session/{session_id}/audit."""

    session_id: str
    records: list[dict[str, Any]]


class DeleteSessionResponse(BaseModel):
    """Response payload for DELETE /session/{session_id}."""

    deleted: bool
    session_id: str


class ImageDebugItem(BaseModel):
    """Metadata-only image detection stats shown under debug mode (never raw values)."""

    sanitized_ocr_text: str = ""
    cascade_plate_count: int = 0
    color_shape_plate_count: int = 0
    total_plate_count: int = 0
    face_count: int = 0
    qr_count: int = 0
    barcode_count: int = 0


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
    requires_approval: bool = False
    detection_details: list[DetectionDetailItem] = Field(default_factory=list)
    image_debug: ImageDebugItem | None = None


class ManualRegionItem(BaseModel):
    """User-drawn rectangular region in image pixel coordinates."""

    x: float
    y: float
    width: float = Field(..., gt=0)
    height: float = Field(..., gt=0)


class ManualRegionsRequest(BaseModel):
    """Request payload for POST /upload/{upload_id}/regions."""

    session_id: str
    regions: list[ManualRegionItem] = Field(..., min_length=1)


class ManualRegionsResponse(BaseModel):
    """Response payload for POST /upload/{upload_id}/regions."""

    upload_id: str
    masked_image_base64: str
    entities: list[EntityItem]
    added_entities: list[EntityItem]
    manual_region_count: int


class UploadReviewRequest(BaseModel):
    """Request payload for approving or rejecting a staged image upload."""

    session_id: str


class UploadApproveResponse(BaseModel):
    """Response payload for POST /upload/{upload_id}/approve."""

    approved: bool
    upload_id: str
    filename: str


class UploadRejectResponse(BaseModel):
    """Response payload for POST /upload/{upload_id}/reject."""

    rejected: bool
    upload_id: str
    filename: str


@dataclass
class StagedImageUpload:
    """In-memory staged masked image held until explicit human approval or rejection."""

    upload_id: str
    session_id: str
    filename: str
    file_type: str
    sanitized_ocr_text: str
    entities: list[dict[str, str]]
    masked_png_bytes: bytes
    mode: str
    manual_region_count: int = 0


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
    staged_uploads: dict[str, StagedImageUpload] = field(default_factory=dict)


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
        sanitized, detection_details = _run_sanitize_with_debug(
            state=state,
            session_id=payload.session_id,
            text=payload.message,
            domain_mode=domain_mode,
            use_gliner=payload.use_gliner,
            threshold=threshold,
            deny_terms=payload.deny_terms,
            debug=payload.debug,
            source="chat",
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
            detection_details=detection_details,
        )

    @application.post("/upload", response_model=UploadResponse)
    async def upload_file(
        request: Request,
        session_id: str = Form(...),
        mode: str = Form("general"),
        sensitivity: str = Form("medium"),
        use_gliner: bool = Form(False),
        deny_terms: list[str] = Form(default=[]),
        debug: bool = Form(False),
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
            img_pre_dropped: list[CandidateDiagnostic] = []
            img_first_call = {"done": False}

            def _img_detect(sample: str):
                if debug and not img_first_call["done"]:
                    img_first_call["done"] = True
                    spans, dropped = state.detector.detect_with_diagnostics(
                        sample,
                        mode=domain_mode,
                        use_gliner=use_gliner,
                        score_threshold=threshold,
                    )
                    img_pre_dropped.extend(dropped)
                    return spans
                return state.detector.detect(
                    sample,
                    mode=domain_mode,
                    use_gliner=use_gliner,
                    score_threshold=threshold,
                )

            try:
                img_result = mask_image_bytes(
                    filename=filename,
                    raw_bytes=raw_bytes,
                    session_id=session_id,
                    pseudonymizer=state.pseudonymizer,
                    detect_fn=_img_detect,
                    leak_threshold=threshold,
                    ocr_fn=state.ocr_fn,
                    vision_redactors=state.vision_redactors,
                    deny_terms=parsed_deny_terms,
                    pre_dropped_diagnostics=img_pre_dropped,
                    collect_diagnostics=debug,
                )
            except FileValidationError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

            if debug:
                _write_detection_debug_log(
                    state.settings.data_dir,
                    session_id,
                    f"upload:{img_result.filename}",
                    img_result.diagnostics,
                )

            upload_id = str(uuid.uuid4())
            entity_dicts = [e.to_dict() for e in img_result.entities]

            # Hold masked image in staging until the user explicitly approves it.
            state.staged_uploads[upload_id] = StagedImageUpload(
                upload_id=upload_id,
                session_id=session_id,
                filename=img_result.filename,
                file_type=img_result.file_type,
                sanitized_ocr_text=img_result.sanitized_ocr_text,
                entities=list(entity_dicts),
                masked_png_bytes=img_result.masked_png_bytes,
                mode=domain_mode.value,
            )

            state.audit.log_event(
                session_id=session_id,
                event_type="upload",
                entities=entity_dicts,
                provider=None,
                mode=domain_mode.value,
            )

            image_debug_payload: ImageDebugItem | None = None
            if debug and img_result.image_debug is not None:
                image_debug_payload = ImageDebugItem(
                    sanitized_ocr_text=img_result.image_debug.sanitized_ocr_text,
                    cascade_plate_count=img_result.image_debug.cascade_plate_count,
                    color_shape_plate_count=img_result.image_debug.color_shape_plate_count,
                    total_plate_count=img_result.image_debug.total_plate_count,
                    face_count=img_result.image_debug.face_count,
                    qr_count=img_result.image_debug.qr_count,
                    barcode_count=img_result.image_debug.barcode_count,
                )

            return UploadResponse(
                upload_id=upload_id,
                filename=img_result.filename,
                file_type=img_result.file_type,
                entities=[EntityItem(**item) for item in entity_dicts],
                sanitized_preview=img_result.sanitized_ocr_text[:500],
                sanitized_text=img_result.sanitized_ocr_text,
                page_count=1,
                extracted_chars=len(img_result.sanitized_ocr_text),
                masked_image_base64=img_result.masked_image_base64,
                requires_approval=True,
                detection_details=[
                    DetectionDetailItem(**d.to_public_dict())
                    for d in img_result.diagnostics
                ],
                image_debug=image_debug_payload,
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

        sanitized, doc_details = _run_sanitize_with_debug(
            state=state,
            session_id=session_id,
            text=parsed.text,
            domain_mode=domain_mode,
            use_gliner=use_gliner,
            threshold=threshold,
            deny_terms=parsed_deny_terms,
            debug=debug,
            source=f"upload:{parsed.filename}",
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
            detection_details=doc_details,
        )

    @application.post("/upload/{upload_id}/regions", response_model=ManualRegionsResponse)
    def add_manual_regions(
        upload_id: str,
        payload: ManualRegionsRequest,
        request: Request,
    ) -> ManualRegionsResponse:
        state: GatewayState = request.app.state.gateway
        staged = state.staged_uploads.get(upload_id)
        if staged is None or staged.session_id != payload.session_id:
            raise HTTPException(status_code=404, detail="Staged image upload not found.")

        boxes = [
            ManualRegionBox(
                x=int(round(item.x)),
                y=int(round(item.y)),
                width=int(round(item.width)),
                height=int(round(item.height)),
            )
            for item in payload.regions
        ]
        try:
            updated_png, updated_b64, added_entities = apply_manual_regions(
                staged.masked_png_bytes,
                boxes,
                start_index=staged.manual_region_count + 1,
            )
        except FileValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        staged.masked_png_bytes = updated_png
        staged.entities.extend(added_entities)
        staged.manual_region_count += len(added_entities)

        state.audit.log_event(
            session_id=staged.session_id,
            event_type="upload_regions",
            entities=added_entities,
            provider=None,
            mode=staged.mode,
        )

        return ManualRegionsResponse(
            upload_id=upload_id,
            masked_image_base64=updated_b64,
            entities=[EntityItem(**item) for item in staged.entities],
            added_entities=[EntityItem(**item) for item in added_entities],
            manual_region_count=staged.manual_region_count,
        )

    @application.post("/upload/{upload_id}/approve", response_model=UploadApproveResponse)
    def approve_staged_upload(
        upload_id: str,
        payload: UploadReviewRequest,
        request: Request,
    ) -> UploadApproveResponse:
        state: GatewayState = request.app.state.gateway
        staged = state.staged_uploads.get(upload_id)
        if staged is None or staged.session_id != payload.session_id:
            raise HTTPException(status_code=404, detail="Staged image upload not found.")

        state.staged_uploads.pop(upload_id, None)
        state.pending_images[staged.session_id] = staged.masked_png_bytes
        if staged.sanitized_ocr_text:
            state.pending_documents.setdefault(staged.session_id, []).append(
                {
                    "filename": f"{staged.filename} (OCR)",
                    "file_type": staged.file_type,
                    "sanitized_text": staged.sanitized_ocr_text,
                }
            )

        state.audit.log_event(
            session_id=staged.session_id,
            event_type="upload_approve",
            entities=[],
            provider=None,
            mode=staged.mode,
        )

        return UploadApproveResponse(
            approved=True,
            upload_id=upload_id,
            filename=staged.filename,
        )

    @application.post("/upload/{upload_id}/reject", response_model=UploadRejectResponse)
    def reject_staged_upload(
        upload_id: str,
        payload: UploadReviewRequest,
        request: Request,
    ) -> UploadRejectResponse:
        state: GatewayState = request.app.state.gateway
        staged = state.staged_uploads.get(upload_id)
        if staged is None or staged.session_id != payload.session_id:
            raise HTTPException(status_code=404, detail="Staged image upload not found.")

        state.staged_uploads.pop(upload_id, None)
        state.audit.log_event(
            session_id=staged.session_id,
            event_type="upload_reject",
            entities=[],
            provider=None,
            mode=staged.mode,
        )

        return UploadRejectResponse(
            rejected=True,
            upload_id=upload_id,
            filename=staged.filename,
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
        staged_ids = [
            uid for uid, item in state.staged_uploads.items() if item.session_id == session_id
        ]
        had_staged = bool(staged_ids)
        for uid in staged_ids:
            state.staged_uploads.pop(uid, None)
        state.histories.pop(session_id, None)
        state.pending_documents.pop(session_id, None)
        state.pending_images.pop(session_id, None)
        deleted_db = state.vault.delete_session(session_id)

        if not (deleted_db or had_history or had_docs or had_image or had_staged):
            raise HTTPException(status_code=404, detail="Session not found.")

        return DeleteSessionResponse(deleted=True, session_id=session_id)

    return application


app = create_app()
