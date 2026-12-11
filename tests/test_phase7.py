"""Phase 7 tests: GLiNER second-pass NER, OpenCV face/QR redaction, and security leak regression."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import spacy
from cryptography.fernet import Fernet
from PIL import Image

from backend.config import load_settings
from backend.detector import DomainMode, SensitiveDataDetector
from backend.image_masker import load_vision_redactors, mask_image_bytes
from backend.llm_client import LLMClient, LLMUnavailableError
from backend.math_engine import UNVERIFIED_PLACEHOLDER, evaluate_response
from backend.pseudonymizer import Pseudonymizer
from backend.vault import Vault

_TEST_SPACY_MODEL = (
    "en_core_web_lg" if spacy.util.is_package("en_core_web_lg") else "en_core_web_sm"
)


@pytest.fixture(scope="module")
def gliner_detector() -> SensitiveDataDetector:
    """Load spaCy + Presidio + GLiNER small model once for Phase 7 tests."""
    return SensitiveDataDetector(spacy_model=_TEST_SPACY_MODEL, load_gliner=True)


def test_gliner_second_pass_detects_organizations_and_hospitals(
    gliner_detector: SensitiveDataDetector, tmp_path: Path
) -> None:
    """GLiNER toggle catches ORGANIZATION and medical HOSPITAL spans and merges via overlap resolution."""
    assert gliner_detector._gliner is not None

    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    pseudo = Pseudonymizer(vault)

    sid_off = vault.create_session()
    org_text = "Vikram Rao signed an agreement with Acme Logistics Pvt Ltd."
    res_off = pseudo.sanitize(
        sid_off,
        org_text,
        lambda s: gliner_detector.detect(s, mode=DomainMode.GENERAL, use_gliner=False),
    )
    assert "Acme Logistics" in res_off.sanitized_text

    sid_on = vault.create_session()
    res_on = pseudo.sanitize(
        sid_on,
        org_text,
        lambda s: gliner_detector.detect(s, mode=DomainMode.GENERAL, use_gliner=True),
    )
    assert "Acme Logistics" not in res_on.sanitized_text
    assert any(e.type == "ORGANIZATION" for e in res_on.entities)

    sid_med = vault.create_session()
    med_text = "Patient Priya Nair admitted at Sunrise Care Hospital for hypertension."
    res_med = pseudo.sanitize(
        sid_med,
        med_text,
        lambda s: gliner_detector.detect(s, mode=DomainMode.MEDICAL, use_gliner=True),
    )
    assert "Sunrise Care Hospital" not in res_med.sanitized_text
    assert "hypertension" in res_med.sanitized_text
    assert any(e.type == "HOSPITAL" for e in res_med.entities)


def test_opencv_blur_redacts_qr_codes_and_loads_face_cascade(tmp_path: Path) -> None:
    """OpenCV VisionRedactors loads Haar face cascade and blurs QR codes in uploaded images."""
    redactors = load_vision_redactors()
    assert not redactors.face_cascade.empty()

    # Generate a synthetic QR code using OpenCV QRCodeEncoder and place it on a white canvas.
    encoder = cv2.QRCodeEncoder_create()
    qr_matrix = encoder.encode("https://secret-internal.corp.internal/token=XYZ999")
    # Upscale QR code cleanly with nearest-neighbor and add quiet zone border.
    qr_large = cv2.resize(qr_matrix, (240, 240), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((320, 320, 3), 255, dtype=np.uint8)
    qr_rgb = cv2.cvtColor(qr_large, cv2.COLOR_GRAY2RGB)
    canvas[40:280, 40:280] = qr_rgb

    # Confirm QR is readable BEFORE masking.
    pre_text, _, _ = cv2.QRCodeDetector().detectAndDecode(canvas)
    assert "secret-internal" in pre_text

    buf = io.BytesIO()
    Image.fromarray(canvas).save(buf, format="PNG")

    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    pseudo = Pseudonymizer(vault)
    sid = vault.create_session()

    result = mask_image_bytes(
        filename="qr_badge.png",
        raw_bytes=buf.getvalue(),
        session_id=sid,
        pseudonymizer=pseudo,
        detect_fn=lambda _: [],
        ocr_fn=lambda _: {"text": [], "left": [], "top": [], "width": [], "height": []},
        vision_redactors=redactors,
    )

    with Image.open(io.BytesIO(result.masked_png_bytes)) as masked_img:
        masked_arr = np.array(masked_img.convert("RGB"))
    post_text, _, _ = cv2.QRCodeDetector().detectAndDecode(masked_arr)
    assert post_text == ""


def test_security_audit_logs_never_expose_raw_vault_amounts_or_sdk_payloads(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Security regression: failed <calc> parsing and LLM errors never log raw sensitive values."""
    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    sid = vault.create_session()
    vault.get_or_create_token(sid, "AMOUNT", "INR 2.5 lakh SECRET_RAW_MARKER")

    with caplog.at_level(logging.DEBUG):
        res = evaluate_response(sid, "Calc: <calc>[[AMOUNT_1]] * 2</calc>", vault)

    assert res.text == f"Calc: {UNVERIFIED_PLACEHOLDER}"
    assert "SECRET_RAW_MARKER" not in caplog.text
    assert "2.5 lakh" not in caplog.text

    # Verify LLM failure logging omits sensitive prompt/exception text.
    class _FailingGem:
        def __init__(self) -> None:
            self.models = self

        def generate_content(self, **kwargs):
            raise RuntimeError("INTERNAL_ERR_BODY_DO_NOT_LOG")

    class _FailingGroq:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            raise RuntimeError("GROQ_ERR_BODY_DO_NOT_LOG")

    cfg = load_settings()
    client = LLMClient(cfg, gemini_client=_FailingGem(), groq_client=_FailingGroq())
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMUnavailableError):
            client.generate("Sanitized [[PERSON_1]]")

    assert "INTERNAL_ERR_BODY_DO_NOT_LOG" not in caplog.text
    assert "GROQ_ERR_BODY_DO_NOT_LOG" not in caplog.text
