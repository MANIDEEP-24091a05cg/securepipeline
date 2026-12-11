"""Phase 6 tests: image_masker EXIF stripping, OCR masking, multimodal turn behavior, and Groq notice."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
import spacy
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from PIL import Image, ImageChops, PngImagePlugin

from backend.config import Settings
from backend.detector import SensitiveDataDetector
from backend.file_parser import MAX_UPLOAD_BYTES, FileValidationError
from backend.image_masker import mask_image_bytes
from backend.llm_client import FALLBACK_IMAGE_NOTICE, LLMClient
from backend.main import create_app
from backend.pseudonymizer import Pseudonymizer
from backend.vault import Vault

_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
_TEST_SPACY_MODEL = (
    "en_core_web_lg" if spacy.util.is_package("en_core_web_lg") else "en_core_web_sm"
)


@pytest.fixture(scope="module")
def shared_detector() -> SensitiveDataDetector:
    """Load spaCy + Presidio once for Phase 6 tests."""
    return SensitiveDataDetector(spacy_model=_TEST_SPACY_MODEL, load_gliner=False)


def _test_settings(tmp_path: Path) -> Settings:
    return Settings(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "gateway.db",
        gemini_api_key="fake-gemini",
        gemini_model="gemini-2.5-flash",
        groq_api_key="fake-groq",
        groq_model="llama-3.3-70b-versatile",
        vault_key=Fernet.generate_key().decode("utf-8"),
        internal_domains=(),
        tesseract_cmd=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    )


def _synthetic_invoice_ocr(_image: Image.Image) -> dict[str, list]:
    """Deterministic word-level OCR output matching samples/invoice_image.png line coordinates."""
    rows = [
        ("TAX", 40, 30, 58, 28, 1),
        ("INVOICE", 108, 30, 125, 28, 1),
        ("Customer:", 40, 95, 115, 24, 2),
        ("Vikram", 165, 95, 82, 24, 2),
        ("Rao", 255, 95, 48, 24, 2),
        ("PAN:", 40, 147, 56, 24, 3),
        ("ABCDE1234F", 106, 147, 145, 24, 3),
        ("Supplier", 40, 199, 90, 24, 4),
        ("GSTIN:", 138, 199, 80, 24, 4),
        ("27ABCDE1234F1Z5", 226, 199, 220, 24, 4),
        ("Subtotal:", 40, 251, 98, 24, 5),
        ("Rs.", 146, 251, 36, 24, 5),
        ("1,25,000.50", 190, 251, 130, 24, 5),
        ("GST", 40, 303, 52, 24, 6),
        ("18%:", 100, 303, 52, 24, 6),
        ("Rs.", 160, 303, 36, 24, 6),
        ("22,500.09", 204, 303, 110, 24, 6),
        ("Total", 40, 355, 56, 24, 7),
        ("Payable:", 104, 355, 92, 24, 7),
        ("Rs.", 204, 355, 36, 24, 7),
        ("1,47,500.59", 248, 355, 130, 24, 7),
    ]
    return {
        "text": [r[0] for r in rows],
        "left": [r[1] for r in rows],
        "top": [r[2] for r in rows],
        "width": [r[3] for r in rows],
        "height": [r[4] for r in rows],
        "block_num": [1 for _ in rows],
        "par_num": [1 for _ in rows],
        "line_num": [r[5] for r in rows],
    }


def test_mask_image_strips_exif_and_masks_detected_regions(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """Output PNG has zero EXIF/text metadata, differs in masked regions, and hides raw OCR values."""
    invoice_path = _SAMPLES_DIR / "invoice_image.png"
    assert invoice_path.exists()

    # Embed synthetic EXIF + PNG text metadata into a copy of the invoice image.
    with Image.open(invoice_path) as src:
        orig_rgb = src.convert("RGB")
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Author", "Sensitive Author Name")
        exif = orig_rgb.getexif()
        exif[0x013B] = "Vikram Rao Camera"  # Artist tag
        buf = io.BytesIO()
        orig_rgb.save(buf, format="PNG", pnginfo=meta, exif=exif.tobytes())
        raw_with_meta = buf.getvalue()

    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    pseudo = Pseudonymizer(vault)
    sid = vault.create_session()

    result = mask_image_bytes(
        filename="invoice_image.png",
        raw_bytes=raw_with_meta,
        session_id=sid,
        pseudonymizer=pseudo,
        detect_fn=lambda text: shared_detector.detect(text, mode="finance"),
        leak_threshold=0.6,
        ocr_fn=_synthetic_invoice_ocr,
    )

    for raw in ("Vikram Rao", "ABCDE1234F", "27ABCDE1234F1Z5", "1,25,000.50", "22,500.09", "1,47,500.59"):
        assert raw not in result.sanitized_ocr_text

    # Verify zero EXIF and zero text metadata remain on the output PNG.
    with Image.open(io.BytesIO(result.masked_png_bytes)) as masked_img:
        assert len(masked_img.getexif()) == 0
        assert "Author" not in masked_img.info
        assert "exif" not in masked_img.info

        # Detected region around "Vikram Rao" (y=95..120, x=160..310) must differ from original.
        diff_region = ImageChops.difference(
            orig_rgb.crop((160, 90, 320, 125)),
            masked_img.convert("RGB").crop((160, 90, 320, 125)),
        )
        assert diff_region.getbbox() is not None

        # Untouched bottom-right whitespace corner remains unchanged.
        untouched_diff = ImageChops.difference(
            orig_rgb.crop((800, 380, 950, 430)),
            masked_img.convert("RGB").crop((800, 380, 950, 430)),
        )
        assert untouched_diff.getbbox() is None


def test_image_validation_rejects_oversized_and_corrupt_files(tmp_path: Path) -> None:
    """Oversized (>10 MB) and invalid image payloads fail cleanly with FileValidationError."""
    vault = Vault(tmp_path / "vault.db", Fernet.generate_key().decode("utf-8"))
    pseudo = Pseudonymizer(vault)
    sid = vault.create_session()

    with pytest.raises(FileValidationError, match="10 MB"):
        mask_image_bytes(
            filename="big.png",
            raw_bytes=b"\x89PNG" + b"0" * MAX_UPLOAD_BYTES,
            session_id=sid,
            pseudonymizer=pseudo,
            detect_fn=lambda _: [],
            ocr_fn=_synthetic_invoice_ocr,
        )

    with pytest.raises(FileValidationError, match="Could not decode image"):
        mask_image_bytes(
            filename="broken.webp",
            raw_bytes=b"not-a-valid-image",
            session_id=sid,
            pseudonymizer=pseudo,
            detect_fn=lambda _: [],
            ocr_fn=_synthetic_invoice_ocr,
        )


def test_upload_image_attaches_masked_png_once_and_groq_fallback_sets_notice(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """Next /chat sends masked image + sanitized OCR once; Groq fallback sets notice and uses OCR text."""
    invoice_bytes = (_SAMPLES_DIR / "invoice_image.png").read_bytes()
    settings = _test_settings(tmp_path)

    class _RecordingGemini:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.models = self

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(text="Checked [[PERSON_1]] invoice [[AMOUNT_1]].")

    class _UnusedGroq:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            raise AssertionError("Groq should not be called")

    gemini = _RecordingGemini()
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=gemini, groq_client=_UnusedGroq()),
        ocr_fn=_synthetic_invoice_ocr,
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]
        up_res = client.post(
            "/upload",
            data={"session_id": sid, "mode": "finance", "sensitivity": "medium"},
            files={"file": ("invoice_image.png", invoice_bytes, "image/png")},
        )
        assert up_res.status_code == 200
        up_body = up_res.json()
        assert up_body["masked_image_base64"] is not None
        assert up_body["requires_approval"] is True
        assert base64.b64decode(up_body["masked_image_base64"]).startswith(b"\x89PNG")
        assert "Vikram Rao" not in up_body["sanitized_preview"]

        # Approve the staged image before sending to the cloud model.
        app_res = client.post(
            f"/upload/{up_body['upload_id']}/approve",
            json={"session_id": sid},
        )
        assert app_res.status_code == 200
        assert app_res.json()["approved"] is True

        # Turn 1: image + OCR text sent together.
        c1 = client.post(
            "/chat",
            json={"session_id": sid, "message": "Verify this invoice.", "mode": "finance"},
        )
        assert c1.status_code == 200
        assert c1.json()["notice"] is None
        assert len(gemini.calls[0]["contents"][-1].parts) == 2

        # Turn 2: no image part attached; relies on history.
        c2 = client.post(
            "/chat",
            json={"session_id": sid, "message": "What was the PAN?", "mode": "finance"},
        )
        assert c2.status_code == 200
        assert len(gemini.calls[1]["contents"][-1].parts) == 1

    # Verify zero raw values reached Gemini in OCR text.
    sent_text = "".join(
        part.text
        for call in gemini.calls
        for content in call["contents"]
        for part in content.parts
        if getattr(part, "text", None)
    )
    for raw in ("Vikram Rao", "ABCDE1234F", "27ABCDE1234F1Z5", "1,25,000.50"):
        assert raw not in sent_text

    # Now test Gemini failing -> Groq fallback with image notice.
    class _FailingGemini:
        def __init__(self) -> None:
            self.models = self

        def generate_content(self, **kwargs):
            raise RuntimeError("Gemini unavailable")

    class _RecordingGroq:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="OCR fallback ok for [[PERSON_1]]."))]
            )

    groq = _RecordingGroq()
    app_fb = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=_FailingGemini(), groq_client=groq),
        ocr_fn=_synthetic_invoice_ocr,
    )
    with TestClient(app_fb) as client:
        sid_fb = client.post("/session").json()["session_id"]
        up_fb = client.post(
            "/upload",
            data={"session_id": sid_fb, "mode": "finance", "sensitivity": "medium"},
            files={"file": ("invoice_image.png", invoice_bytes, "image/png")},
        )
        assert up_fb.status_code == 200
        assert client.post(
            f"/upload/{up_fb.json()['upload_id']}/approve",
            json={"session_id": sid_fb},
        ).status_code == 200
        fb_res = client.post(
            "/chat",
            json={"session_id": sid_fb, "message": "Read the invoice.", "mode": "finance"},
        )
        assert fb_res.status_code == 200
        fb_body = fb_res.json()
        assert fb_body["provider"] == "groq"
        assert fb_body["notice"] is not None
        assert FALLBACK_IMAGE_NOTICE in fb_body["notice"]
        assert "Vikram Rao" not in str(groq.calls)
