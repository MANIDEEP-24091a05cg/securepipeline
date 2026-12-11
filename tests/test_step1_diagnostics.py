"""Step 1 tests: Presidio decision-process diagnostics, debug log isolation, and invoice_image.png."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import spacy
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.detector import SensitiveDataDetector
from backend.llm_client import LLMClient
from backend.main import create_app
from tests.test_phase6 import _synthetic_invoice_ocr

_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
_TEST_SPACY_MODEL = (
    "en_core_web_lg" if spacy.util.is_package("en_core_web_lg") else "en_core_web_sm"
)


@pytest.fixture(scope="module")
def shared_detector() -> SensitiveDataDetector:
    """Load spaCy + Presidio once for diagnostic tests."""
    return SensitiveDataDetector(spacy_model=_TEST_SPACY_MODEL, load_gliner=False)


def _test_settings(tmp_path: Path) -> Settings:
    return Settings(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "gateway.db",
        gemini_api_key="fake-gemini",
        gemini_model="gemini-3.5-flash-lite",
        groq_api_key="fake-groq",
        groq_model="openai/gpt-oss-120b",
        vault_key=Fernet.generate_key().decode("utf-8"),
        internal_domains=(),
        tesseract_cmd=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    )


def test_debug_diagnostics_on_invoice_image_and_chat(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """debug=True returns candidate diagnostics without raw values and logs locally only under data/."""
    invoice_bytes = (_SAMPLES_DIR / "invoice_image.png").read_bytes()
    settings = _test_settings(tmp_path)

    class _MockGem:
        def __init__(self) -> None:
            self.models = self

        def generate_content(self, **kwargs):
            return SimpleNamespace(text="Reviewed [[PERSON_1]].")

    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=_MockGem(), groq_client=None),
        ocr_fn=_synthetic_invoice_ocr,
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]

        # Upload invoice_image.png with debug=True
        up_res = client.post(
            "/upload",
            data={"session_id": sid, "mode": "finance", "sensitivity": "medium", "debug": "true"},
            files={"file": ("invoice_image.png", invoice_bytes, "image/png")},
        )
        assert up_res.status_code == 200
        up_body = up_res.json()
        details = up_body["detection_details"]
        assert len(details) >= 5
        for item in details:
            assert "raw_value" not in item
            assert set(item.keys()) == {
                "entity_type",
                "recognizer_name",
                "score",
                "kept",
                "drop_reason",
                "token",
            }
        # Verify GSTIN/PAN overlap produces a 'lost overlap' diagnostic entry
        assert any(not d["kept"] and d["drop_reason"] == "lost overlap" for d in details)

        # Ensure raw values never appear in JSON response
        for raw in ("Vikram Rao", "ABCDE1234F", "27ABCDE1234F1Z5", "1,25,000.50"):
            assert raw not in str(details)

        # Chat with debug=False returns empty detection_details
        c_off = client.post(
            "/chat",
            json={"session_id": sid, "message": "Check GSTIN 27ABCDE1234F1Z5", "debug": False},
        )
        assert c_off.status_code == 200
        assert c_off.json()["detection_details"] == []

        # Chat with debug=True returns diagnostics including below-threshold candidate (bare 10-digit mobile at medium)
        c_on = client.post(
            "/chat",
            json={"session_id": sid, "message": "Mobile 9876543210 on 15/03/2026.", "mode": "general", "sensitivity": "low", "debug": True},
        )
        assert c_on.status_code == 200
        c_details = c_on.json()["detection_details"]
        assert any(not d["kept"] and d["drop_reason"] in {"below threshold", "non-dob date"} for d in c_details)

    debug_log = tmp_path / "data" / "detection_debug.log"
    assert debug_log.exists()
    log_text = debug_log.read_text(encoding="utf-8")
    assert "ABCDE1234F" in log_text
