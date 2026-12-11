"""Tests for Bug 2–4 fixes: .env root resolution, /health, readable errors, deny_terms, PDF OCR."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import spacy
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from backend.config import BASE_DIR, load_settings
from backend.detector import SensitiveDataDetector
from backend.llm_client import LLMClient
from backend.main import create_app

_TEST_SPACY_MODEL = (
    "en_core_web_lg" if spacy.util.is_package("en_core_web_lg") else "en_core_web_sm"
)


@pytest.fixture(scope="module")
def shared_detector() -> SensitiveDataDetector:
    """Load spaCy + Presidio once for bugfix verification tests."""
    return SensitiveDataDetector(spacy_model=_TEST_SPACY_MODEL, load_gliner=False)


def _test_settings(tmp_path: Path) -> object:
    from backend.config import Settings

    return Settings(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "gateway.db",
        gemini_api_key="fake-gemini-secret-key",
        gemini_model="gemini-3.5-flash-lite",
        groq_api_key="fake-groq-secret-key",
        groq_model="openai/gpt-oss-120b",
        vault_key=Fernet.generate_key().decode("utf-8"),
        internal_domains=(),
        tesseract_cmd=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    )


def test_load_settings_resolves_project_root_env_regardless_of_cwd(monkeypatch) -> None:
    """load_settings() uses BASE_DIR/.env even when current working directory is backend/."""
    monkeypatch.chdir(BASE_DIR / "backend")
    for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY", "GROQ_MODEL"):
        monkeypatch.delenv(key, raising=False)

    cfg = load_settings()
    assert cfg.base_dir == BASE_DIR
    assert cfg.gemini_model == "gemini-3.5-flash-lite"
    assert cfg.groq_model == "openai/gpt-oss-120b"


def test_health_endpoint_reports_configured_booleans_and_models_without_keys(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """GET /health reports provider configured booleans and model names, never API keys."""
    settings = _test_settings(tmp_path)
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=SimpleNamespace(models=None), groq_client=None),
    )

    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()

    assert body == {
        "status": "ok",
        "gemini_configured": True,
        "gemini_model": "gemini-3.5-flash-lite",
        "groq_configured": True,
        "groq_model": "openai/gpt-oss-120b",
    }
    assert "fake-gemini-secret-key" not in res.text
    assert "fake-groq-secret-key" not in res.text


def test_deny_term_project_falcon_masked_case_insensitively_in_chat_and_upload(
    tmp_path: Path, shared_detector: SensitiveDataDetector, caplog: pytest.LogCaptureFixture
) -> None:
    """deny_terms mask 'Project Falcon' -> [[CUSTOM_1]] in /chat and /upload without logging terms."""
    settings = _test_settings(tmp_path)

    class _CapturingGem:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.models = self

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            last_user = kwargs["contents"][-1].parts[0].text
            return SimpleNamespace(text=f"Ack: {last_user}")

    gem = _CapturingGem()
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=gem, groq_client=None),
    )

    with caplog.at_level(logging.INFO), TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]

        # Chat case-insensitive check
        c_res = client.post(
            "/chat",
            json={
                "session_id": sid,
                "message": "Briefing on project falcon and PROJECT FALCON budget.",
                "deny_terms": ["Project Falcon"],
            },
        )
        assert c_res.status_code == 200
        body = c_res.json()
        assert body["sanitized_prompt"] == "Briefing on [[CUSTOM_1]] and [[CUSTOM_1]] budget."
        assert "project falcon" not in str(gem.calls).lower()

        # Upload with deny_terms check
        up_res = client.post(
            "/upload",
            data={
                "session_id": sid,
                "mode": "general",
                "sensitivity": "medium",
                "deny_terms": json.dumps(["Codename Nebula"]),
            },
            files={"file": ("memo.txt", b"Secret memo about codename nebula launch.", "text/plain")},
        )
        assert up_res.status_code == 200
        assert "[[CUSTOM_2]]" in up_res.json()["sanitized_preview"]
        assert "nebula" not in up_res.json()["sanitized_preview"].lower()

    assert "deny_terms_count=1" in caplog.text
    assert "Project Falcon" not in caplog.text
    assert "Codename Nebula" not in caplog.text


def test_pdf_upload_returns_page_count_extracted_chars_full_text_and_ocr_fallback(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """/upload returns page_count, extracted_chars, full sanitized_text, and OCRs sparse PDF pages."""
    import pymupdf

    # Build a 2-page PDF: Page 1 has normal selectable text (>50 chars); Page 2 is sparse (<50 chars).
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Page 1 Invoice Summary for Vikram Rao.\n"
        "PAN: ABCDE1234F, GSTIN: 27ABCDE1234F1Z5.\n"
        "Subtotal payable: Rs. 1,25,000.50.",
    )
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Scan")  # < 50 chars -> triggers OCR fallback!
    pdf_bytes = doc.tobytes()
    doc.close()

    ocr_calls = {"count": 0}

    def _mock_pdf_ocr(_img) -> dict[str, list]:
        ocr_calls["count"] += 1
        return {
            "text": ["Page", "2", "Account", "No:", "987654321012", "IFSC:", "SBIN0001234"],
            "left": [10, 50, 80, 140, 180, 300, 350],
            "top": [10, 10, 10, 10, 10, 10, 10],
            "width": [30, 20, 50, 30, 110, 40, 100],
            "height": [20] * 7,
            "block_num": [1] * 7,
            "par_num": [1] * 7,
            "line_num": [1] * 7,
        }

    settings = _test_settings(tmp_path)
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=SimpleNamespace(models=None), groq_client=None),
        ocr_fn=_mock_pdf_ocr,
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]
        res = client.post(
            "/upload",
            data={"session_id": sid, "mode": "finance", "sensitivity": "medium"},
            files={"file": ("two_page_scan.pdf", pdf_bytes, "application/pdf")},
        )
        assert res.status_code == 200
        body = res.json()

    assert ocr_calls["count"] == 1
    assert body["page_count"] == 2
    assert body["extracted_chars"] > 100
    assert "sanitized_text" in body
    assert "987654321012" not in body["sanitized_text"]
    assert "SBIN0001234" not in body["sanitized_text"]
    assert "[[BANK_ACCOUNT_1]]" in body["sanitized_text"]
    assert "[[IFSC_1]]" in body["sanitized_text"]


def test_streamlit_typed_chat_input_wiretap_and_normal_views(
    tmp_path: Path, shared_detector: SensitiveDataDetector, monkeypatch
) -> None:
    """Typed st.chat_input goes through send_message() and renders restored answer left, sanitized prompt right."""
    from streamlit.testing.v1 import AppTest

    import frontend.app as fe_app

    settings = _test_settings(tmp_path)

    class _MockGem:
        def __init__(self) -> None:
            self.models = self

        def generate_content(self, **kwargs):
            return SimpleNamespace(text="Approved payment to [[PERSON_1]] for [[AMOUNT_1]].")

    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=_MockGem(), groq_client=None),
    )

    with TestClient(app) as client:
        monkeypatch.setattr(
            fe_app.httpx,
            "post",
            lambda url, **kw: client.post(
                url.removeprefix(fe_app.BACKEND_URL),
                json=kw.get("json"),
                data=kw.get("data"),
                files=kw.get("files"),
            ),
        )
        monkeypatch.setattr(
            fe_app.httpx,
            "get",
            lambda url, **kw: client.get(url.removeprefix(fe_app.BACKEND_URL)),
        )
        monkeypatch.setattr(
            fe_app.httpx,
            "delete",
            lambda url, **kw: client.delete(url.removeprefix(fe_app.BACKEND_URL)),
        )

        at = AppTest.from_file(str(BASE_DIR / "frontend" / "app.py"), default_timeout=30)
        at.run()

        # Enable Wiretap view toggle (index 1 in main/sidebar toggles: 0=GLiNER, 1=Wiretap view)
        wiretap_toggle = [t for t in at.toggle if t.label == "Wiretap view"][0]
        wiretap_toggle.set_value(True).run()

        # Type a sensitive message into st.chat_input and submit
        typed_msg = "Calculate 18% GST for Vikram Rao on ₹1,25,000.50."
        at.chat_input[0].set_value(typed_msg).run()

        assert not at.exception
        messages = at.session_state["messages"]
        assert len(messages) == 1
        ex = messages[0]
        for key in (
            "user_text",
            "sanitized_prompt",
            "answer",
            "raw_llm_response",
            "entities",
            "calculations",
            "notice",
        ):
            assert key in ex

        assert ex["user_text"] == typed_msg
        assert "[[PERSON_1]]" in ex["sanitized_prompt"]
        assert "[[AMOUNT_1]]" in ex["sanitized_prompt"]
        assert "Vikram Rao" not in ex["sanitized_prompt"]
        assert "1,25,000.50" not in ex["sanitized_prompt"]
        assert ex["answer"] == "Approved payment to Vikram Rao for ₹1,25,000.50."
        assert ex["raw_llm_response"] == "Approved payment to [[PERSON_1]] for [[AMOUNT_1]]."

        # Inspect rendered Wiretap columns in Streamlit AppTest
        all_markdown = "\n".join(m.value for m in at.markdown)
        assert "👤 Your view" in all_markdown
        assert "☁️ What the cloud saw" in all_markdown
        # Cloud column HTML has tokens, never raw values
        cloud_htmls = [m.value for m in at.markdown if "[[PERSON_1]]" in m.value]
        assert len(cloud_htmls) >= 2
        for chunk in cloud_htmls:
            assert "Vikram Rao" not in chunk
            assert "1,25,000.50" not in chunk

        # Left column chat messages contain restored user_text & answer (via st.write -> markdown)
        left_texts = [
            m.value
            for m in at.main.markdown
            if "Approved payment to Vikram Rao for ₹1,25,000.50." in m.value
        ]
        assert len(left_texts) == 1

        # Toggle Wiretap view OFF and verify normal view renders user_text and restored answer
        wiretap_toggle_off = [t for t in at.toggle if t.label == "Wiretap view"][0]
        wiretap_toggle_off.set_value(False).run()
        assert not at.exception
        normal_texts = [
            m.value
            for m in at.main.markdown
            if "Approved payment to Vikram Rao for ₹1,25,000.50." in m.value
        ]
        assert len(normal_texts) == 1


@pytest.mark.parametrize(
    "amount_expr",
    [
        "₹4000",
        "Rs 4000",
        "Rs. 4,000",
        "INR 4000",
        "$4000",
        "USD 4000",
        "€4000",
        "4000 rupees",
        "4000 rs",
        "4,000/-",
        "4000 INR",
        "4000 dollars",
        "4000 USD",
        "4000 euros",
        "1,25,000.50 rupees",
        "Rs. 1,25,000/-",
        "4000 Rupees",
        "4000 RUPEES",
    ],
)
def test_amount_formats_detected_above_medium_threshold_in_non_code_modes(
    shared_detector: SensitiveDataDetector, amount_expr: str
) -> None:
    """All prefix, suffix, Indian-grouped, /- and case variants detect as AMOUNT >= 0.6 outside code mode."""
    sentence = f"I have {amount_expr}. Can I buy a game?"
    for mode in ("general", "finance", "legal", "medical"):
        spans = shared_detector.detect(sentence, mode=mode, score_threshold=0.6)
        amount_spans = [s for s in spans if s.entity_type == "AMOUNT" and s.score >= 0.6]
        assert amount_spans, f"Expected AMOUNT >= 0.6 for {amount_expr!r} in mode={mode}"
        matched = sentence[amount_spans[0].start : amount_spans[0].end]
        assert matched == amount_expr

    # Disabled in code mode
    code_spans = shared_detector.detect(sentence, mode="code", score_threshold=0.6)
    assert not any(s.entity_type == "AMOUNT" for s in code_spans)


@pytest.mark.parametrize(
    "non_amount_text",
    [
        "My game ID is 4000 and I want 3 copies.",
        "Notice under Section 138 of the Negotiable Instruments Act.",
        "Filed in the year 2024 with reference 12345.",
    ],
)
def test_bare_numbers_sections_and_years_not_detected_as_amount(
    shared_detector: SensitiveDataDetector, non_amount_text: str
) -> None:
    """Bare numbers, legal section numbers, and years must never be detected as AMOUNT."""
    for mode in ("general", "finance", "legal", "medical"):
        spans = shared_detector.detect(non_amount_text, mode=mode, score_threshold=0.4)
        assert not any(s.entity_type == "AMOUNT" for s in spans), (
            f"False AMOUNT detected in {non_amount_text!r} (mode={mode})"
        )
