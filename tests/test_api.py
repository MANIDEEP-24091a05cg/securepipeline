"""API integration tests for Phase 3 endpoints (/session, /chat, /session/{id}/audit, DELETE)."""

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

_TEST_SPACY_MODEL = (
    "en_core_web_lg" if spacy.util.is_package("en_core_web_lg") else "en_core_web_sm"
)


@pytest.fixture(scope="module")
def shared_detector() -> SensitiveDataDetector:
    """Load spaCy + Presidio once for API tests."""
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


class _RecordingGeminiClient:
    def __init__(self, reply_fn) -> None:
        self.calls: list[dict] = []
        self._reply_fn = reply_fn
        self.models = self

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        out = self._reply_fn(kwargs)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(text=out)


class _RecordingGroqClient:
    def __init__(self, reply_fn) -> None:
        self.calls: list[dict] = []
        self._reply_fn = reply_fn
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        out = self._reply_fn(kwargs)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=out))]
        )


def test_session_chat_math_restore_audit_and_delete_flow(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """Full /session -> /chat (multi-turn + <calc> before restore) -> /audit -> DELETE flow."""
    gemini = _RecordingGeminiClient(
        lambda kw: (
            "Hello [[PERSON_1]], GST (18%) on [[AMOUNT_1]] is <calc>[[AMOUNT_1]] * 0.18</calc>."
            if len(kw["contents"]) == 1
            else "Confirmed for [[PERSON_1]] on [[AMOUNT_1]]."
        )
    )
    groq = _RecordingGroqClient(lambda kw: "unused")
    settings = _test_settings(tmp_path)
    llm_client = LLMClient(settings, gemini_client=gemini, groq_client=groq)
    app = create_app(settings=settings, detector=shared_detector, llm_client=llm_client)

    with TestClient(app) as client:
        sess_res = client.post("/session")
        assert sess_res.status_code == 200
        session_id = sess_res.json()["session_id"]

        # Turn 1: finance mode with ₹ amount triggers <calc> evaluation before restore.
        chat1 = client.post(
            "/chat",
            json={
                "session_id": session_id,
                "message": "Calculate 18% GST for Vikram Rao on ₹1,25,000.50.",
                "mode": "finance",
                "use_gliner": False,
            },
        )
        assert chat1.status_code == 200
        body1 = chat1.json()
        assert body1["provider"] == "gemini"
        assert "Vikram Rao" not in body1["sanitized_prompt"]
        assert "1,25,000.50" not in body1["sanitized_prompt"]
        assert body1["raw_llm_response"].startswith("Hello [[PERSON_1]]")
        assert body1["calculations"] == [
            {"expression_with_tokens": "[[AMOUNT_1]] * 0.18", "result": "₹22,500.09"}
        ]
        assert (
            body1["answer"]
            == "Hello Vikram Rao, GST (18%) on ₹1,25,000.50 is ₹22,500.09."
        )

        # Turn 2: sanitized history was sent (no raw values), and Vikram Rao keeps [[PERSON_1]].
        chat2 = client.post(
            "/chat",
            json={
                "session_id": session_id,
                "message": "Confirm this for vikram rao.",
                "mode": "general",
            },
        )
        assert chat2.status_code == 200
        body2 = chat2.json()
        assert body2["answer"] == "Confirmed for Vikram Rao on ₹1,25,000.50."

        # Verify zero raw values ever reached Gemini in either call.
        sent_payload = str(gemini.calls)
        assert "Vikram Rao" not in sent_payload
        assert "1,25,000.50" not in sent_payload
        assert "22,500.09" not in sent_payload

        # Audit log contains metadata only and no raw values.
        audit_res = client.get(f"/session/{session_id}/audit")
        assert audit_res.status_code == 200
        records = audit_res.json()["records"]
        assert len(records) == 2
        assert "Vikram Rao" not in str(records)
        assert "1,25,000.50" not in str(records)

        # Delete session removes vault/history, keeps audit records, and subsequent /chat 404s.
        del_res = client.delete(f"/session/{session_id}")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True

        audit_after = client.get(f"/session/{session_id}/audit")
        assert audit_after.status_code == 200
        assert len(audit_after.json()["records"]) == 2

        missing_chat = client.post(
            "/chat",
            json={"session_id": session_id, "message": "Hello"},
        )
        assert missing_chat.status_code == 404


def test_chat_falls_back_to_groq_and_returns_readable_503_when_all_fail(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """Gemini failure triggers Groq fallback; total LLM outage returns readable 503."""
    gemini = _RecordingGeminiClient(lambda kw: RuntimeError("Gemini 429"))
    groq = _RecordingGroqClient(lambda kw: "Fallback reply for [[PERSON_1]].")
    settings = _test_settings(tmp_path)
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=gemini, groq_client=groq),
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]
        res = client.post(
            "/chat",
            json={"session_id": sid, "message": "Say hi to Vikram Rao.", "mode": "general"},
        )
        assert res.status_code == 200
        assert res.json()["provider"] == "groq"
        assert res.json()["answer"] == "Fallback reply for Vikram Rao."

    # Now test both failing -> clean 503 with no stack trace.
    groq_down = _RecordingGroqClient(lambda kw: RuntimeError("Groq down"))
    app_down = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=gemini, groq_client=groq_down),
    )
    with TestClient(app_down) as client:
        sid2 = client.post("/session").json()["session_id"]
        err_res = client.post(
            "/chat",
            json={"session_id": sid2, "message": "Say hi to Vikram Rao."},
        )
        assert err_res.status_code == 503
        assert "Traceback" not in err_res.text
        assert "Gemini:" in err_res.json()["detail"]
        assert "Groq:" in err_res.json()["detail"]
