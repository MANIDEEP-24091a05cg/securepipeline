"""Phase 4 tests: sensitivity thresholds, deny_terms, {{ }} manual overrides, categories, and HTML rendering."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import spacy
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from backend.categories import get_category_key, get_category_spec
from backend.config import Settings
from backend.detector import SensitiveDataDetector
from backend.llm_client import LLMClient
from backend.main import create_app
from frontend.app import render_cloud_html

_TEST_SPACY_MODEL = (
    "en_core_web_lg" if spacy.util.is_package("en_core_web_lg") else "en_core_web_sm"
)


@pytest.fixture(scope="module")
def shared_detector() -> SensitiveDataDetector:
    """Load spaCy + Presidio once for Phase 4 tests."""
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


class _CapturingGemini:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.models = self

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        last_user = kwargs["contents"][-1].parts[0].text
        return SimpleNamespace(text=f"Echoing: {last_user}")


class _UnusedGroq:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        raise AssertionError("Groq should not be called in this test")


def test_sensitivity_high_catches_what_low_misses(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """High sensitivity (0.4) catches lower-confidence entities (e.g. bare email/mobile) missed by low (0.75)."""
    settings = _test_settings(tmp_path)
    gemini = _CapturingGemini()
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=gemini, groq_client=_UnusedGroq()),
    )

    sample = "Reach out at dev.tester@example.com or 9876543210."
    with TestClient(app) as client:
        sid_low = client.post("/session").json()["session_id"]
        low_res = client.post(
            "/chat",
            json={"session_id": sid_low, "message": sample, "sensitivity": "low"},
        )
        assert low_res.status_code == 200
        low_prompt = low_res.json()["sanitized_prompt"]

        sid_high = client.post("/session").json()["session_id"]
        high_res = client.post(
            "/chat",
            json={"session_id": sid_high, "message": sample, "sensitivity": "high"},
        )
        assert high_res.status_code == 200
        high_prompt = high_res.json()["sanitized_prompt"]

    # At low (0.75), bare 10-digit mobile (0.65) is below threshold;
    # at high (0.4), it is caught and masked.
    assert "9876543210" in low_prompt
    assert "9876543210" not in high_prompt


def test_deny_terms_whole_word_case_insensitive_and_priority(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """deny_terms mask whole words as [[CUSTOM_N]], win overlaps, and ignore substrings inside words."""
    settings = _test_settings(tmp_path)
    gemini = _CapturingGemini()
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=gemini, groq_client=_UnusedGroq()),
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]
        res = client.post(
            "/chat",
            json={
                "session_id": sid,
                "message": "Concatenate cat files for CAT and Vikram Rao.",
                "deny_terms": ["cat", "Vikram Rao"],
            },
        )
        assert res.status_code == 200
        body = res.json()

    assert (
        body["sanitized_prompt"]
        == "Concatenate [[CUSTOM_1]] files for [[CUSTOM_1]] and [[CUSTOM_2]]."
    )
    assert all(e["type"] == "CUSTOM" for e in body["entities"])
    assert body["answer"] == "Echoing: Concatenate cat files for cat and Vikram Rao."


def test_manual_override_braces_and_vault_recall_across_turns(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """{{ }} masks as [[MANUAL_N]], never leaks to LLM, never double-detects, and persists via vault recall."""
    settings = _test_settings(tmp_path)
    gemini = _CapturingGemini()
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=gemini, groq_client=_UnusedGroq()),
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]

        # Turn 1: Vikram Rao wrapped in {{ }} -> [[MANUAL_1]], NOT [[PERSON_1]], and braces removed.
        r1 = client.post(
            "/chat",
            json={
                "session_id": sid,
                "message": "Assign {{Vikram Rao}} to {{Project Zephyr}}.",
                "mode": "general",
            },
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["sanitized_prompt"] == "Assign [[MANUAL_1]] to [[MANUAL_2]]."
        assert "{{" not in b1["sanitized_prompt"]
        assert "}}" not in b1["sanitized_prompt"]
        assert b1["entities"] == [
            {"type": "MANUAL", "token": "[[MANUAL_1]]"},
            {"type": "MANUAL", "token": "[[MANUAL_2]]"},
        ]
        assert b1["answer"] == "Echoing: Assign Vikram Rao to Project Zephyr."

        # Turn 2: typed WITHOUT braces (and different casing) -> vault recall masks both with same tokens!
        r2 = client.post(
            "/chat",
            json={
                "session_id": sid,
                "message": "Update vikram rao on project zephyr status.",
                "mode": "code",  # Even in code mode where PERSON is disabled, vault recall keeps it masked!
            },
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["sanitized_prompt"] == "Update [[MANUAL_1]] on [[MANUAL_2]] status."
        assert b2["answer"] == "Echoing: Update Vikram Rao on Project Zephyr status."

    sent_payload = str(gemini.calls)
    assert "Vikram Rao" not in sent_payload
    assert "Project Zephyr" not in sent_payload
    assert "{{" not in sent_payload


def test_categories_mapping_and_cloud_html_escaping() -> None:
    """Category mapping covers all spec groups + unknown fallback; HTML rendering escapes scripts."""
    assert get_category_key("PERSON") == "identity"
    assert get_category_key("ORGANIZATION") == "identity"
    assert get_category_key("AMOUNT") == "financial"
    assert get_category_key("API_KEY") == "secrets"
    assert get_category_spec("IP_ADDRESS").label == "secrets & infra"
    assert get_category_key("HOSPITAL") == "medical"
    assert get_category_key("CUSTOM") == "custom"
    assert get_category_key("MANUAL") == "custom"
    assert get_category_key("SOMETHING_NEW") == "other"
    assert get_category_spec("SOMETHING_NEW").color == "#94A3B8"

    rendered = render_cloud_html("Alert <script>alert(1)</script> for [[PERSON_1]] & [[UNKNOWN_2]].")
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "[[PERSON_1]]" in rendered
    assert "[[UNKNOWN_2]]" in rendered
