"""Phase 5 tests: file_parser, POST /upload, sample documents, size/type limits, and code round-trip."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import spacy
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.detector import SensitiveDataDetector
from backend.file_parser import MAX_UPLOAD_BYTES, FileValidationError, parse_document_bytes
from backend.llm_client import LLMClient
from backend.main import create_app

_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
_TEST_SPACY_MODEL = (
    "en_core_web_lg" if spacy.util.is_package("en_core_web_lg") else "en_core_web_sm"
)


@pytest.fixture(scope="module")
def shared_detector() -> SensitiveDataDetector:
    """Load spaCy + Presidio once for Phase 5 tests."""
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


class _EchoGemini:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.models = self

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        last_user = kwargs["contents"][-1].parts[0].text
        return SimpleNamespace(text=last_user)


class _UnusedGroq:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        raise AssertionError("Groq should not be called in this test")


def test_file_parser_rejects_oversized_and_unsupported_files() -> None:
    """Reject files over 10 MB and unsupported extensions with readable FileValidationError."""
    with pytest.raises(FileValidationError, match="Unsupported file type"):
        parse_document_bytes("malware.exe", b"MZ...")

    with pytest.raises(FileValidationError, match="10 MB"):
        parse_document_bytes("huge.txt", b"a" * (MAX_UPLOAD_BYTES + 1))

    # Supported code extensions like .env and .sql decode cleanly.
    env_doc = parse_document_bytes(".env", b"KEY=123\r\n")
    assert env_doc.file_type == "env"
    assert env_doc.text == "KEY=123\n"

    sql_doc = parse_document_bytes("query.sql", b"SELECT 1;\n")
    assert sql_doc.file_type == "sql"


@pytest.mark.parametrize(
    ("filename", "mode", "forbidden_raw_values"),
    [
        (
            "gst_invoice.pdf",
            "finance",
            ["Vikram Rao", "ABCDE1234F", "27ABCDE1234F1Z5", "1,25,000.50", "987654321012", "SBIN0001234"],
        ),
        (
            "legal_notice.txt",
            "legal",
            ["Vikram Rao", "14/07/1988", "vikram.rao@example.com", "9876543210", "ABCDE1234F", "987654321012"],
        ),
        (
            "discharge_summary.txt",
            "medical",
            ["Priya Nair", "MRN-2025-88412", "05/04/1990", "9876501234", "priya.family@example.com"],
        ),
        (
            "buggy_service.py",
            "code",
            [
                "sk-proj-fakeServiceKey9876543210",
                "AKIAIOSFODNN7EXAMPLE",
                "postgres://fakeuser:FakePass99@db-prod.corp.internal:5432/billing",
                "ops.alerts@example.com",
                "metrics.svc.local",
            ],
        ),
    ],
)
def test_sample_files_upload_sanitize_and_attach_to_next_chat(
    tmp_path: Path,
    shared_detector: SensitiveDataDetector,
    filename: str,
    mode: str,
    forbidden_raw_values: list[str],
) -> None:
    """Each sample uploads cleanly, hides all raw values in preview/LLM payload, and feeds /chat."""
    sample_path = _SAMPLES_DIR / filename
    assert sample_path.exists(), f"Missing sample file: {sample_path}"

    settings = _test_settings(tmp_path)
    gemini = _EchoGemini()
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=gemini, groq_client=_UnusedGroq()),
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]
        with sample_path.open("rb") as fh:
            up_res = client.post(
                "/upload",
                data={"session_id": sid, "mode": mode, "sensitivity": "medium"},
                files={"file": (filename, fh.read(), "application/octet-stream")},
            )

        assert up_res.status_code == 200
        up_body = up_res.json()
        assert up_body["filename"] == filename
        assert up_body["masked_image_base64"] is None
        assert len(up_body["entities"]) >= 1
        for raw in forbidden_raw_values:
            assert raw not in up_body["sanitized_preview"], f"Raw value {raw!r} leaked in preview"
        if filename == "discharge_summary.txt":
            assert "Type 2 diabetes mellitus" in up_body["sanitized_preview"]
            assert "Metformin" in up_body["sanitized_preview"]

        chat_res = client.post(
            "/chat",
            json={"session_id": sid, "message": "Summarize this file.", "mode": mode},
        )
        assert chat_res.status_code == 200
        if filename == "discharge_summary.txt":
            assert "Amlodipine" in chat_res.json()["answer"]

    sent_to_llm = str(gemini.calls)
    for raw in forbidden_raw_values:
        assert raw not in sent_to_llm, f"Raw value {raw!r} leaked to LLM"


def test_code_file_round_trips_with_exact_formatting_and_compiles(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """Uploading buggy_service.py in code mode and restoring LLM output preserves exact indentation."""
    sample_path = _SAMPLES_DIR / "buggy_service.py"
    original_code = sample_path.read_text(encoding="utf-8").replace("\r\n", "\n")

    settings = _test_settings(tmp_path)

    # Echo only the uploaded file section back from the mocked LLM, simulating a code pass-through.
    class _CodeReturnGemini:
        def __init__(self) -> None:
            self.models = self

        def generate_content(self, **kwargs):
            prompt_text = kwargs["contents"][-1].parts[0].text
            marker = "[Uploaded file: buggy_service.py]\n"
            code_part = prompt_text.split(marker, 1)[1].rsplit("\n\nReturn the code", 1)[0]
            return SimpleNamespace(text=code_part)

    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=_CodeReturnGemini(), groq_client=_UnusedGroq()),
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]
        up_res = client.post(
            "/upload",
            data={"session_id": sid, "mode": "code", "sensitivity": "medium"},
            files={"file": ("buggy_service.py", original_code.encode("utf-8"), "text/x-python")},
        )
        assert up_res.status_code == 200

        chat_res = client.post(
            "/chat",
            json={"session_id": sid, "message": "Return the code", "mode": "code"},
        )
        assert chat_res.status_code == 200
        restored_code = chat_res.json()["answer"]

    assert restored_code == original_code
    compiled = compile(restored_code, "buggy_service.py", "exec")
    ns: dict = {}
    exec(compiled, ns)
    assert ns["calculate_discounted_total"]([100.0, 200.0], 10.0) == 30.0
