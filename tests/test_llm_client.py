"""Unit tests for LLMClient (system prompt, Gemini retry, Groq text fallback, image notice)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from backend.config import load_settings
from backend.llm_client import (
    FALLBACK_IMAGE_NOTICE,
    LLMClient,
    LLMUnavailableError,
    build_system_prompt,
)


def _fake_settings(gemini_key: str = "fake-gem", groq_key: str = "fake-groq"):
    base = load_settings()
    return type(base)(
        base_dir=base.base_dir,
        data_dir=base.data_dir,
        db_path=base.db_path,
        gemini_api_key=gemini_key,
        gemini_model="gemini-2.5-flash",
        groq_api_key=groq_key,
        groq_model="llama-3.3-70b-versatile",
        vault_key=base.vault_key,
        internal_domains=(),
        tesseract_cmd=base.tesseract_cmd,
    )


class _FakeGeminiModels:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return SimpleNamespace(text=nxt)


class _FakeGeminiClient:
    def __init__(self, responses: list[object]) -> None:
        self.models = _FakeGeminiModels(responses)


class _FakeGroqCompletions:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=nxt))]
        )


class _FakeGroqClient:
    def __init__(self, responses: list[object]) -> None:
        self.chat = SimpleNamespace(completions=_FakeGroqCompletions(responses))


def test_system_prompt_contains_token_rules_and_optional_calc_rule() -> None:
    """System prompt enforces opaque [[TYPE_N]] rules and conditionally adds <calc> instructions."""
    prompt_with_calc = build_system_prompt(mode="finance", formula_mode=True)
    assert "[[TYPE_N]]" in prompt_with_calc
    assert "<calc>" in prompt_with_calc

    prompt_no_calc = build_system_prompt(mode="code", formula_mode=False)
    assert "[[TYPE_N]]" in prompt_no_calc
    assert "<calc>" not in prompt_no_calc


def test_gemini_retries_once_and_succeeds_with_multimodal_image() -> None:
    """Gemini failure triggers one retry; masked image is attached only when passed."""
    gem = _FakeGeminiClient([RuntimeError("429 rate limit"), "Total is <calc>[[AMOUNT_1]] * 2</calc>"])
    groq = _FakeGroqClient(["should not be called"])
    client = LLMClient(_fake_settings(), gemini_client=gem, groq_client=groq)

    resp = client.generate(
        sanitized_message="Check [[AMOUNT_1]] in this image",
        history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
        mode="finance",
        formula_mode=True,
        image_bytes=b"fake-png-bytes",
    )

    assert resp.provider == "gemini"
    assert resp.notice is None
    assert "[[AMOUNT_1]]" in resp.text
    assert len(gem.models.calls) == 2
    assert len(groq.chat.completions.calls) == 0

    # Verify image part was included on the current user Content (last item in contents).
    last_contents = gem.models.calls[-1]["contents"]
    assert len(last_contents[-1].parts) == 2


def test_gemini_fails_twice_falls_back_to_groq_with_image_notice() -> None:
    """After Gemini fails twice, Groq handles text-only fallback and emits image notice when image existed."""
    gem = _FakeGeminiClient([RuntimeError("timeout"), RuntimeError("503 unavailable")])
    groq = _FakeGroqClient(["Analysed [[PERSON_1]] via OCR text."])
    client = LLMClient(_fake_settings(), gemini_client=gem, groq_client=groq)

    resp = client.generate(
        sanitized_message="OCR context for [[PERSON_1]]",
        mode="general",
        formula_mode=False,
        image_bytes=b"fake-png-bytes",
    )

    assert resp.provider == "groq"
    assert resp.text == "Analysed [[PERSON_1]] via OCR text."
    assert resp.notice is not None
    assert FALLBACK_IMAGE_NOTICE in resp.notice
    assert "Gemini: service temporarily unavailable (503)" in resp.notice
    assert len(gem.models.calls) == 2
    assert len(groq.chat.completions.calls) == 1

    # Groq fallback without an image reports the Gemini failure reason without the image notice.
    gem2 = _FakeGeminiClient([RuntimeError("404 model not found"), RuntimeError("404 model not found")])
    groq2 = _FakeGroqClient(["Text fallback ok."])
    client2 = LLMClient(_fake_settings(), gemini_client=gem2, groq_client=groq2)
    resp2 = client2.generate(sanitized_message="Hello [[PERSON_1]]", image_bytes=None)
    assert resp2.provider == "groq"
    assert resp2.notice == "Gemini: model not found (404). Switched to Groq fallback."
    assert FALLBACK_IMAGE_NOTICE not in resp2.notice


def test_both_providers_failing_raises_readable_error_without_leaking_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When Gemini and Groq both fail, raise LLMUnavailableError cleanly and log no prompt data."""
    gem = _FakeGeminiClient([RuntimeError("404 not found"), RuntimeError("404 not found")])
    groq = _FakeGroqClient([RuntimeError("401 invalid api key")])
    client = LLMClient(_fake_settings(), gemini_client=gem, groq_client=groq)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMUnavailableError, match="Gemini: model not found"):
            client.generate(sanitized_message="Sanitized [[PERSON_1]] message")

    assert "Sanitized [[PERSON_1]] message" not in caplog.text
