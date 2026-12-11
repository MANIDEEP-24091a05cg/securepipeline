"""Cloud LLM client: Gemini primary (text + multimodal) with single retry and Groq text fallback."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from backend.config import Settings

logger = logging.getLogger(__name__)

FALLBACK_IMAGE_NOTICE = "Image analysed from OCR text only (fallback provider)"


def _extract_status_code(exc: Exception) -> int | None:
    """Extract an HTTP status code from Gemini/OpenAI SDK exceptions when available."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    return None


def summarize_provider_error(provider_label: str, exc: Exception) -> str:
    """Return a readable, secret-free error summary for logs and UI notices."""
    status = _extract_status_code(exc)
    msg_lower = str(exc).lower()

    if status == 404 or "not found" in msg_lower or "does not exist" in msg_lower:
        return f"{provider_label}: model not found (404)"
    if (
        status == 401
        or "invalid api key" in msg_lower
        or "api_key_invalid" in msg_lower
        or "api key not valid" in msg_lower
        or "authentication" in msg_lower
    ):
        code_suffix = f" ({status})" if status else ""
        return f"{provider_label}: invalid API key{code_suffix}"
    if status == 403 or "permission" in msg_lower:
        return f"{provider_label}: permission denied ({status or 403})"
    if status == 429 or "rate limit" in msg_lower or "quota" in msg_lower:
        return f"{provider_label}: rate limit or quota exceeded (429)"
    if status == 503 or "unavailable" in msg_lower or "high demand" in msg_lower:
        return f"{provider_label}: service temporarily unavailable (503)"
    if isinstance(exc, TimeoutError) or "timed out" in msg_lower or "timeout" in msg_lower:
        return f"{provider_label}: request timed out"
    if "connection" in msg_lower or "getaddrinfo" in msg_lower:
        return f"{provider_label}: network connection failed"

    suffix = f" ({status})" if status is not None else ""
    return f"{provider_label}: {type(exc).__name__}{suffix}"


class LLMUnavailableError(RuntimeError):
    """Raised when both primary and fallback cloud LLM providers fail or are unconfigured."""


@dataclass(frozen=True)
class LLMResponse:
    """Result returned by LLMClient.generate."""

    text: str
    provider: str
    latency_ms: int
    notice: str | None = None


def build_system_prompt(mode: str = "general", formula_mode: bool = False) -> str:
    """Build the system instruction enforcing opaque [[TYPE_N]] handling and optional <calc> tags."""
    lines = [
        "You are a helpful assistant operating behind a local Privacy Gateway.",
        "Sensitive entities in the user's text have been replaced with placeholder tokens of the form [[TYPE_N]] "
        "(for example [[PERSON_1]], [[AADHAAR_1]], [[AMOUNT_1]], [[API_KEY_1]]).",
        "Rules you MUST follow:",
        "1. Treat every [[TYPE_N]] token as an opaque identifier or name.",
        "2. Copy [[TYPE_N]] tokens EXACTLY as written whenever referring to those entities (preserve brackets, uppercase type, underscore, and number).",
        "3. NEVER guess, decode, infer, or invent the real values behind [[TYPE_N]] tokens.",
    ]

    if formula_mode:
        lines.append(
            "4. For ANY arithmetic or financial calculation involving [[AMOUNT_N]] tokens, "
            "write the expression inside <calc>...</calc> tags using ONLY [[AMOUNT_N]] tokens, "
            "numeric literals, +, -, *, /, parentheses, and round(). Example: <calc>[[AMOUNT_1]] * 0.18</calc>. "
            "Never estimate or invent numeric results for [[AMOUNT_N]] tokens."
        )

    normalized_mode = mode.strip().lower()
    if normalized_mode == "code":
        lines.append(
            "Keep all code syntax valid and preserve [[TYPE_N]] placeholder tokens inside string literals or identifiers where provided."
        )
    elif normalized_mode == "legal":
        lines.append(
            "Use the visible statutory references, case citations, and dates to reason accurately while preserving all [[TYPE_N]] tokens."
        )
    elif normalized_mode == "medical":
        lines.append(
            "Use the visible clinical findings, diagnoses, medications, and symptoms while preserving all patient/record [[TYPE_N]] tokens."
        )

    return "\n".join(lines)


class LLMClient:
    """Orchestrates Gemini primary calls (with one retry) and Groq text-only fallback."""

    def __init__(
        self,
        settings: Settings,
        gemini_client: Any = None,
        groq_client: Any = None,
    ) -> None:
        """Initialize provider clients from Settings or injected test doubles."""
        self._settings = settings
        self._gemini_client = gemini_client
        self._groq_client = groq_client

        if self._gemini_client is None and settings.gemini_api_key:
            from google import genai

            self._gemini_client = genai.Client(api_key=settings.gemini_api_key)

        if self._groq_client is None and settings.groq_api_key:
            from openai import OpenAI

            self._groq_client = OpenAI(
                api_key=settings.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
            )

    def _call_gemini(
        self,
        system_prompt: str,
        history: Sequence[dict[str, str]],
        user_message: str,
        image_bytes: bytes | None,
    ) -> str:
        """Invoke Gemini via google-genai SDK with sanitized history and optional PNG image."""
        if self._gemini_client is None:
            raise RuntimeError("Gemini client is not configured (missing GEMINI_API_KEY).")

        from google.genai import types

        contents: list[Any] = []
        for turn in history:
            role = "model" if turn["role"] == "assistant" else "user"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=turn["content"])],
                )
            )

        current_parts: list[Any] = [types.Part.from_text(text=user_message)]
        if image_bytes is not None:
            current_parts.append(
                types.Part.from_bytes(data=image_bytes, mime_type="image/png")
            )
        contents.append(types.Content(role="user", parts=current_parts))

        response = self._gemini_client.models.generate_content(
            model=self._settings.gemini_model,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system_prompt),
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return str(text)

    def _call_groq(
        self,
        system_prompt: str,
        history: Sequence[dict[str, str]],
        user_message: str,
    ) -> str:
        """Invoke Groq's OpenAI-compatible text endpoint with sanitized history."""
        if self._groq_client is None:
            raise RuntimeError("Groq client is not configured (missing GROQ_API_KEY).")

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": user_message})

        completion = self._groq_client.chat.completions.create(
            model=self._settings.groq_model,
            messages=messages,
        )
        choices = getattr(completion, "choices", None) or []
        if not choices or not getattr(choices[0].message, "content", None):
            raise RuntimeError("Groq returned an empty response.")
        return str(choices[0].message.content)

    def generate(
        self,
        sanitized_message: str,
        history: Sequence[dict[str, str]] = (),
        mode: str = "general",
        formula_mode: bool = False,
        image_bytes: bytes | None = None,
    ) -> LLMResponse:
        """Send sanitized prompt (and optional masked image) to Gemini, retrying once then falling back to Groq."""
        system_prompt = build_system_prompt(mode=mode, formula_mode=formula_mode)
        started = time.perf_counter()

        gemini_reason: str | None = None
        if self._gemini_client is not None:
            for attempt in range(1, 3):
                try:
                    reply = self._call_gemini(
                        system_prompt=system_prompt,
                        history=history,
                        user_message=sanitized_message,
                        image_bytes=image_bytes,
                    )
                    latency_ms = int((time.perf_counter() - started) * 1000)
                    return LLMResponse(text=reply, provider="gemini", latency_ms=latency_ms)
                except Exception as exc:
                    gemini_reason = summarize_provider_error("Gemini", exc)
                    logger.warning("Attempt %d/2 failed — %s", attempt, gemini_reason)
        else:
            gemini_reason = "Gemini: API key not configured"

        if self._groq_client is not None:
            try:
                reply = self._call_groq(
                    system_prompt=system_prompt,
                    history=history,
                    user_message=sanitized_message,
                )
                latency_ms = int((time.perf_counter() - started) * 1000)
                if image_bytes is not None and gemini_reason:
                    notice: str | None = f"{gemini_reason} — {FALLBACK_IMAGE_NOTICE}"
                elif image_bytes is not None:
                    notice = FALLBACK_IMAGE_NOTICE
                elif gemini_reason and self._gemini_client is not None:
                    notice = f"{gemini_reason}. Switched to Groq fallback."
                else:
                    notice = None
                return LLMResponse(
                    text=reply,
                    provider="groq",
                    latency_ms=latency_ms,
                    notice=notice,
                )
            except Exception as exc:
                groq_reason = summarize_provider_error("Groq", exc)
                logger.error("Fallback failed — %s", groq_reason)
                combined = (
                    f"{gemini_reason} | {groq_reason}"
                    if gemini_reason
                    else groq_reason
                )
                raise LLMUnavailableError(combined) from exc

        if self._gemini_client is not None and gemini_reason is not None:
            raise LLMUnavailableError(
                f"{gemini_reason} | Groq: API key not configured"
            ) from None

        raise LLMUnavailableError(
            "No cloud LLM provider is configured. Set GEMINI_API_KEY or GROQ_API_KEY in .env."
        )
