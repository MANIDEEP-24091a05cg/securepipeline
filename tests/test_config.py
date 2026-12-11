"""Unit tests for configuration loading."""

from __future__ import annotations

from pathlib import Path

from backend.config import DEFAULT_TESSERACT_CMD, load_settings


def test_load_settings_from_env_file(tmp_path: Path, monkeypatch) -> None:
    """Settings should parse values from an explicit .env file and support Windows paths."""
    for key in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "VAULT_KEY",
        "INTERNAL_DOMAINS",
        "TESSERACT_CMD",
        "DATA_DIR",
        "DB_PATH",
    ):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=fake-gemini-key",
                "GEMINI_MODEL=gemini-2.5-flash",
                "GROQ_API_KEY=fake-groq-key",
                "GROQ_MODEL=llama-3.3-70b-versatile",
                "VAULT_KEY=fake-vault-key",
                "INTERNAL_DOMAINS=corp.example.internal, svc.local , ",
                f"DATA_DIR={tmp_path / 'data'}",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file)

    assert settings.gemini_api_key == "fake-gemini-key"
    assert settings.groq_api_key == "fake-groq-key"
    assert settings.internal_domains == ("corp.example.internal", "svc.local")
    assert settings.tesseract_cmd == DEFAULT_TESSERACT_CMD
    assert settings.leak_check_threshold == 0.6

    created_dir = settings.ensure_data_dir()
    assert created_dir.exists()
    assert created_dir.is_dir()
