"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _parse_csv(raw: str | None) -> tuple[str, ...]:
    """Parse a comma-separated string into a tuple of stripped, lowercase values."""
    if not raw:
        return ()
    return tuple(item.strip().lower() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for Privacy Gateway."""

    base_dir: Path
    data_dir: Path
    db_path: Path
    gemini_api_key: str
    gemini_model: str
    groq_api_key: str
    groq_model: str
    vault_key: str
    internal_domains: tuple[str, ...]
    tesseract_cmd: str
    leak_check_threshold: float = 0.6

    def ensure_data_dir(self) -> Path:
        """Create the local data directory if it does not exist and return it."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir


def load_settings(env_path: Path | None = None) -> Settings:
    """Load settings from an absolute .env path rooted at BASE_DIR (independent of cwd)."""
    target_env = (env_path if env_path is not None else BASE_DIR / ".env").resolve()
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    data_dir = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
    db_path = Path(os.getenv("DB_PATH", str(data_dir / "gateway.db")))

    return Settings(
        base_dir=BASE_DIR,
        data_dir=data_dir,
        db_path=db_path,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        or "gemini-3.5-flash-lite",
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        or "openai/gpt-oss-120b",
        vault_key=os.getenv("VAULT_KEY", "").strip(),
        internal_domains=_parse_csv(os.getenv("INTERNAL_DOMAINS")),
        tesseract_cmd=os.getenv("TESSERACT_CMD", DEFAULT_TESSERACT_CMD).strip()
        or DEFAULT_TESSERACT_CMD,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return load_settings()
