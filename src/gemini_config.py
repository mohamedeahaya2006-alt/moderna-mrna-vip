"""Shared Gemini configuration and model construction."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_CHAT_MODEL_CACHE: dict[tuple[str, str], object] = {}


class MissingGeminiAPIKeyError(RuntimeError):
    """Raised when no local or Colab Gemini key is configured."""


class GeminiServiceError(RuntimeError):
    """Raised for Gemini configuration and provider errors."""


@dataclass(frozen=True)
class GeminiConfig:
    api_key: str = field(repr=False)
    model: str


def load_colab_gemini_key() -> str:
    """Read GEMINI_API_KEY only from an active Google Colab notebook kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return ""
    if get_ipython is None or get_ipython() is None:
        return ""
    try:
        from google.colab import userdata
    except ImportError:
        return ""
    try:
        secret = userdata.get("GEMINI_API_KEY")
    except AttributeError:
        return ""
    if not isinstance(secret, str):
        return ""
    return secret.strip()


def load_gemini_config() -> GeminiConfig:
    """Load credentials from environment/.env, then Google Colab Secrets."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    api_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    if not api_key:
        api_key = load_colab_gemini_key()
    if not api_key:
        raise MissingGeminiAPIKeyError(
            "Gemini API key is not configured. Set GEMINI_API_KEY in a local .env "
            "file or add GEMINI_API_KEY to Google Colab Secrets."
        )
    return GeminiConfig(
        api_key=api_key,
        model=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        or DEFAULT_GEMINI_MODEL,
    )


def create_gemini_chat_model(config: GeminiConfig):
    """Construct the configured Gemini chat model without exposing credentials."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    cache_key = (config.api_key, config.model)
    if cache_key not in _CHAT_MODEL_CACHE:
        _CHAT_MODEL_CACHE[cache_key] = ChatGoogleGenerativeAI(
            model=config.model,
            google_api_key=config.api_key,
            temperature=0,
            timeout=30,
            max_retries=1,
        )
    return _CHAT_MODEL_CACHE[cache_key]


def clear_gemini_model_cache() -> None:
    """Clear cached Gemini models for tests or credential/model changes."""
    _CHAT_MODEL_CACHE.clear()
