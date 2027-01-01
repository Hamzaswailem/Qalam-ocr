"""Application configuration.

Values can be overridden via environment variables (optionally from a local
`.env` file). Most settings use the ``QALAM_`` prefix (e.g. `QALAM_DPI=300`);
the vision-provider settings additionally accept their conventional bare names
(``VISION_PROVIDER``, ``OPENROUTER_API_KEY``, ``MAX_CONCURRENT_REQUESTS``, …)
via alias — see the field definitions below.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _alias(name: str, *extra: str) -> AliasChoices:
    """Accept a setting by field name / bare env var, or its `QALAM_`-prefixed form.

    Environment lookup is case-insensitive, so the field name itself matches
    e.g. ``OPENROUTER_API_KEY``. ``extra`` adds further accepted names, which
    keeps short prefixed forms such as ``QALAM_DPI`` working for ``ocr_dpi``.
    """
    return AliasChoices(name, f"qalam_{name}", *extra)


def is_set(value: str | None) -> bool:
    """True when a setting was written explicitly: not ``None`` and not blank."""
    return value is not None and value.strip() != ""


# Project root = the directory that contains the `qalam/` package.
BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Runtime settings for the OCR service.

    Storage and database are always local (SQLite + on-disk tree). Vision
    inference is pluggable: OpenRouter (cloud, the default) or a local model
    server (Ollama, LM Studio or Hugging Face (TGI or vLLM)). ``QALAM_LOCAL=on|off`` is the one switch;
    without it the older ``vision_provider`` decides.
    """

    model_config = SettingsConfigDict(
        env_prefix="QALAM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- App metadata -----------------------------------------------------
    app_name: str = "Qalam OCR"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"

    # --- Storage (local filesystem only) ---------------------------------
    storage_dir: Path = Field(default=BASE_DIR / "storage")

    # --- Database (local SQLite only) ------------------------------------
    database_url: str = f"sqlite+aiosqlite:///{BASE_DIR / 'storage' / 'app.db'}"

    # --- Vision provider selection -----------------------------------------
    # "openrouter" (cloud, default) or "ollama" (fully local/offline).
    vision_provider: Literal["openrouter", "ollama"] = Field(
        default="openrouter", validation_alias=_alias("vision_provider")
    )

    # --- Local/API switch ----------------------------------------------------
    # Plain strings on purpose: they are parsed by
    # `qalam.services.vision.target.resolve_vision_target`, so a typo gives a
    # clear message naming the variable instead of a traceback at import time.
    # Exactly `QALAM_`+name (no bare aliases). A blank value means "not set".
    local: str | None = None  # QALAM_LOCAL: on|off (true/false/1/0)
    local_server: str | None = None  # QALAM_LOCAL_SERVER: ollama|lmstudio|huggingface
    local_url: str | None = None  # QALAM_LOCAL_URL: address of the local server
    local_model: str | None = None  # QALAM_LOCAL_MODEL: model to use locally

    # --- OCR rendering (provider-independent) ------------------------------
    # 300 DPI: lower renders lose diacritic (tashkeel) detail.
    ocr_dpi: int = Field(default=300, validation_alias=_alias("ocr_dpi", "qalam_dpi"))
    ocr_timeout: int = Field(  # seconds per page request to the model
        default=600, validation_alias=_alias("ocr_timeout", "qalam_timeout")
    )
    ocr_max_image_side: int = Field(  # downscale cap for standalone images
        default=2200,
        validation_alias=_alias("ocr_max_image_side", "qalam_max_image_side"),
    )

    # --- Ollama backend (local) --------------------------------------------
    ollama_url: str = "http://localhost:11434/api/generate"
    ocr_model: str = Field(  # Ollama vision model tag
        default="qwen2.5vl:7b",
        validation_alias=_alias("ocr_model", "qalam_ollama_model", "ollama_model"),
    )

    # --- OpenRouter backend (cloud) ----------------------------------------
    openrouter_api_key: str = Field(
        default="", validation_alias=_alias("openrouter_api_key")
    )
    openrouter_model: str = Field(
        default="qwen/qwen3-vl-235b-a22b-instruct",
        validation_alias=_alias("openrouter_model"),
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias=_alias("openrouter_base_url"),
    )
    openrouter_max_tokens: int = 4000  # per-page output cap (breaks stuck pages)

    # --- Concurrency & retries ---------------------------------------------
    # Pages transcribed in parallel per document (thread count). Independent of
    # the request-rate cap below.
    max_concurrent_requests: int = Field(
        default=3, ge=1, validation_alias=_alias("max_concurrent_requests")
    )
    retry_max_attempts: int = 5  # attempts per page request (1 + retries)
    retry_base_delay: float = 1.0  # seconds; grows exponentially with jitter
    retry_max_delay: float = 60.0  # backoff ceiling (Retry-After may exceed it)

    # --- Rate limiting (cloud providers only) ------------------------------
    # Average outgoing cloud requests per minute (token-bucket refill rate).
    # 0 disables it. Local providers are never throttled.
    requests_per_minute: float = Field(
        default=20.0, ge=0.0, validation_alias=_alias("requests_per_minute")
    )
    # Bucket capacity; 0 = auto (max_concurrent_requests).
    rate_limit_burst: int = Field(
        default=0, ge=0, validation_alias=_alias("rate_limit_burst")
    )

    # --- Uploads ----------------------------------------------------------
    max_upload_bytes: int = 200 * 1024 * 1024  # 200 MB safety cap

    # --- CORS -------------------------------------------------------------
    # Browser origins allowed to call the API, as a JSON list:
    # QALAM_CORS_ORIGINS='["https://dashboard.example.com"]'.
    cors_origins: list[str] = Field(default=[])

    # --- Logging ----------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @property
    def pdf_dir(self) -> Path:
        """Directory holding the original uploaded PDFs."""
        return self.storage_dir / "pdf"

    @property
    def markdown_dir(self) -> Path:
        """Directory holding the generated Markdown transcriptions."""
        return self.storage_dir / "markdown"

    def ensure_dirs(self) -> None:
        """Create the local storage tree if it does not exist yet."""
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.markdown_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (single source of truth)."""
    return Settings()
