"""Vision provider interface.

A :class:`VisionProvider` turns one page image into Markdown. The OCR pipeline
(:class:`~qalam.services.ocr_service.OcrService`) is written against this
interface only, so backends (local Ollama, cloud OpenRouter, anything else) can
be swapped via configuration without touching the pipeline. Providers must be
thread-safe: the pipeline calls :meth:`transcribe` from several worker threads
at once (bounded by ``max_concurrent_requests``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import requests
from requests.adapters import HTTPAdapter

from qalam.core.logging import get_logger
from qalam.services.metrics import OcrRunMetrics

if TYPE_CHECKING:  # avoid importing core at runtime; only needed for typing
    from qalam.core.rate_limiter import RateLimiter

logger = get_logger(__name__)


class VisionProvider(ABC):
    """Strategy interface for whole-page vision transcription backends."""

    #: Short identifier used in logs and config (e.g. "ollama", "openrouter").
    name: str = "abstract"

    #: Whether this backend reaches a remote cloud API (and therefore must be
    #: rate-limited by the OCR service). Local backends (Ollama, LM Studio, Hugging Face, …)
    #: leave this ``False`` and are never throttled. New cloud providers only
    #: have to set ``is_cloud = True`` — no rate-limiting code of their own.
    is_cloud: bool = False

    def check_ready(self, requested_model: str | None = None) -> str | None:
        """Check the backend can serve requests; return the model it will use.

        Called once before work starts (upload, CLI, first page). The default does
        nothing and returns ``requested_model``. Local providers override it with
        a cheap reachability probe. Raises a
        :class:`~qalam.core.exceptions.VisionUnavailableError` when not ready.
        """
        return requested_model

    @abstractmethod
    def transcribe(
        self,
        prompt: str,
        image_b64: str,
        *,
        metrics: OcrRunMetrics | None = None,
        rate_limiter: "RateLimiter | None" = None,
        model: str | None = None,
    ) -> str:
        """Return the Markdown transcription of one base64-encoded PNG page.

        Implementations must retry transient failures themselves (see
        :mod:`qalam.services.vision.retry`) and raise
        :class:`~qalam.core.exceptions.OcrError` when the request permanently
        fails. `metrics`, when given, records every attempt/outcome.

        `rate_limiter`, when given, must be acquired before **every** outgoing
        network attempt (initial and retries). Providers do not decide whether
        to rate-limit — the OCR service passes a limiter only for cloud
        providers — they simply forward it to the shared retry layer, which
        acquires a token before each attempt. Local providers receive ``None``.

        `model`, when given, replaces the configured model for this page only: the model
        recorded on the document at upload.
        """


def build_pooled_session(pool_size: int) -> requests.Session:
    """Create a `requests.Session` whose connection pool fits our concurrency.

    A shared session reuses TCP/TLS connections across page requests; sizing
    the pool to the worker count avoids the "connection pool is full" warnings
    (and reconnect overhead) that the default pool of 10-per-host can hit.
    """
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    logger.debug("Built pooled HTTP session (pool_size=%d)", pool_size)
    return session
