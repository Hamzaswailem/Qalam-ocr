"""Shared base for local servers that speak the OpenAI-compatible chat API.

LM Studio and Hugging Face servers (TGI, vLLM) take pages the same way
(``POST {root}/v1/chat/completions`` with a base64 image) and differ only in how
they are probed and how the model to use is detected. Subclasses set ``name`` and
implement :meth:`_probe` and :meth:`_detect`. Nothing here contacts a cloud service.
"""
from __future__ import annotations

import threading
from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from qalam.core.config import Settings
from qalam.core.exceptions import OcrError
from qalam.core.logging import get_logger
from qalam.services.metrics import OcrRunMetrics
from qalam.services.vision.base import VisionProvider, build_pooled_session
from qalam.services.vision.chat_completions import (
    build_messages,
    decode_json,
    extract_content,
)
from qalam.services.vision.retry import RetryPolicy, send_with_retries
from qalam.services.vision.target import VisionTarget

if TYPE_CHECKING:
    from qalam.core.rate_limiter import RateLimiter

logger = get_logger(__name__)

_PROBE_TIMEOUT = 5  # seconds for the model-list request
_MAX_TOKENS = 4000  # per-page output cap, as for the cloud provider


class LocalChatProvider(VisionProvider):
    """Whole-page transcription via a local OpenAI-compatible chat API."""

    is_cloud = False  # local: never rate-limited, no cost reported

    def __init__(self, settings: Settings, target: VisionTarget) -> None:
        self._settings = settings
        self._target = target
        self._root = target.root_url
        self._url = target.root_url + "/v1/chat/completions"
        self._session = build_pooled_session(settings.max_concurrent_requests)
        self._policy = RetryPolicy(
            max_attempts=settings.retry_max_attempts,
            base_delay=settings.retry_base_delay,
            max_delay=settings.retry_max_delay,
        )
        self._detected: str | None = None
        self._lock = threading.Lock()

    @property
    def _url_var(self) -> str:
        return self._target.url_var or "QALAM_LOCAL_URL"

    @abstractmethod
    def _probe(self) -> None:
        """One request that checks the server is reachable and understood."""

    @abstractmethod
    def _detect(self) -> str:
        """Return the one model to use, or raise a VisionUnavailableError."""

    def check_ready(self, requested_model: str | None = None) -> str | None:
        """Ask the server for its models (always one GET) and return the model to use.

        A model named by the caller or by ``QALAM_LOCAL_MODEL`` skips detection;
        the request still checks that the server is reachable and understood.
        """
        chosen = requested_model or self._target.model
        if chosen:
            self._probe()
            return chosen
        model = self._detect()
        with self._lock:
            self._detected = model
        return model

    def transcribe(
        self,
        prompt: str,
        image_b64: str,
        *,
        metrics: OcrRunMetrics | None = None,
        rate_limiter: "RateLimiter | None" = None,
        model: str | None = None,
    ) -> str:
        """Send one page image to the server and return its Markdown transcription."""
        model = model or self._target.model or self._detected or self.check_ready()
        if not model:  # pragma: no cover - check_ready always returns a model here
            raise OcrError(f"{self.name}: no model to use")
        payload: dict[str, Any] = {
            "model": model,
            "messages": build_messages(prompt, image_b64),
            "temperature": 0.0,
            "max_tokens": _MAX_TOKENS,
            "stream": False,
        }
        logger.debug(
            "%s request: model=%s, image=%d b64 chars, url=%s",
            self.name, model, len(image_b64), self._url,
        )
        response = send_with_retries(
            lambda: self._session.post(
                self._url, json=payload, timeout=self._settings.ocr_timeout
            ),
            policy=self._policy,
            label=f"{self.name} {self._root} ({model})",
            metrics=metrics,
            rate_limiter=rate_limiter,
        )
        logger.debug("%s response: HTTP %s", self.name, response.status_code)
        return extract_content(decode_json(response, self.name), self.name)
