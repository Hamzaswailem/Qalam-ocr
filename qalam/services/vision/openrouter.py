"""OpenRouter vision provider.

Sends page images to OpenRouter's OpenAI-compatible ``/chat/completions``
endpoint (default model: Qwen3-VL-32B-Instruct). Requires an API key from
https://openrouter.ai — configured via ``OPENROUTER_API_KEY``; never hardcoded.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qalam.core.config import Settings
from qalam.core.exceptions import VisionConfigError
from qalam.core.logging import get_logger
from qalam.services.metrics import OcrRunMetrics
from qalam.services.vision.base import VisionProvider, build_pooled_session
from qalam.services.vision.chat_completions import (
    build_messages,
    decode_json,
    extract_content,
)
from qalam.services.vision.retry import RetryPolicy, send_with_retries

if TYPE_CHECKING:
    from qalam.core.rate_limiter import RateLimiter

logger = get_logger(__name__)


class OpenRouterProvider(VisionProvider):
    """Whole-page transcription via OpenRouter (OpenAI-compatible chat API)."""

    name = "openrouter"
    is_cloud = True  # remote API → the OCR service rate-limits our requests

    def __init__(self, settings: Settings) -> None:
        if not settings.openrouter_api_key:
            raise VisionConfigError(
                "OPENROUTER_API_KEY is not set, so API mode cannot run. Add "
                "OPENROUTER_API_KEY=<your key> to .env, or set QALAM_LOCAL=on to use a "
                "local model server.",
                env_var="OPENROUTER_API_KEY",
            )
        self._settings = settings
        self._url = settings.openrouter_base_url.rstrip("/") + "/chat/completions"
        self._session = build_pooled_session(settings.max_concurrent_requests)
        self._session.headers.update(
            {
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                # Optional attribution headers OpenRouter uses for app rankings.
                "X-Title": settings.app_name,
            }
        )
        self._policy = RetryPolicy(
            max_attempts=settings.retry_max_attempts,
            base_delay=settings.retry_base_delay,
            max_delay=settings.retry_max_delay,
        )

    def check_ready(self, requested_model: str | None = None) -> str | None:
        """API mode needs no network check: the key was verified in ``__init__``."""
        return requested_model or self._settings.openrouter_model

    def transcribe(
        self,
        prompt: str,
        image_b64: str,
        *,
        metrics: OcrRunMetrics | None = None,
        rate_limiter: "RateLimiter | None" = None,
        model: str | None = None,
    ) -> str:
        """Send one page image to OpenRouter and return its Markdown transcription."""
        model = model or self._settings.openrouter_model
        payload: dict[str, Any] = {
            "model": model,
            "messages": build_messages(prompt, image_b64),
            # Greedy decoding for deterministic OCR; max_tokens caps a page that
            # falls into a repetition loop so it fails fast instead of hanging.
            # Deliberately NOT setting frequency_penalty: it penalizes the model
            # for repeating any token already used in the response, which also
            # penalizes *legitimately* repeated Arabic words/Quranic refrains —
            # a direct, verified mechanism for semantic word substitution and
            # verse corruption. Degenerate repetition loops are better caught
            # after the fact (see `PROMPT`'s no-repeat rule + the max_tokens cap
            # above) than prevented by punishing every page's decoding.
            "temperature": 0.0,
            "max_tokens": self._settings.openrouter_max_tokens,
            # Ask OpenRouter to include usage accounting (incl. the credit cost)
            # in the response body so we can total the per-document spend.
            "usage": {"include": True},
        }
        logger.debug(
            "openrouter request: model=%s, image=%d b64 chars, url=%s",
            model, len(image_b64), self._url,
        )
        response = send_with_retries(
            lambda: self._session.post(
                self._url, json=payload, timeout=self._settings.ocr_timeout
            ),
            policy=self._policy,
            label=f"openrouter ({model})",
            metrics=metrics,
            rate_limiter=rate_limiter,
        )
        logger.debug("openrouter response: HTTP %s", response.status_code)
        data = decode_json(response, "openrouter")
        content = self._extract_content(data)
        if metrics is not None:
            self._record_cost(data, metrics)
        return content

    @staticmethod
    def _record_cost(data: dict[str, Any], metrics: OcrRunMetrics) -> None:
        """Record this response's credit cost from OpenRouter's usage accounting.

        Best-effort: usage accounting is only present when requested and the
        upstream provider reports it, so a missing/malformed ``usage.cost`` is
        silently ignored rather than failing an otherwise-successful page.
        """
        usage = data.get("usage") if isinstance(data, dict) else None
        cost = usage.get("cost") if isinstance(usage, dict) else None
        if isinstance(cost, (int, float)):
            metrics.record_cost(float(cost))

    @staticmethod
    def _extract_content(data: dict[str, Any]) -> str:
        """Pull the transcription out of a chat-completions response body."""
        return extract_content(data, "openrouter")
