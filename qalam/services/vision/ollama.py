"""Local Ollama vision provider.

Talks to a local Ollama instance's ``/api/generate`` endpoint — the original,
fully offline backend. Kept as a first-class provider so the pipeline can run
without any cloud dependency via ``VISION_PROVIDER=ollama``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from qalam.core.config import Settings
from qalam.core.logging import get_logger
from qalam.services.metrics import OcrRunMetrics
from qalam.services.vision.base import VisionProvider, build_pooled_session
from qalam.services.vision.retry import RetryPolicy, send_with_retries

if TYPE_CHECKING:
    from qalam.core.rate_limiter import RateLimiter

logger = get_logger(__name__)

# Decoding options sent to Ollama. `temperature: 0` (greedy) is required for
# deterministic OCR, but greedy decoding lets Qwen2.5-VL fall into a degenerate
# repetition loop on some pages (a single page once ran 266s emitting hundreds
# of copies of the same sentence). `repeat_penalty` / `repeat_last_n` break that
# loop and `num_predict` is a hard ceiling so a stuck page fails fast instead of
# hanging.
_MODEL_OPTIONS = {
    "temperature": 0.0,
    "num_ctx": 8192,
    "repeat_penalty": 1.3,
    "repeat_last_n": 256,
    "num_predict": 2000,
}


class OllamaProvider(VisionProvider):
    """Whole-page transcription via a local Ollama vision model."""

    name = "ollama"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._session = build_pooled_session(settings.max_concurrent_requests)
        self._policy = RetryPolicy(
            max_attempts=settings.retry_max_attempts,
            base_delay=settings.retry_base_delay,
            max_delay=settings.retry_max_delay,
        )

    def transcribe(
        self,
        prompt: str,
        image_b64: str,
        *,
        metrics: OcrRunMetrics | None = None,
        rate_limiter: "RateLimiter | None" = None,
        model: str | None = None,
    ) -> str:
        """Send one page image to Ollama and return its Markdown transcription.

        Ollama is local, so ``rate_limiter`` is accepted only to satisfy the
        provider interface — the OCR service always passes ``None`` here and
        local inference is never throttled.
        """
        model = model or self._settings.ocr_model
        payload = {
            "model": model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "options": _MODEL_OPTIONS,
        }
        logger.debug(
            "ollama request: model=%s, image=%d b64 chars, url=%s",
            model, len(image_b64), self._settings.ollama_url,
        )
        response = send_with_retries(
            lambda: self._session.post(
                self._settings.ollama_url,
                json=payload,
                timeout=self._settings.ocr_timeout,
            ),
            policy=self._policy,
            label=f"ollama ({model})",
            metrics=metrics,
            rate_limiter=rate_limiter,
        )
        logger.debug("ollama response: HTTP %s", response.status_code)
        return response.json().get("response", "").strip()
