"""Local Ollama vision provider.

Talks to an Ollama server's native ``/api/generate`` endpoint — the original,
fully offline backend. Selected with ``QALAM_LOCAL=on`` (``QALAM_LOCAL_SERVER=ollama``,
the default) or, in older setups, ``VISION_PROVIDER=ollama``. The server may be on
this machine or on another machine of the network.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import requests
from urllib3.exceptions import LocationValueError

from qalam.core.config import Settings
from qalam.core.exceptions import VisionConfigError
from qalam.core.logging import get_logger
from qalam.services.metrics import OcrRunMetrics
from qalam.services.vision.base import VisionProvider, build_pooled_session
from qalam.services.vision.local_errors import probe_failed
from qalam.services.vision.retry import RetryPolicy, send_with_retries
from qalam.services.vision.target import (
    DEFAULT_OLLAMA_ENDPOINT,
    VisionTarget,
    resolve_vision_target,
    url_example,
)

if TYPE_CHECKING:
    from qalam.core.rate_limiter import RateLimiter

logger = get_logger(__name__)

_PROBE_TIMEOUT = 5  # seconds for the readiness probe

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

    def __init__(self, settings: Settings, target: VisionTarget | None = None) -> None:
        self._settings = settings
        self._target = target or self._target_from(settings)
        self._session = build_pooled_session(settings.max_concurrent_requests)
        self._policy = RetryPolicy(
            max_attempts=settings.retry_max_attempts,
            base_delay=settings.retry_base_delay,
            max_delay=settings.retry_max_delay,
        )

    @staticmethod
    def _target_from(settings: Settings) -> VisionTarget:
        """The Ollama target for `settings`.

        Used when the provider is built directly (not through the factory): an
        Ollama target is resolved as usual; otherwise today's endpoint and model
        (``QALAM_OLLAMA_URL`` / ``QALAM_OLLAMA_MODEL``) are used.
        """
        try:
            target = resolve_vision_target(settings)
            if target.provider == "ollama":
                return target
        except VisionConfigError:
            pass
        endpoint = settings.ollama_url
        root = endpoint.rstrip("/").removesuffix("/api/generate")
        return VisionTarget(
            mode="local", provider="ollama", decided_by="VISION_PROVIDER",
            root_url=root, endpoint=endpoint, model=settings.ocr_model, model_auto=False,
            url_source="default" if endpoint == DEFAULT_OLLAMA_ENDPOINT else "QALAM_OLLAMA_URL",
            url_var="QALAM_OLLAMA_URL", is_cloud=False,
        )

    def check_ready(self, requested_model: str | None = None) -> str | None:
        """Probe ``GET {root}/api/version``; any HTTP answer means the server is up.

        Raises:
            LocalServerUnavailableError: The server cannot be reached (E5).
        """
        target = self._target
        try:
            self._session.get(f"{target.root_url}/api/version", timeout=_PROBE_TIMEOUT)
        except (requests.RequestException, LocationValueError) as exc:
            url_var = target.url_var or "QALAM_LOCAL_URL"
            raise probe_failed(
                "Ollama", target.root_url, exc,
                url_var=url_var, example=url_example("ollama", url_var),
                start_hint="run `ollama serve`, or start the Ollama app",
            ) from exc
        return requested_model or target.model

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
        model = model or self._target.model or self._settings.ocr_model
        endpoint = self._target.endpoint
        payload = {
            "model": model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "options": _MODEL_OPTIONS,
        }
        logger.debug(
            "ollama request: model=%s, image=%d b64 chars, url=%s",
            model, len(image_b64), endpoint,
        )
        response = send_with_retries(
            lambda: self._session.post(
                endpoint,
                json=payload,
                timeout=self._settings.ocr_timeout,
            ),
            policy=self._policy,
            label=f"ollama {endpoint} ({model})",
            metrics=metrics,
            rate_limiter=rate_limiter,
        )
        logger.debug("ollama response: HTTP %s", response.status_code)
        return response.json().get("response", "").strip()
