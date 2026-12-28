"""Pluggable vision backends for the OCR pipeline.

The pipeline talks to a :class:`~qalam.services.vision.base.VisionProvider`;
which concrete backend it gets is decided here from configuration
(``VISION_PROVIDER=openrouter|ollama``), so switching providers never touches
the pipeline code.
"""
from __future__ import annotations

from qalam.core.config import Settings
from qalam.core.exceptions import OcrError
from qalam.core.logging import get_logger
from qalam.services.vision.base import VisionProvider
from qalam.services.vision.ollama import OllamaProvider
from qalam.services.vision.openrouter import OpenRouterProvider

logger = get_logger(__name__)

__all__ = [
    "OllamaProvider",
    "OpenRouterProvider",
    "VisionProvider",
    "create_vision_provider",
]


def create_vision_provider(settings: Settings) -> VisionProvider:
    """Instantiate the vision provider selected by ``settings.vision_provider``."""
    provider = settings.vision_provider.lower()
    logger.debug("Creating vision provider: %s", provider)
    if provider == "openrouter":
        return OpenRouterProvider(settings)
    if provider == "ollama":
        return OllamaProvider(settings)
    raise OcrError(  # unreachable via Settings (Literal-validated); guards direct use
        f"Unknown vision provider {provider!r}; expected 'openrouter' or 'ollama'."
    )
