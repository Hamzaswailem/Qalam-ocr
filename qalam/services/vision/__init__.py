"""Pluggable vision backends for the OCR pipeline.

The pipeline talks to a :class:`~qalam.services.vision.base.VisionProvider`;
which concrete backend it gets is decided here from configuration: the
``QALAM_LOCAL=on|off`` switch (with ``QALAM_LOCAL_SERVER=ollama|lmstudio|huggingface``) or,
when the switch is not written, the older ``VISION_PROVIDER=openrouter|ollama``
(see :func:`~qalam.services.vision.target.resolve_vision_target`). Switching
providers never touches the pipeline code.
"""
from __future__ import annotations

from qalam.core.config import Settings
from qalam.core.exceptions import OcrError
from qalam.core.logging import get_logger
from qalam.services.vision.base import VisionProvider
from qalam.services.vision.huggingface import HuggingFaceProvider
from qalam.services.vision.lmstudio import LMStudioProvider
from qalam.services.vision.ollama import OllamaProvider
from qalam.services.vision.openrouter import OpenRouterProvider
from qalam.services.vision.target import VisionTarget, resolve_vision_target

logger = get_logger(__name__)

__all__ = [
    "HuggingFaceProvider",
    "LMStudioProvider",
    "OllamaProvider",
    "OpenRouterProvider",
    "VisionProvider",
    "VisionTarget",
    "create_vision_provider",
    "resolve_vision_target",
]


def create_vision_provider(
    settings: Settings, target: VisionTarget | None = None
) -> VisionProvider:
    """Instantiate the provider for `target` (resolved from `settings` when omitted).

    Raises:
        VisionConfigError: The settings are invalid, or the API key is missing in API mode.
    """
    target = target or resolve_vision_target(settings)
    logger.debug("Creating vision provider: %s (mode=%s)", target.provider, target.mode)
    if target.provider == "openrouter":
        return OpenRouterProvider(settings)
    if target.provider == "ollama":
        return OllamaProvider(settings, target)
    if target.provider == "lmstudio":
        return LMStudioProvider(settings, target)
    if target.provider == "huggingface":
        return HuggingFaceProvider(settings, target)
    raise OcrError(  # unreachable via resolve_vision_target; guards direct use
        f"Unknown vision provider {target.provider!r}; expected 'openrouter', "
        "'ollama', 'lmstudio' or 'huggingface'."
    )
