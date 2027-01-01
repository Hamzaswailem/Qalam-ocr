"""LM Studio vision provider (local).

Pages go to LM Studio's OpenAI-compatible ``POST /v1/chat/completions``. Which
model to use is decided like this:

* ``QALAM_LOCAL_MODEL`` (or ``--model`` / the upload's model) when set;
* otherwise the one **vision** model LM Studio has loaded, found through
  ``GET /api/v1/models`` (LM Studio 0.4.0 or newer). Embedding and text-only
  models are ignored; none or several loaded vision models is an error that
  names the ``.env`` variable to fix.

``/v1/models`` is not used for detection because it can list models that are
downloaded but not loaded. Nothing here ever contacts a cloud service.
"""
from __future__ import annotations

from typing import Any

import requests
from urllib3.exceptions import LocationValueError

from qalam.core.exceptions import (
    LocalModelUnavailableError,
    LocalServerUnavailableError,
)
from qalam.core.logging import get_logger
from qalam.services.vision.local_chat import (  # noqa: F401 - re-exported names
    _MAX_TOKENS,
    _PROBE_TIMEOUT,
    LocalChatProvider,
)
from qalam.services.vision.local_errors import probe_failed
from qalam.services.vision.target import url_example

logger = get_logger(__name__)


def _list_models(
    session: Any, root: str, timeout: float, *, url_var: str = "QALAM_LOCAL_URL"
) -> list[dict[str, Any]]:
    """``GET {root}/api/v1/models`` and return its ``models`` list.

    Raises:
        LocalServerUnavailableError: Unreachable (E5), auth required (E6), or not
            a LM Studio 0.4.0+ model list (E9).
    """
    try:
        response = session.get(f"{root}/api/v1/models", timeout=timeout)
    except (requests.RequestException, LocationValueError) as exc:
        raise probe_failed(
            "LM Studio", root, exc, url_var=url_var, example=url_example("lmstudio", url_var),
            start_hint="open LM Studio and start its local server, or run `lms server start`",
        ) from exc
    status = response.status_code
    if status in (401, 403):
        raise LocalServerUnavailableError(
            f"LM Studio at {root} requires an API token (HTTP {status}). Qalam does not "
            "send one: turn off 'Require authentication' in LM Studio's server settings, "
            "or set QALAM_LOCAL_URL=<address of an LM Studio without authentication>.",
            env_var="QALAM_LOCAL_URL",
        )
    if status == 404:
        raise LocalServerUnavailableError(
            f"LM Studio at {root} has no /api/v1/models endpoint (HTTP 404). Qalam needs "
            "LM Studio 0.4.0 or newer: update LM Studio, or set "
            "QALAM_LOCAL_URL=http://<host>:1234 to point at one.",
            env_var="QALAM_LOCAL_URL",
        )

    def unexpected(detail: str) -> LocalServerUnavailableError:
        return LocalServerUnavailableError(
            f"LM Studio at {root} returned an unexpected model list ({detail}). Check that "
            "QALAM_LOCAL_URL points at LM Studio 0.4.0 or newer, e.g. "
            "QALAM_LOCAL_URL=http://localhost:1234.",
            env_var="QALAM_LOCAL_URL",
        )

    if not 200 <= status < 300:
        raise unexpected(f"HTTP {status}")
    try:
        data = response.json()
    except ValueError as exc:
        raise unexpected("the response is not JSON") from exc
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        raise unexpected("no 'models' list in the response")
    return [m for m in models if isinstance(m, dict)]


def detect_loaded_model(
    session: Any, root: str, timeout: float = _PROBE_TIMEOUT, *, url_var: str = "QALAM_LOCAL_URL"
) -> str:
    """Return the key of the one loaded vision model.

    Raises:
        LocalModelUnavailableError: Nothing loaded (E7), only non-vision models
            loaded (E10), or several vision models loaded (E8).
        LocalServerUnavailableError: See :func:`_list_models`.
    """
    loaded: set[str] = set()
    vision: set[str] = set()
    for entry in _list_models(session, root, timeout, url_var=url_var):
        key = entry.get("key")
        if not isinstance(key, str) or not entry.get("loaded_instances"):
            continue
        loaded.add(key)
        capabilities = entry.get("capabilities")
        if (
            entry.get("type") not in ("embedding", "decision")
            and isinstance(capabilities, dict)
            and capabilities.get("vision") is True
        ):
            vision.add(key)
    if not loaded:
        raise LocalModelUnavailableError(
            f"LM Studio at {root} has no model loaded. Load a vision model in LM Studio "
            "(or `lms load <model>`), or set QALAM_LOCAL_MODEL=<model key> in .env.",
            env_var="QALAM_LOCAL_MODEL",
        )
    if not vision:
        raise LocalModelUnavailableError(
            f"LM Studio at {root} has no vision model loaded (loaded: "
            f"{', '.join(sorted(loaded))}; embedding and text-only models cannot read "
            "pages). Load a vision model in LM Studio, or set "
            "QALAM_LOCAL_MODEL=<vision model key> in .env.",
            env_var="QALAM_LOCAL_MODEL",
        )
    if len(vision) > 1:
        raise LocalModelUnavailableError(
            f"LM Studio at {root} has {len(vision)} vision models loaded "
            f"({', '.join(sorted(vision))}). Unload all but one, or set "
            "QALAM_LOCAL_MODEL=<one of them> in .env.",
            env_var="QALAM_LOCAL_MODEL",
        )
    return next(iter(vision))


class LMStudioProvider(LocalChatProvider):
    """Whole-page transcription via LM Studio's OpenAI-compatible chat API."""

    name = "lmstudio"

    def _probe(self) -> None:
        _list_models(self._session, self._root, _PROBE_TIMEOUT, url_var=self._url_var)

    def _detect(self) -> str:
        return detect_loaded_model(
            self._session, self._root, _PROBE_TIMEOUT, url_var=self._url_var
        )
