"""Hugging Face vision provider (local): a TGI or vLLM server you run yourself.

Pages go to the server's OpenAI-compatible ``POST /v1/chat/completions``. The
model is ``QALAM_LOCAL_MODEL`` (or ``--model`` / the upload's model) when set;
otherwise the one model the server reports on ``GET /v1/models``. These servers
do not say whether a model can read images, so choosing a vision model is the
operator's job. Qalam sends no API key and never contacts huggingface.co.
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
from qalam.services.vision.local_chat import _PROBE_TIMEOUT, LocalChatProvider
from qalam.services.vision.local_errors import probe_failed
from qalam.services.vision.target import url_example

logger = get_logger(__name__)

_START_HINT = (
    "TGI: `docker run ... -p 8080:80 ghcr.io/huggingface/text-generation-inference "
    "--model-id <model>`; vLLM: `vllm serve <model> --port 8080`"
)


def _model_id(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def list_served_models(
    session: Any, root: str, timeout: float = _PROBE_TIMEOUT, *,
    url_var: str = "QALAM_LOCAL_URL",
) -> list[str]:
    """``GET {root}/v1/models`` and return the served model ids (stripped, unique, sorted).

    Accepts vLLM's ``{"data": [{"id": ...}]}`` and TGI's bare ``{"id": ...}``.

    Raises:
        LocalServerUnavailableError: Unreachable (E5), auth required (E11), no
            ``/v1/models`` (E12a) or an unexpected answer (E12b); a malformed URL is E4.
    """
    try:
        response = session.get(f"{root}/v1/models", timeout=timeout)
    except (requests.RequestException, LocationValueError) as exc:
        raise probe_failed(
            "TGI or vLLM", root, exc, url_var=url_var,
            example=url_example("huggingface", url_var), start_hint=_START_HINT,
        ) from exc
    status = response.status_code
    if status in (401, 403):
        raise LocalServerUnavailableError(
            f"The Hugging Face server at {root} requires an API key (HTTP {status}). "
            "Qalam does not send one: start TGI or vLLM without --api-key (and without "
            "VLLM_API_KEY), or set QALAM_LOCAL_URL=<address of a server without "
            "authentication>.",
            env_var="QALAM_LOCAL_URL",
        )
    if status == 404:
        raise LocalServerUnavailableError(
            f"The Hugging Face server at {root} has no /v1/models endpoint (HTTP 404). "
            "Qalam needs a TGI version with /v1/models (2.3 or newer), or vLLM: update "
            "the server, or set QALAM_LOCAL_URL=http://<host>:8080 to point at one (not "
            "at Qalam's own port 8000).",
            env_var="QALAM_LOCAL_URL",
        )

    def unexpected(detail: str) -> LocalServerUnavailableError:
        return LocalServerUnavailableError(
            f"The Hugging Face server at {root} returned an unexpected model list "
            f"({detail}). Check that QALAM_LOCAL_URL points at TGI or vLLM, e.g. "
            "QALAM_LOCAL_URL=http://localhost:8080.",
            env_var="QALAM_LOCAL_URL",
        )

    if not 200 <= status < 300:
        raise unexpected(f"HTTP {status}")
    try:
        data = response.json()
    except ValueError as exc:
        raise unexpected("the response is not JSON") from exc
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        ids = [_model_id(m.get("id")) for m in data["data"] if isinstance(m, dict)]
    elif isinstance(data, dict) and _model_id(data.get("id")):
        ids = [_model_id(data.get("id"))]
    else:
        raise unexpected("no 'data' list or 'id' in the response")
    return sorted({i for i in ids if i})


def detect_served_model(
    session: Any, root: str, timeout: float = _PROBE_TIMEOUT, *,
    url_var: str = "QALAM_LOCAL_URL",
) -> str:
    """Return the one model the server serves.

    Raises:
        LocalModelUnavailableError: Nothing served (E13) or several (E14).
        LocalServerUnavailableError: See :func:`list_served_models`.
    """
    ids = list_served_models(session, root, timeout, url_var=url_var)
    if not ids:
        raise LocalModelUnavailableError(
            f"The Hugging Face server at {root} serves no model. Start it with a vision "
            "model (TGI --model-id <model>, or `vllm serve <model>`), or set "
            "QALAM_LOCAL_MODEL=<model id> in .env.",
            env_var="QALAM_LOCAL_MODEL",
        )
    if len(ids) > 1:
        raise LocalModelUnavailableError(
            f"The Hugging Face server at {root} serves {len(ids)} models "
            f"({', '.join(ids)}). Set QALAM_LOCAL_MODEL=<one of them> in .env.",
            env_var="QALAM_LOCAL_MODEL",
        )
    return ids[0]


class HuggingFaceProvider(LocalChatProvider):
    """Whole-page transcription via a TGI or vLLM OpenAI-compatible chat API."""

    name = "huggingface"

    def _probe(self) -> None:
        list_served_models(self._session, self._root, _PROBE_TIMEOUT, url_var=self._url_var)

    def _detect(self) -> str:
        return detect_served_model(
            self._session, self._root, _PROBE_TIMEOUT, url_var=self._url_var
        )
