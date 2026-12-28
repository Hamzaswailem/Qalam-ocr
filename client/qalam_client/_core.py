"""Request building and response parsing shared by the sync and async clients."""
from __future__ import annotations

import os
from contextlib import ExitStack
from pathlib import Path
from typing import IO, Any, Union

import httpx

from qalam_client._errors import QalamConnectionError, error_from_response

API_PREFIX = "/api/v1"
DEFAULT_TIMEOUT = 60.0
DEFAULT_FILENAME = "document.pdf"

#: What ``upload`` accepts: a path, raw bytes, or an open binary file.
FileInput = Union[str, "os.PathLike[str]", bytes, bytearray, IO[bytes]]


def normalize_base_url(base_url: str) -> str:
    return base_url.rstrip("/")


def documents_url(base_url: str, document_id: str | None = None, suffix: str = "") -> str:
    url = f"{base_url}{API_PREFIX}/documents"
    if document_id is not None:
        url += f"/{document_id}"
    return url + suffix


def file_part(stack: ExitStack, file: FileInput, filename: str | None) -> tuple[str, Any, str]:
    """The multipart ``file`` tuple. Paths are opened in ``stack`` and closed with it."""
    if isinstance(file, (bytes, bytearray)):
        return filename or DEFAULT_FILENAME, bytes(file), "application/pdf"
    if isinstance(file, (str, os.PathLike)):
        path = Path(file)
        handle = stack.enter_context(path.open("rb"))
        return filename or path.name, handle, "application/pdf"
    name = filename or Path(getattr(file, "name", "") or DEFAULT_FILENAME).name
    return name, file, "application/pdf"


def upload_data(model: str | None) -> dict[str, str]:
    return {"model": model} if model else {}


def list_params(limit: int, offset: int, status: str | None) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if status is not None:
        params["status"] = status
    return params


def check(response: httpx.Response) -> httpx.Response:
    """Return the response, or raise the matching QalamError for an error status."""
    if response.is_success:
        return response
    try:
        body = response.json()
    except ValueError:
        body = None
    raise error_from_response(response.status_code, body, response.text)


def connection_error(exc: httpx.TransportError, base_url: str) -> QalamConnectionError:
    return QalamConnectionError(f"Could not reach Qalam at {base_url}: {exc}", code="CONNECTION_ERROR")
