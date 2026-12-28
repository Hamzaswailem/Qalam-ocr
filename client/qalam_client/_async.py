"""Async client for the Qalam OCR service (same methods as :class:`QalamClient`)."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx

from qalam_client import _core
from qalam_client._errors import OcrFailed, WaitTimeout
from qalam_client._models import Document, DocumentPage


class AsyncQalamClient:
    """Async version of :class:`~qalam_client.QalamClient`, e.g. for FastAPI apps.

    >>> async with AsyncQalamClient("http://qalam:8000") as qalam:
    ...     markdown = await qalam.transcribe("book.pdf")
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = _core.DEFAULT_TIMEOUT,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = _core.normalize_base_url(base_url)
        self._owns_http = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=timeout)

    async def aclose(self) -> None:
        """Close the underlying HTTP client if this client created it."""
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> "AsyncQalamClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def health(self) -> bool:
        await self._request("GET", f"{self.base_url}/health")
        return True

    async def upload(
        self,
        file: _core.FileInput,
        *,
        filename: str | None = None,
        model: str | None = None,
    ) -> Document:
        # Paths are read up front: httpx's async client can't stream a sync file handle.
        if not isinstance(file, (bytes, bytearray)) and not hasattr(file, "read"):
            path = Path(file)
            file, filename = path.read_bytes(), filename or path.name
        elif hasattr(file, "read"):
            filename = filename or Path(getattr(file, "name", "") or _core.DEFAULT_FILENAME).name
            file = file.read()
        with ExitStack() as stack:
            part = _core.file_part(stack, file, filename)
            response = await self._request(
                "POST",
                _core.documents_url(self.base_url),
                files={"file": part},
                data=_core.upload_data(model),
            )
        return Document.from_json(response.json())

    async def get(self, document_id: str) -> Document:
        response = await self._request("GET", _core.documents_url(self.base_url, document_id))
        return Document.from_json(response.json())

    async def list(self, *, limit: int = 50, offset: int = 0, status: str | None = None) -> DocumentPage:
        response = await self._request(
            "GET", _core.documents_url(self.base_url), params=_core.list_params(limit, offset, status)
        )
        return DocumentPage.from_json(response.json())

    async def download_markdown(self, document_id: str) -> str:
        response = await self._request("GET", _core.documents_url(self.base_url, document_id, "/markdown"))
        response.encoding = "utf-8"
        return response.text

    async def download_pdf(self, document_id: str, dest: str | Path | None = None) -> bytes | Path:
        response = await self._request("GET", _core.documents_url(self.base_url, document_id, "/pdf"))
        if dest is None:
            return response.content
        path = Path(dest)
        path.write_bytes(response.content)
        return path

    async def update_markdown(self, document_id: str, content: str) -> str:
        response = await self._request(
            "PUT",
            _core.documents_url(self.base_url, document_id, "/markdown"),
            json={"content": content},
        )
        return response.json()["content"]

    async def delete(self, document_id: str) -> None:
        await self._request("DELETE", _core.documents_url(self.base_url, document_id))

    async def wait(
        self,
        document_id: str,
        *,
        poll_interval: float = 2.0,
        timeout: float | None = None,
        on_progress: Callable[[Document], None] | None = None,
    ) -> Document:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            document = await self.get(document_id)
            if on_progress is not None:
                on_progress(document)
            if document.is_completed:
                return document
            if document.is_failed:
                raise OcrFailed(document)
            if deadline is not None and time.monotonic() >= deadline:
                raise WaitTimeout(document, timeout or 0)
            await asyncio.sleep(poll_interval)

    async def transcribe(
        self,
        file: _core.FileInput,
        *,
        filename: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        poll_interval: float = 2.0,
        delete_after: bool = False,
    ) -> str:
        document = await self.upload(file, filename=filename, model=model)
        try:
            await self.wait(document.id, poll_interval=poll_interval, timeout=timeout)
            return await self.download_markdown(document.id)
        finally:
            if delete_after:
                await self.delete(document.id)

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        try:
            response = await self._http.request(method, url, **kwargs)
        except httpx.TransportError as exc:
            raise _core.connection_error(exc, self.base_url) from exc
        return _core.check(response)
