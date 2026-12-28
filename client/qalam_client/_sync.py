"""Blocking client for the Qalam OCR service."""
from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx

from qalam_client import _core
from qalam_client._errors import OcrFailed, WaitTimeout
from qalam_client._models import Document, DocumentPage


class QalamClient:
    """Talk to a running Qalam OCR service.

    >>> with QalamClient("http://qalam:8000") as qalam:
    ...     markdown = qalam.transcribe("book.pdf")

    Args:
        base_url: Where the service runs, e.g. ``http://qalam:8000``.
        timeout: Seconds per HTTP request (not the whole OCR job; see :meth:`wait`).
        http_client: An ``httpx.Client`` to use instead of building one (for
            custom transports, proxies or tests). The caller keeps ownership of it.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = _core.DEFAULT_TIMEOUT,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = _core.normalize_base_url(base_url)
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout)

    # --- lifecycle ------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying HTTP client if this client created it."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> "QalamClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- endpoints ------------------------------------------------------------

    def health(self) -> bool:
        """True when the service answers ``/health``."""
        self._request("GET", f"{self.base_url}/health")
        return True

    def upload(
        self,
        file: _core.FileInput,
        *,
        filename: str | None = None,
        model: str | None = None,
    ) -> Document:
        """Upload a PDF and queue it for OCR. Returns at once with ``status == "queued"``.

        ``file`` may be a path, bytes, or an open binary file. ``model`` picks the
        vision model for this one document; leave it out for the server default.
        """
        with ExitStack() as stack:
            part = _core.file_part(stack, file, filename)
            response = self._request(
                "POST",
                _core.documents_url(self.base_url),
                files={"file": part},
                data=_core.upload_data(model),
            )
        return Document.from_json(response.json())

    def get(self, document_id: str) -> Document:
        """The document's current status."""
        return Document.from_json(self._request("GET", _core.documents_url(self.base_url, document_id)).json())

    def list(self, *, limit: int = 50, offset: int = 0, status: str | None = None) -> DocumentPage:
        """A page of documents, newest first, optionally only those with ``status``."""
        response = self._request(
            "GET", _core.documents_url(self.base_url), params=_core.list_params(limit, offset, status)
        )
        return DocumentPage.from_json(response.json())

    def download_markdown(self, document_id: str) -> str:
        """The transcribed Markdown. Raises :class:`NotReady` until OCR has completed."""
        response = self._request("GET", _core.documents_url(self.base_url, document_id, "/markdown"))
        response.encoding = "utf-8"
        return response.text

    def download_pdf(self, document_id: str, dest: str | Path | None = None) -> bytes | Path:
        """The original PDF: its bytes, or written to ``dest`` (whose path is returned)."""
        response = self._request("GET", _core.documents_url(self.base_url, document_id, "/pdf"))
        if dest is None:
            return response.content
        path = Path(dest)
        path.write_bytes(response.content)
        return path

    def update_markdown(self, document_id: str, content: str) -> str:
        """Replace the Markdown of a completed document. Returns what the server stored."""
        response = self._request(
            "PUT",
            _core.documents_url(self.base_url, document_id, "/markdown"),
            json={"content": content},
        )
        return response.json()["content"]

    def delete(self, document_id: str) -> None:
        """Delete the document and its files (cancels OCR that is still running)."""
        self._request("DELETE", _core.documents_url(self.base_url, document_id))

    # --- helpers --------------------------------------------------------------

    def wait(
        self,
        document_id: str,
        *,
        poll_interval: float = 2.0,
        timeout: float | None = None,
        on_progress: Callable[[Document], None] | None = None,
    ) -> Document:
        """Poll until the document is completed.

        Raises:
            OcrFailed: The document ended up ``failed``.
            WaitTimeout: ``timeout`` seconds passed first (the job keeps running).
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            document = self.get(document_id)
            if on_progress is not None:
                on_progress(document)
            if document.is_completed:
                return document
            if document.is_failed:
                raise OcrFailed(document)
            if deadline is not None and time.monotonic() >= deadline:
                raise WaitTimeout(document, timeout or 0)
            time.sleep(poll_interval)

    def transcribe(
        self,
        file: _core.FileInput,
        *,
        filename: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        poll_interval: float = 2.0,
        delete_after: bool = False,
    ) -> str:
        """Upload, wait for OCR, and return the Markdown in one call.

        With ``delete_after=True`` the document is removed from the server when the
        call ends, whether it succeeded or not.
        """
        document = self.upload(file, filename=filename, model=model)
        try:
            self.wait(document.id, poll_interval=poll_interval, timeout=timeout)
            return self.download_markdown(document.id)
        finally:
            if delete_after:
                self.delete(document.id)

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._http.request(method, url, **kwargs)
        except httpx.TransportError as exc:
            raise _core.connection_error(exc, self.base_url) from exc
        return _core.check(response)
