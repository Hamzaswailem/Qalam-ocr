"""Exceptions raised by the Qalam client.

Every error the server returns uses one envelope, ``{"detail": {"code", "message"}}``.
The client turns it into a :class:`QalamError` subclass picked by ``code``, so callers
can catch exactly the case they care about.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qalam_client._models import Document


class QalamError(Exception):
    """An error reported by the Qalam service (or an unexpected HTTP response)."""

    def __init__(self, message: str, *, code: str = "HTTP_ERROR", status: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status

    def __repr__(self) -> str:
        return f"{type(self).__name__}(code={self.code!r}, status={self.status}, message={self.message!r})"


class DocumentNotFound(QalamError):
    """No document has this id (``DOCUMENT_NOT_FOUND``, 404)."""


class NotReady(QalamError):
    """The Markdown isn't available yet (``RESULT_NOT_READY``, 409)."""


class UnsupportedFile(QalamError):
    """The upload isn't a PDF (``UNSUPPORTED_FILE_TYPE``, 400)."""


class FileTooLarge(QalamError):
    """The upload is over the server's size limit (``FILE_TOO_LARGE``, 400)."""


class QalamConnectionError(QalamError):
    """The service couldn't be reached (connection refused, DNS, timeout)."""


class OcrFailed(QalamError):
    """OCR finished with ``status == "failed"``. ``document.error`` says why."""

    def __init__(self, document: "Document") -> None:
        super().__init__(document.error or "OCR failed.", code="OCR_FAILED")
        self.document = document


class WaitTimeout(QalamError):
    """:meth:`wait` gave up before the document finished. ``document`` is its last state."""

    def __init__(self, document: "Document", timeout: float) -> None:
        super().__init__(
            f"Document {document.id} still {document.status} after {timeout:g}s.",
            code="WAIT_TIMEOUT",
        )
        self.document = document


_BY_CODE: dict[str, type[QalamError]] = {
    "DOCUMENT_NOT_FOUND": DocumentNotFound,
    "RESULT_NOT_READY": NotReady,
    "UNSUPPORTED_FILE_TYPE": UnsupportedFile,
    "FILE_TOO_LARGE": FileTooLarge,
}


def error_from_response(status: int, body: object, text: str) -> QalamError:
    """Build the right exception from an error response."""
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, dict) and "code" in detail:
        code = str(detail["code"])
        message = str(detail.get("message") or code)
        return _BY_CODE.get(code, QalamError)(message, code=code, status=status)
    snippet = text.strip()[:200] or f"HTTP {status}"
    return QalamError(snippet, code="HTTP_ERROR", status=status)
