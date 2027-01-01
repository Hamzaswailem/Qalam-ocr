"""Domain-level exceptions.

Services and repositories raise these framework-agnostic errors. A single set
of FastAPI exception handlers (Phase 5) maps each one to the consistent
`{"detail": {"code", "message"}}` envelope and the right HTTP status — so
business logic never needs to know about HTTP.
"""
from __future__ import annotations


class AppError(Exception):
    """Base class for all domain errors.

    Attributes:
        code: Stable machine-readable identifier (SCREAMING_SNAKE_CASE).
        message: Human-readable explanation.
        status_code: HTTP status the API layer should respond with.
    """

    code: str = "INTERNAL_ERROR"
    status_code: int = 500

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class DocumentNotFoundError(AppError):
    """The requested document id does not exist."""

    code = "DOCUMENT_NOT_FOUND"
    status_code = 404


class UnsupportedFileTypeError(AppError):
    """The uploaded file is not an accepted type (only PDF is allowed)."""

    code = "UNSUPPORTED_FILE_TYPE"
    status_code = 400


class FileTooLargeError(AppError):
    """The uploaded file exceeds the configured size limit."""

    code = "FILE_TOO_LARGE"
    status_code = 400


class StorageError(AppError):
    """A local file could not be written or read."""

    code = "STORAGE_ERROR"
    status_code = 500


class ResultNotReadyError(AppError):
    """A download was requested for output that does not exist yet."""

    code = "RESULT_NOT_READY"
    status_code = 409


class OcrError(AppError):
    """OCR failed for a document.

    Covers both problems reaching/using the local model (Ollama unreachable,
    HTTP error, timeout) and problems rendering the source PDF. The model and
    renderer are local dependencies the service relies on, so a failure here is
    treated as an upstream-dependency error (502) rather than the caller's
    fault.
    """

    code = "OCR_FAILED"
    status_code = 502


class OcrCancelledError(OcrError):
    """OCR was cancelled mid-run because the document was deleted.

    Raised from within `OcrService.transcribe_pdf` when it notices a
    cancellation request between pages; the worker catches this distinctly
    from a genuine failure so it can discard the (already orphaned) result
    without writing markdown or touching the deleted document row.
    """

    code = "OCR_CANCELLED"


class VisionUnavailableError(OcrError):
    """The chosen vision backend cannot run (not configured, unreachable, no model).

    Carries ``env_var``: the `.env` variable the operator should fix. It is used
    in log lines; the HTTP envelope stays ``{"detail": {"code", "message"}}``.
    Subclasses :class:`OcrError` so existing handlers keep working.
    """

    code = "VISION_UNAVAILABLE"
    status_code = 503

    def __init__(self, message: str, *, env_var: str) -> None:
        super().__init__(message)
        self.env_var = env_var


class VisionConfigError(VisionUnavailableError):
    """A setting is missing or invalid (no API key, bad switch, bad server or URL)."""

    code = "VISION_NOT_CONFIGURED"


class LocalServerUnavailableError(VisionUnavailableError):
    """The local model server cannot be reached or does not accept Qalam's requests."""

    code = "LOCAL_SERVER_UNAVAILABLE"


class LocalModelUnavailableError(VisionUnavailableError):
    """The local server has no usable vision model (none, several, or not vision)."""

    code = "LOCAL_MODEL_UNAVAILABLE"
