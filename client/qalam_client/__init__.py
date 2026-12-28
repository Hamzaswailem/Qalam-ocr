"""Python client for the Qalam OCR service.

    from qalam_client import QalamClient

    with QalamClient("http://qalam:8000") as qalam:
        markdown = qalam.transcribe("book.pdf")
"""
from qalam_client._async import AsyncQalamClient
from qalam_client._errors import (
    DocumentNotFound,
    FileTooLarge,
    NotReady,
    OcrFailed,
    QalamConnectionError,
    QalamError,
    UnsupportedFile,
    WaitTimeout,
)
from qalam_client._models import Document, DocumentPage
from qalam_client._sync import QalamClient

__version__ = "0.1.0"

__all__ = [
    "AsyncQalamClient",
    "Document",
    "DocumentNotFound",
    "DocumentPage",
    "FileTooLarge",
    "NotReady",
    "OcrFailed",
    "QalamClient",
    "QalamConnectionError",
    "QalamError",
    "UnsupportedFile",
    "WaitTimeout",
    "__version__",
]
