"""Tests for the service layer: validation, upload orchestration, markdown."""
from __future__ import annotations

import uuid
from io import BytesIO
from types import SimpleNamespace

import pytest
from starlette.datastructures import Headers, UploadFile

from qalam.core.config import Settings
from qalam.core.exceptions import (
    DocumentNotFoundError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from qalam.repositories.document_repository import DocumentRepository
from qalam.repositories.storage_repository import StorageRepository
from qalam.services.document_service import DocumentService
from qalam.services.markdown_service import MarkdownService


def _fake_upload(filename, content_type):
    """Minimal UploadFile stand-in exposing just the metadata under validation."""
    return SimpleNamespace(filename=filename, content_type=content_type)


@pytest.mark.parametrize(
    "filename,content_type",
    [("book.pdf", "application/pdf"), ("book.PDF", "application/octet-stream")],
)
def test_validate_accepts_pdf(filename, content_type):
    # Should not raise for a PDF by content-type or by extension.
    DocumentService._validate_pdf_metadata(_fake_upload(filename, content_type))


@pytest.mark.parametrize(
    "filename,content_type",
    [
        ("photo.png", "image/png"),
        ("notes.txt", "text/plain"),
        ("doc.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("archive.zip", "application/zip"),
    ],
)
def test_validate_rejects_non_pdf(filename, content_type):
    with pytest.raises(UnsupportedFileTypeError):
        DocumentService._validate_pdf_metadata(_fake_upload(filename, content_type))


def _upload_from_bytes(data: bytes, filename: str, content_type: str) -> UploadFile:
    """Wrap raw bytes in a real Starlette UploadFile for end-to-end service calls."""
    return UploadFile(
        file=BytesIO(data),
        filename=filename,
        size=len(data),
        headers=Headers({"content-type": content_type}),
    )


async def test_create_from_upload_stores_pdf_and_record(db_session, settings, pdf_bytes):
    storage = StorageRepository(settings)
    service = DocumentService(DocumentRepository(db_session), storage, settings)

    upload = _upload_from_bytes(pdf_bytes, "book.pdf", "application/pdf")
    doc = await service.create_from_upload(upload)

    assert doc.filename == "book.pdf"
    assert doc.size_bytes == len(pdf_bytes)
    # The stored file exists and its path was recorded.
    assert storage.pdf_path(doc.id).is_file()
    assert doc.original_path == str(storage.pdf_path(doc.id))


async def test_create_from_upload_rejects_pdf_extension_with_non_pdf_bytes(
    db_session, settings
):
    """A file named *.pdf but not actually a PDF is caught by the magic-byte check."""
    storage = StorageRepository(settings)
    service = DocumentService(DocumentRepository(db_session), storage, settings)

    upload = _upload_from_bytes(b"GIF89a not a pdf", "sneaky.pdf", "application/pdf")
    with pytest.raises(UnsupportedFileTypeError):
        await service.create_from_upload(upload)

    # The partially-stored file must have been cleaned up.
    assert not list(settings.pdf_dir.glob("*.pdf"))


async def test_create_from_upload_rejects_oversized_file(db_session, tmp_path, pdf_bytes):
    """The size cap (now enforced in the service) rejects large uploads."""
    small_cap = Settings(storage_dir=tmp_path, max_upload_bytes=10)
    storage = StorageRepository(small_cap)
    service = DocumentService(DocumentRepository(db_session), storage, small_cap)

    upload = _upload_from_bytes(pdf_bytes, "big.pdf", "application/pdf")
    with pytest.raises(FileTooLargeError):
        await service.create_from_upload(upload)
    # Nothing should have been persisted.
    assert not list(small_cap.pdf_dir.glob("*.pdf"))


def test_markdown_service_normalizes_and_persists(settings):
    storage = StorageRepository(settings)
    md = MarkdownService(storage)

    path = md.persist("doc-9", "\n\n#  Title\n\nبسم الله\n\n\n")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("#  Title")
    assert text.endswith("بسم الله\n")  # exactly one trailing newline
    assert not text.endswith("\n\n")
