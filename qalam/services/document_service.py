"""Document application service.

Orchestrates the document lifecycle and owns all of its **business rules and
validation**: accepting only PDFs, enforcing the upload size cap, generating the
public UUID, and deciding when a download is available. It composes the two
repositories — :class:`DocumentRepository` (database rows) and
:class:`StorageRepository` (file bytes) — so the API routes stay thin: a route
validates the request shape, calls one method here, and shapes the response.

This layer is framework-agnostic beyond accepting FastAPI's ``UploadFile`` (the
transport type for a streamed multipart upload). It raises domain
:mod:`~qalam.core.exceptions` rather than HTTP errors; the API exception handlers
translate those into the response envelope.
"""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from qalam.core.config import Settings, get_settings
from qalam.core.exceptions import (
    DocumentNotFoundError,
    FileTooLargeError,
    ResultNotReadyError,
    UnsupportedFileTypeError,
)
from qalam.core.logging import get_logger
from qalam.database.models import Document, DocumentStatus
from qalam.repositories.document_repository import DocumentRepository
from qalam.repositories.storage_repository import StorageRepository
from qalam.services.markdown_service import MarkdownService
from qalam.services.vision.target import VisionTarget
from qalam.workers.ocr_worker import OcrWorker

logger = get_logger(__name__)

# Only PDF uploads are accepted. We check both the declared content type and the
# filename extension; a magic-byte check follows once the file is on disk.
_PDF_CONTENT_TYPES = {"application/pdf", "application/x-pdf"}
_PDF_MAGIC = b"%PDF-"


@dataclass(frozen=True)
class FileDownload:
    """A streamable file plus the metadata a route needs to serve it."""

    stream: object  # Iterator[bytes]; kept loose to avoid leaking storage types
    media_type: str
    filename: str


class DocumentService:
    """Create documents from uploads, fetch them, and serve their files.

    Constructed per unit of work with a request-scoped database repository plus
    the (stateless) storage repository, so it holds no global state. All upload
    validation, size limits, and download-readiness checks live here.
    """

    def __init__(
        self,
        repository: DocumentRepository,
        storage: StorageRepository,
        settings: Settings | None = None,
        markdown_service: MarkdownService | None = None,
        worker: OcrWorker | None = None,
    ) -> None:
        self._repo = repository
        self._storage = storage
        self._settings = settings or get_settings()
        # The Markdown seam owns normalization + writing; reuse it for edits so
        # user-supplied Markdown is stored exactly like generated Markdown.
        self._markdown = markdown_service or MarkdownService(storage)
        # Optional: lets delete_document cancel an active/queued OCR run
        # instead of leaving the worker to finish a job for a deleted document.
        # It also supplies the provider and default model each upload is fixed to.
        self._worker = worker

    async def create_from_upload(
        self, upload: UploadFile, *, model: str | None = None
    ) -> Document:
        """Validate a PDF upload, store it, and create its `queued` record.

        ``model`` optionally picks the vision model for this document (for the
        provider the service runs); blank means the configured default.

        Returns the freshly created :class:`Document`. The caller is responsible
        for enqueuing it with the OCR worker.

        Raises:
            UnsupportedFileTypeError: The upload is not a PDF.
            FileTooLargeError: The upload exceeds the configured size cap.
            VisionUnavailableError: ``QALAM_LOCAL`` is set and the vision backend
                cannot run (no API key, server unreachable, no model); HTTP 503.
            StorageError: The file could not be written.
        """
        logger.debug(
            "create_from_upload: filename=%r, content_type=%r, declared_size=%s",
            upload.filename, upload.content_type, upload.size,
        )
        self._validate_pdf_metadata(upload)
        self._validate_size(upload.size)  # fail fast when the size is known
        # With QALAM_LOCAL written, refuse the upload now (503) when the vision backend
        # cannot run, before anything is stored.
        target = await self._preflight(model)

        document_id = uuid.uuid4()
        logger.info("Upload started: %s -> document %s", upload.filename, document_id)

        dest, size = await self._storage.save_upload(document_id, upload)

        # Defensive size check for clients that stream without a Content-Length.
        try:
            self._validate_size(size)
            # Content-sniff the stored file so a mislabeled non-PDF is rejected
            # even if it claimed `application/pdf`.
            if not self._looks_like_pdf(dest):
                raise UnsupportedFileTypeError("Only PDF files are accepted.")
        except (FileTooLargeError, UnsupportedFileTypeError) as exc:
            logger.warning(
                "Rejecting upload for document %s after write (%d bytes): %s; "
                "cleaning up stored files",
                document_id, size, exc,
            )
            self._storage.delete_document_files(document_id)
            raise

        try:
            provider, model = self._resolve_model(model, target)
            document = await self._repo.create(
                document_id=document_id,
                filename=upload.filename or f"{document_id}.pdf",
                original_path=str(dest),
                size_bytes=size,
                provider=provider,
                model=model,
            )
        except Exception:
            logger.warning(
                "Could not record document %s; cleaning up stored files", document_id
            )
            self._storage.delete_document_files(document_id)
            raise
        logger.info("Upload finished: document %s (%d bytes)", document_id, size)
        return document

    async def get_document(self, document_id: uuid.UUID) -> Document:
        """Return a document by id or raise :class:`DocumentNotFoundError`."""
        logger.debug("get_document: %s", document_id)
        document = await self._repo.get(document_id)
        if document is None:
            logger.warning("Document %s not found", document_id)
            raise DocumentNotFoundError("Document does not exist.")
        logger.debug("Document %s resolved (status=%s)", document_id, document.status)
        return document

    async def list_documents(
        self,
        *,
        limit: int,
        offset: int,
        status: DocumentStatus | None = None,
    ) -> tuple[list[Document], int]:
        """Return a page of documents (newest first) plus the total count.

        The total reflects the same optional status filter, so a client can
        paginate without re-deriving how many rows exist.
        """
        logger.debug(
            "list_documents: limit=%d, offset=%d, status=%s", limit, offset, status
        )
        documents = await self._repo.list_documents(
            limit=limit, offset=offset, status=status
        )
        total = await self._repo.count(status=status)
        logger.debug("list_documents: returned %d of %d", len(documents), total)
        return documents, total

    # --- Downloads (readiness logic lives here, not in the route) ---------

    async def get_pdf_download(self, document_id: uuid.UUID) -> FileDownload:
        """Return the source PDF stream, or raise if it is unavailable."""
        logger.debug("get_pdf_download: %s", document_id)
        document = await self.get_document(document_id)
        path = Path(document.original_path)
        if not self._storage.exists(path):
            logger.warning(
                "Source PDF missing on disk for document %s (%s)", document_id, path
            )
            raise DocumentNotFoundError("Source PDF is no longer available.")
        logger.info("Download requested: PDF for document %s", document_id)
        return FileDownload(
            stream=self._storage.stream_file(path),
            media_type="application/pdf",
            filename=document.filename,
        )

    async def get_markdown_download(self, document_id: uuid.UUID) -> FileDownload:
        """Return the generated Markdown stream, or raise if not ready yet."""
        logger.debug("get_markdown_download: %s", document_id)
        document = await self.get_document(document_id)
        if document.markdown_path is None:
            logger.debug(
                "Markdown not ready for document %s (status=%s, no path yet)",
                document_id, document.status,
            )
            raise ResultNotReadyError("Markdown is not available yet.")
        path = Path(document.markdown_path)
        if not self._storage.exists(path):
            logger.warning(
                "Markdown path recorded but missing on disk for document %s (%s)",
                document_id, path,
            )
            raise ResultNotReadyError("Markdown is not available yet.")
        logger.info("Download requested: Markdown for document %s", document_id)
        return FileDownload(
            stream=self._storage.stream_file(path),
            media_type="text/markdown; charset=utf-8",
            filename=f"{Path(document.filename).stem}.md",
        )

    # --- Editing ----------------------------------------------------------

    async def update_markdown(
        self,
        document_id: uuid.UUID,
        content: str,
    ) -> tuple[Document, str]:
        """Overwrite a completed document's Markdown with edited content.

        The existing ``.md`` file is replaced in place (no duplicate is created)
        via the Markdown service, which applies the same normalization used for
        generated output. Only a `completed` document with an existing Markdown
        file can be edited.

        Returns the refreshed document and the exact (normalized) text stored.

        Raises:
            DocumentNotFoundError: No such document.
            ResultNotReadyError: The document has no Markdown to edit yet.
        """
        logger.debug("update_markdown: document %s, %d chars", document_id, len(content))
        document = await self.get_document(document_id)
        if document.status is not DocumentStatus.COMPLETED or document.markdown_path is None:
            logger.warning(
                "Rejecting markdown edit for document %s: status=%s, has_markdown=%s",
                document_id, document.status, document.markdown_path is not None,
            )
            raise ResultNotReadyError(
                "Markdown can only be edited after OCR has completed."
            )
        path = self._markdown.persist(document_id, content)
        stored = path.read_text(encoding="utf-8")
        await self._repo.touch(document_id)
        logger.info("Markdown edited for document %s (%d chars)", document_id, len(stored))
        return await self.get_document(document_id), stored

    # --- Deletion ---------------------------------------------------------

    async def delete_document(self, document_id: uuid.UUID) -> None:
        """Delete one document: its DB record and both stored files.

        Raises:
            DocumentNotFoundError: No such document.
        """
        logger.debug("delete_document: %s", document_id)
        # Confirm existence first so a missing id is a clean 404 (and so we only
        # touch the filesystem for a document that really exists).
        document = await self.get_document(document_id)
        if self._worker is not None and document.status in (
            DocumentStatus.QUEUED, DocumentStatus.PROCESSING,
        ):
            logger.info(
                "Cancelling active OCR for document %s before deletion (status=%s)",
                document_id, document.status,
            )
            self._worker.request_cancel(document_id)
        self._storage.delete_document_files(document_id)
        await self._repo.delete(document_id)
        logger.info("Deleted document %s and its files", document_id)

    # --- Model selection --------------------------------------------------

    async def _preflight(self, requested: str | None) -> "VisionTarget | None":
        """Check the vision backend before accepting an upload (only when it applies).

        Runs only with a worker and only when ``QALAM_LOCAL`` is written; legacy
        setups keep accepting the upload and fail the document later. The blocking
        check runs in a thread. Returns the target with the model this upload will use.
        """
        if self._worker is None:
            return None
        ocr = self._worker.ocr_service
        ensure_ready = getattr(ocr, "ensure_ready", None)
        if ensure_ready is None or not getattr(ocr, "preflight_on_upload", False):
            return None
        requested = (requested or "").strip() or None
        return await asyncio.to_thread(ensure_ready, requested)

    def _resolve_model(
        self, requested: str | None, target: "VisionTarget | None" = None
    ) -> tuple[str | None, str | None]:
        """(provider, model) to record for a new upload.

        With a preflight `target`, both come from it (so concurrent uploads cannot
        swap each other's detected model). Otherwise the provider is whatever the
        OCR service runs; the model is the requested one or, when blank, the
        service default. Without a worker nothing is recorded and the worker falls
        back to its defaults.
        """
        if target is not None:
            return target.provider, target.model
        requested = (requested or "").strip() or None
        if self._worker is None:
            return None, requested
        ocr = self._worker.ocr_service
        provider = getattr(ocr, "provider_name", None)
        default_model = getattr(ocr, "model_name", None)
        return provider, requested or default_model

    # --- Validation helpers ----------------------------------------------

    @staticmethod
    def _validate_pdf_metadata(upload: UploadFile) -> None:
        """Reject non-PDF uploads by content type and extension before storing."""
        content_type = (upload.content_type or "").lower().split(";")[0].strip()
        filename = (upload.filename or "").lower()
        if content_type not in _PDF_CONTENT_TYPES and not filename.endswith(".pdf"):
            logger.warning(
                "Rejecting non-PDF upload: filename=%r, content_type=%r",
                upload.filename, upload.content_type,
            )
            raise UnsupportedFileTypeError(
                "Only PDF files are accepted (got "
                f"{upload.content_type or 'unknown'})."
            )

    def _validate_size(self, size: int | None) -> None:
        """Reject uploads larger than the configured cap (skips unknown sizes)."""
        if size is not None and size > self._settings.max_upload_bytes:
            logger.warning(
                "Rejecting oversized upload: %d bytes > cap %d",
                size, self._settings.max_upload_bytes,
            )
            raise FileTooLargeError(
                f"File exceeds the {self._settings.max_upload_bytes}-byte limit."
            )

    @staticmethod
    def _looks_like_pdf(path: Path) -> bool:
        """True if the stored file starts with the PDF magic bytes."""
        try:
            with open(path, "rb") as fh:
                return fh.read(len(_PDF_MAGIC)) == _PDF_MAGIC
        except OSError:
            return False
