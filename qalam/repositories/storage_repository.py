"""Local file storage repository.

The data-access layer for files — the *only* place that reads/writes PDF and
Markdown bytes on disk:

    storage/
        pdf/{uuid}.pdf
        markdown/{uuid}.md

Like :class:`~qalam.repositories.document_repository.DocumentRepository` (which is
the only place that issues SQL), this is the only place that touches the
filesystem. It is intentionally **pure I/O**: no business rules live here — size
limits, file-type validation, and readiness checks are enforced by the service
layer. The database never holds file bytes, only the paths this repository
produces. Uploads and downloads are streamed in chunks so large PDFs never sit
fully in memory.
"""
from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

from fastapi import UploadFile

from qalam.core.config import Settings, get_settings
from qalam.core.exceptions import StorageError
from qalam.core.logging import get_logger

logger = get_logger(__name__)

# Chunk size for streaming reads/writes (1 MB).
_CHUNK_SIZE = 1024 * 1024


class StorageRepository:
    """Reads and writes documents on the local filesystem.

    Constructed with a :class:`Settings` instance (dependency-injected) so it
    carries no global state and is trivial to point at a temp dir in tests.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        # Make sure the tree exists; cheap and idempotent.
        self._settings.ensure_dirs()

    # --- Path helpers -----------------------------------------------------

    def pdf_path(self, document_id: UUID | str) -> Path:
        """Absolute path where this document's PDF lives (or will live)."""
        return self._settings.pdf_dir / f"{document_id}.pdf"

    def markdown_path(self, document_id: UUID | str) -> Path:
        """Absolute path where this document's Markdown lives (or will live)."""
        return self._settings.markdown_dir / f"{document_id}.md"

    # --- Writes -----------------------------------------------------------

    async def save_upload(self, document_id: UUID | str, upload: UploadFile) -> tuple[Path, int]:
        """Stream an uploaded PDF to `storage/pdf/{id}.pdf`.

        Returns the destination path and the number of bytes written. This is
        pure I/O — the caller (service layer) is responsible for validating the
        upload (type, size) before and after calling this.
        """
        dest = self.pdf_path(document_id)
        logger.debug("save_upload: streaming document %s to %s", document_id, dest)
        total = 0
        try:
            with dest.open("wb") as out:
                while chunk := await upload.read(_CHUNK_SIZE):
                    total += len(chunk)
                    out.write(chunk)
        except OSError as exc:
            logger.error("Failed to save upload for document %s to %s: %s", document_id, dest, exc)
            dest.unlink(missing_ok=True)
            raise StorageError(f"Could not save uploaded file: {exc}") from exc

        logger.info("Stored PDF for document %s (%d bytes) at %s", document_id, total, dest)
        return dest, total

    def write_markdown(self, document_id: UUID | str, markdown: str) -> Path:
        """Write generated Markdown to `storage/markdown/{id}.md`."""
        dest = self.markdown_path(document_id)
        logger.debug("write_markdown: document %s -> %s (%d chars)", document_id, dest, len(markdown))
        try:
            dest.write_text(markdown, encoding="utf-8")
        except OSError as exc:
            logger.error("Failed to write markdown for document %s to %s: %s", document_id, dest, exc)
            raise StorageError(f"Could not write markdown: {exc}") from exc
        logger.info("Stored Markdown for document %s (%d chars) at %s", document_id, len(markdown), dest)
        return dest

    # --- Reads / streaming ------------------------------------------------

    def exists(self, path: Path) -> bool:
        """True if the given file exists on disk."""
        found = path.is_file()
        logger.debug("exists(%s) -> %s", path, found)
        return found

    def stream_file(self, path: Path) -> Iterator[bytes]:
        """Yield a file's contents in chunks (for StreamingResponse).

        Keeps memory flat regardless of file size.
        """
        logger.debug("stream_file: %s", path)
        try:
            with path.open("rb") as fh:
                while chunk := fh.read(_CHUNK_SIZE):
                    yield chunk
        except OSError as exc:
            # Raised lazily while the response body is being streamed (after the
            # route handler returned), so this log is the only visibility.
            logger.error("Failed streaming file %s: %s", path, exc)
            raise StorageError(f"Could not read file {path}: {exc}") from exc

    def read_text(self, path: Path) -> str:
        """Read a UTF-8 text artifact owned by this repository."""
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.error("Failed reading text file %s: %s", path, exc)
            raise StorageError(f"Could not read file {path}: {exc}") from exc

    async def read_text_async(self, path: Path) -> str:
        """:meth:`read_text` off the event loop.

        A book's Markdown is megabytes, and the coroutines that read it serve
        ordinary requests (status polling, metadata reads). Reading inline would
        stall every other request on this worker for the duration, so callers in
        async context use this instead. Same result, same errors — only the
        thread differs.
        """
        return await asyncio.to_thread(self.read_text, path)

    # --- Cleanup ----------------------------------------------------------

    def delete_document_files(self, document_id: UUID | str) -> None:
        """Remove both the PDF and Markdown for a document, if present."""
        pdf, markdown = self.pdf_path(document_id), self.markdown_path(document_id)
        logger.debug("delete_document_files: document %s -> %s, %s", document_id, pdf, markdown)
        pdf.unlink(missing_ok=True)
        markdown.unlink(missing_ok=True)
        logger.info("Removed stored files for document %s", document_id)
