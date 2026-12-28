"""Data-access layer for the Document table.

The repository is the *only* component that issues SQL for documents. Services
and workers call these methods instead of touching the ORM directly, which
keeps persistence concerns in one testable place (Repository pattern).

Each instance wraps a single :class:`AsyncSession`; callers create one per unit
of work (per request, or per worker job).
"""
from __future__ import annotations

import uuid

from sqlalchemy import delete as sa_delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from qalam.core.logging import get_logger
from qalam.database.models import Document, DocumentStatus, _utcnow

logger = get_logger(__name__)


class DocumentRepository:
    """CRUD + status transitions for :class:`Document`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    # --- Create -----------------------------------------------------------

    async def create(
        self,
        *,
        document_id: uuid.UUID,
        filename: str,
        original_path: str,
        size_bytes: int,
        provider: str | None = None,
        model: str | None = None,
    ) -> Document:
        """Insert a new document in the `queued` state with progress 0.

        ``provider`` / ``model`` are the vision backend and model the document
        will be transcribed with, fixed at upload.
        """
        document = Document(
            id=document_id,
            filename=filename,
            original_path=original_path,
            size_bytes=size_bytes,
            status=DocumentStatus.QUEUED,
            progress=0,
            provider=provider,
            model=model,
        )
        self._session.add(document)
        await self._session.commit()
        await self._session.refresh(document)
        logger.info("Created document %s (%s)", document.id, filename)
        return document

    # --- Read -------------------------------------------------------------

    async def get(self, document_id: uuid.UUID) -> Document | None:
        """Return the document by id, or None if it does not exist."""
        result = await self._session.execute(
            select(Document).where(Document.id == document_id)
        )
        document = result.scalar_one_or_none()
        logger.debug("get(%s) -> %s", document_id, "found" if document else "not found")
        return document

    async def list_by_status(self, status: DocumentStatus) -> list[Document]:
        """Return all documents currently in the given status.

        Used on startup to requeue jobs interrupted by a restart.
        """
        result = await self._session.execute(
            select(Document).where(Document.status == status)
        )
        rows = list(result.scalars().all())
        logger.debug("list_by_status(%s) -> %d row(s)", status, len(rows))
        return rows

    async def list_documents(
        self,
        *,
        limit: int,
        offset: int,
        status: DocumentStatus | None = None,
    ) -> list[Document]:
        """Return a page of documents, newest first, optionally filtered by status."""
        stmt = select(Document).order_by(Document.created_at.desc())
        if status is not None:
            stmt = stmt.where(Document.status == status)
        stmt = stmt.limit(limit).offset(offset)
        result = await self._session.execute(stmt)
        rows = list(result.scalars().all())
        logger.debug(
            "list_documents(limit=%d, offset=%d, status=%s) -> %d row(s)",
            limit, offset, status, len(rows),
        )
        return rows

    async def count(self, *, status: DocumentStatus | None = None) -> int:
        """Count documents, optionally filtered by status (for pagination totals)."""
        stmt = select(func.count()).select_from(Document)
        if status is not None:
            stmt = stmt.where(Document.status == status)
        result = await self._session.execute(stmt)
        total = int(result.scalar_one())
        logger.debug("count(status=%s) -> %d", status, total)
        return total

    # --- Status transitions ----------------------------------------------

    async def set_processing(
        self,
        document_id: uuid.UUID,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> None:
        """Mark a document as `processing` (progress reset to 0).

        ``provider`` / ``model``, when given, replace the recorded ones with what this run uses.
        """
        given = {"provider": provider, "model": model}
        await self._update(
            document_id,
            status=DocumentStatus.PROCESSING,
            progress=0,
            error=None,
            **{key: value for key, value in given.items() if value is not None},
        )

    async def set_progress(self, document_id: uuid.UUID, progress: int) -> None:
        """Store the progress percentage.

        This is a pure setter — callers (the worker) are responsible for passing
        a valid 0-100 value; clamping is a service-layer concern.
        """
        await self._update(document_id, progress=progress)

    async def set_completed(
        self,
        document_id: uuid.UUID,
        markdown_path: str,
        *,
        processing_time_seconds: float | None = None,
        cost: float | None = None,
        provider: str | None = None,
        model: str | None = None,
        page_count: int | None = None,
    ) -> None:
        """Mark a document `completed` with its Markdown path and progress 100.

        The optional completion metrics (total processing time, OpenRouter cost,
        provider/model, and page count) are stored here so the list view can
        report them without recomputing anything.
        """
        await self._update(
            document_id,
            status=DocumentStatus.COMPLETED,
            progress=100,
            markdown_path=markdown_path,
            processing_time_seconds=processing_time_seconds,
            cost=cost,
            provider=provider,
            model=model,
            page_count=page_count,
            error=None,
        )

    async def set_failed(self, document_id: uuid.UUID, error: str) -> None:
        """Mark a document `failed` and store the error message."""
        await self._update(document_id, status=DocumentStatus.FAILED, error=error)

    async def touch(self, document_id: uuid.UUID) -> None:
        """Bump ``updated_at`` without otherwise changing the row.

        Used after a Markdown edit (which only rewrites the on-disk file) so the
        list view reflects the edit time. ``updated_at`` is set explicitly rather
        than relying on the ``onupdate`` hook, which only fires when a mapped
        column actually changes value.
        """
        await self._update(document_id, updated_at=_utcnow())

    # --- Delete -----------------------------------------------------------

    async def delete(self, document_id: uuid.UUID) -> bool:
        """Delete one document row. Returns True if a row was removed."""
        result = await self._session.execute(
            sa_delete(Document).where(Document.id == document_id)
        )
        await self._session.commit()
        removed = result.rowcount or 0
        if removed:
            logger.info("Deleted document %s", document_id)
        else:
            logger.warning("Attempted to delete missing document %s", document_id)
        return removed > 0

    # --- Internal ---------------------------------------------------------

    async def _update(self, document_id: uuid.UUID, **fields) -> None:
        """Apply field updates to a document and commit.

        Loading-then-mutating (rather than a bulk UPDATE) keeps the ORM's
        `updated_at` onupdate hook working and is fine at this scale.
        """
        document = await self.get(document_id)
        if document is None:
            # Defensive: the worker owns the id it was given, so this is
            # unexpected. Log rather than raise to avoid crashing the worker.
            logger.warning("Attempted to update missing document %s", document_id)
            return
        old_status = document.status
        for key, value in fields.items():
            setattr(document, key, value)
        logger.debug(
            "Updating document %s (status %s -> %s): %s",
            document_id, old_status, fields.get("status", old_status),
            ", ".join(f"{k}={v!r}" for k, v in fields.items()),
        )
        await self._session.commit()
