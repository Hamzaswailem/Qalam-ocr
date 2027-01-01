"""SQLAlchemy ORM models.

The database stores only metadata and *file locations*, never the PDF or
Markdown bytes themselves (those live on the local filesystem under
`storage/`).
"""
from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Enum, Float, Integer, String, Text, Uuid
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class DocumentStatus(str, enum.Enum):
    """Lifecycle states of a document as it moves through the OCR pipeline."""

    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


def _utcnow() -> datetime:
    """Timezone-aware UTC now (avoids the deprecated naive utcnow())."""
    return datetime.now(timezone.utc)


class Document(Base):
    """A single uploaded PDF and the state of its OCR job.

    The public identifier is a UUIDv4 (`id`); incremental integer keys are
    never exposed. `original_path` / `markdown_path` point at local files.
    """

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    original_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    markdown_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)

    status: Mapped[DocumentStatus] = mapped_column(
        Enum(DocumentStatus, native_enum=False, length=16),
        nullable=False,
        default=DocumentStatus.QUEUED,
    )
    progress: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    # --- Completion metrics (populated by the worker when OCR finishes) -----
    processing_time_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Total inference cost in USD for a cloud run; None for a local run.
    cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    # The vision backend ("openrouter" / "ollama" / "lmstudio" / "huggingface") and the model this upload uses.
    provider: Mapped[str | None] = mapped_column(String(32), nullable=True)
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # Total pages in the source PDF; recorded once OCR completes.
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<Document id={self.id} filename={self.filename!r} "
            f"status={self.status.value} progress={self.progress}>"
        )
