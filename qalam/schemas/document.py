"""Schemas for the document status, list and delete endpoints.

The status response has a slightly different shape per state:

  * queued / processing -> id, status, progress
  * completed           -> id, status, progress, links{pdf, markdown}
  * failed              -> id, status, error

A single response type models this with optional state-specific fields; the
endpoint uses `response_model_exclude_none=True`, so null fields are dropped.
"""
from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from qalam.database.models import DocumentStatus


class DocumentLinks(BaseModel):
    """Download links for a completed document."""

    pdf: str = Field(..., description="Relative URL to download the source PDF.")
    markdown: str = Field(
        ..., description="Relative URL to download the generated Markdown."
    )


def _links_for(document, api_prefix: str) -> DocumentLinks | None:
    if document.status is not DocumentStatus.COMPLETED:
        return None
    base = f"{api_prefix}/documents/{document.id}"
    return DocumentLinks(pdf=f"{base}/pdf", markdown=f"{base}/markdown")


class DocumentStatusResponse(BaseModel):
    """Status of a document's OCR job.

    Build these via :meth:`from_document` rather than by hand so the state ->
    fields mapping stays in one place.
    """

    id: UUID = Field(..., description="Public UUIDv4 identifier of the document.")
    filename: str | None = Field(default=None, description="Original uploaded filename.")
    status: DocumentStatus = Field(..., description="Current lifecycle status.")
    progress: int | None = Field(
        default=None, description="Completion percentage (0-100).", ge=0, le=100
    )
    links: DocumentLinks | None = Field(
        default=None, description="Present only when status is `completed`."
    )
    error: str | None = Field(
        default=None, description="Present only when status is `failed`."
    )
    page_count: int | None = Field(
        default=None,
        description="Total pages in the source PDF; `null` until OCR completes.",
        ge=0,
    )
    provider: str | None = Field(
        default=None, description="Vision backend (`openrouter`, `ollama`, `lmstudio` or `huggingface`), set at upload."
    )
    model: str | None = Field(
        default=None, description="Model this document is (or was) transcribed with."
    )

    @classmethod
    def from_document(cls, document, api_prefix: str) -> "DocumentStatusResponse":
        """Construct the state-appropriate response from an ORM Document."""
        return cls(
            id=document.id,
            filename=getattr(document, "filename", None),
            status=document.status,
            progress=document.progress,
            links=_links_for(document, api_prefix),
            error=document.error if document.status is DocumentStatus.FAILED else None,
            page_count=getattr(document, "page_count", None),
            provider=getattr(document, "provider", None),
            model=getattr(document, "model", None),
        )

    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
                "filename": "mybook.pdf",
                "status": "completed",
                "progress": 100,
                "links": {
                    "pdf": "/api/v1/documents/3fa85f64-5717-4562-b3fc-2c963f66afa6/pdf",
                    "markdown": "/api/v1/documents/3fa85f64-5717-4562-b3fc-2c963f66afa6/markdown",
                },
                "page_count": 240,
                "provider": "openrouter",
                "model": "qwen/qwen3-vl-235b-a22b-instruct",
            }
        }
    }


class DocumentListItem(BaseModel):
    """A single row in the document list."""

    id: UUID = Field(..., description="Public UUIDv4 identifier.")
    filename: str = Field(..., description="Original uploaded filename.")
    status: DocumentStatus = Field(..., description="Current lifecycle status.")
    progress: int = Field(..., description="Completion percentage (0-100).", ge=0, le=100)
    size: int = Field(..., description="Stored PDF size in bytes.", ge=0)
    created_at: datetime = Field(..., description="Upload date/time (UTC).")
    updated_at: datetime = Field(..., description="Last update timestamp (UTC).")
    processing_time: float | None = Field(
        default=None, description="Seconds spent transcribing; `null` until completion.", ge=0
    )
    cost: float | None = Field(
        default=None,
        description="Inference cost in USD for a cloud run; `null` for a local run or before completion.",
        ge=0,
    )
    provider: str | None = Field(default=None, description="Vision backend used.")
    model: str | None = Field(default=None, description="Model used for the transcription.")
    page_count: int | None = Field(
        default=None, description="Total pages; `null` until OCR completes.", ge=0
    )
    error: str | None = Field(default=None, description="Failure message, if `failed`.")
    links: DocumentLinks | None = Field(
        default=None, description="Download links, present only when `completed`."
    )

    @classmethod
    def from_document(cls, document, api_prefix: str) -> "DocumentListItem":
        """Build a list row from an ORM Document."""
        return cls(
            id=document.id,
            filename=document.filename,
            status=document.status,
            progress=document.progress,
            size=document.size_bytes,
            created_at=document.created_at,
            updated_at=document.updated_at,
            processing_time=document.processing_time_seconds,
            cost=document.cost,
            provider=document.provider,
            model=document.model,
            page_count=document.page_count,
            error=document.error if document.status is DocumentStatus.FAILED else None,
            links=_links_for(document, api_prefix),
        )


class DocumentListResponse(BaseModel):
    """A page of documents plus pagination metadata."""

    items: list[DocumentListItem] = Field(..., description="Documents, newest first.")
    total: int = Field(..., description="Total documents matching the query.", ge=0)
    limit: int = Field(..., description="Page size used for this response.", ge=1)
    offset: int = Field(..., description="Number of documents skipped.", ge=0)


class DocumentDeleteResponse(BaseModel):
    """Result of deleting a single document."""

    id: UUID = Field(..., description="Identifier of the document that was deleted.")
    deleted: bool = Field(..., description="Always `true`: the document was removed.")
    message: str = Field(..., description="Human-readable outcome message.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
                "deleted": True,
                "message": "Document deleted.",
            }
        }
    }
