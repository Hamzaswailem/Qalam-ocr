"""Schemas for editing a document's generated Markdown.

The edit endpoint (``PUT /api/v1/documents/{id}/markdown``) lets a client submit
a corrected transcription that overwrites the stored ``.md`` file in place (no
duplicate is created). The request carries the full replacement text; the
response echoes the stored (normalized) Markdown back so the client can confirm
exactly what was persisted.
"""
from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field

from qalam.database.models import DocumentStatus
from qalam.schemas.document import DocumentLinks


class MarkdownUpdateRequest(BaseModel):
    """Body for replacing a document's Markdown with user-edited content."""

    content: str = Field(
        ...,
        min_length=1,
        description="The full, edited Markdown that will replace the stored file.",
        examples=["# العنوان\n\nنص محرَّر بعد التدقيق."],
    )

    model_config = {
        "json_schema_extra": {
            "example": {"content": "# العنوان\n\nنص محرَّر بعد التدقيق."}
        }
    }


class MarkdownUpdateResponse(BaseModel):
    """Result of a successful Markdown edit — echoes back what was stored."""

    id: UUID = Field(..., description="Public UUIDv4 identifier of the document.")
    status: DocumentStatus = Field(..., description="Current lifecycle status.")
    message: str = Field(..., description="Human-readable outcome message.")
    content: str = Field(..., description="The Markdown that was persisted (normalized).")
    links: DocumentLinks | None = Field(
        default=None, description="Download links for the document."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
                "status": "completed",
                "message": "Markdown updated.",
                "content": "# العنوان\n\nنص محرَّر بعد التدقيق.",
                "links": {
                    "pdf": "/api/v1/documents/3fa85f64-5717-4562-b3fc-2c963f66afa6/pdf",
                    "markdown": "/api/v1/documents/3fa85f64-5717-4562-b3fc-2c963f66afa6/markdown",
                },
            }
        }
    }
