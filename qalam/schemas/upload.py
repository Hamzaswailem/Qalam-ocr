"""Schemas for the upload endpoint (POST /api/v1/documents).

The upload response returns only the public identifier, the initial status and
lightweight metadata; the OCR itself runs in the background.
"""
from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from qalam.database.models import DocumentStatus


class UploadMetadata(BaseModel):
    """Metadata echoed back to the client right after upload."""

    filename: str = Field(..., description="Original filename as uploaded.")
    size: int = Field(..., description="Size of the stored PDF in bytes.", ge=0)
    uploaded_at: datetime = Field(..., description="UTC timestamp of upload.")


class UploadResponse(BaseModel):
    """Response body for a successful upload."""

    id: UUID = Field(..., description="Public UUIDv4 identifier of the document.")
    status: DocumentStatus = Field(
        ..., description="Initial status: always `queued` on upload."
    )
    metadata: UploadMetadata
    provider: str | None = Field(
        default=None,
        description="Vision backend this document will be transcribed with (`openrouter`, `ollama`, `lmstudio` or `huggingface`).",
    )
    model: str | None = Field(
        default=None,
        description="Model this document will be transcribed with: the requested one or the server default.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
                "status": "queued",
                "metadata": {
                    "filename": "mybook.pdf",
                    "size": 1048576,
                    "uploaded_at": "2026-07-04T17:50:00Z",
                },
                "provider": "openrouter",
                "model": "qwen/qwen3-vl-235b-a22b-instruct",
            }
        }
    }
