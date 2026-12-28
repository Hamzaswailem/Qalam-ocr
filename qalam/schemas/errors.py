"""Error response schemas.

Every error the API returns uses one consistent envelope so clients can rely on
a single shape:

    {"detail": {"code": "DOCUMENT_NOT_FOUND", "message": "Document does not exist."}}
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """The machine-readable `code` + human-readable `message` pair."""

    code: str = Field(
        ...,
        description="Stable, machine-readable error code (SCREAMING_SNAKE_CASE).",
        examples=["DOCUMENT_NOT_FOUND"],
    )
    message: str = Field(
        ...,
        description="Human-readable explanation of what went wrong.",
        examples=["Document does not exist."],
    )


class ErrorResponse(BaseModel):
    """Top-level error envelope wrapping an :class:`ErrorDetail`."""

    detail: ErrorDetail

    model_config = {
        "json_schema_extra": {
            "example": {
                "detail": {
                    "code": "DOCUMENT_NOT_FOUND",
                    "message": "Document does not exist.",
                }
            }
        }
    }
