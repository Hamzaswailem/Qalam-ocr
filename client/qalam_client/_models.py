"""Plain data returned by the client (no pydantic dependency)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Statuses after which a document no longer changes on its own.
FINAL_STATUSES = frozenset({"completed", "failed"})


@dataclass(frozen=True)
class Document:
    """A document as the service reports it.

    Fields the server didn't include in a given response are ``None``. For
    example, ``links`` appears only once OCR has completed.
    """

    id: str
    status: str
    progress: int | None = None
    filename: str | None = None
    size: int | None = None
    error: str | None = None
    page_count: int | None = None
    provider: str | None = None
    model: str | None = None
    processing_time: float | None = None
    cost: float | None = None
    created_at: str | None = None
    updated_at: str | None = None
    links: dict[str, str] | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def is_done(self) -> bool:
        """True once the document is ``completed`` or ``failed``."""
        return self.status in FINAL_STATUSES

    @property
    def is_completed(self) -> bool:
        return self.status == "completed"

    @property
    def is_failed(self) -> bool:
        return self.status == "failed"

    @classmethod
    def from_json(cls, body: dict[str, Any]) -> "Document":
        """Build from any document-shaped response (upload, status or list row)."""
        meta = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
        return cls(
            id=str(body["id"]),
            status=str(body["status"]),
            progress=body.get("progress"),
            filename=body.get("filename", meta.get("filename")),
            size=body.get("size", meta.get("size")),
            error=body.get("error"),
            page_count=body.get("page_count"),
            provider=body.get("provider"),
            model=body.get("model"),
            processing_time=body.get("processing_time"),
            cost=body.get("cost"),
            created_at=body.get("created_at", meta.get("uploaded_at")),
            updated_at=body.get("updated_at"),
            links=body.get("links"),
            raw=body,
        )


@dataclass(frozen=True)
class DocumentPage:
    """One page of :meth:`QalamClient.list` results."""

    items: list[Document]
    total: int
    limit: int
    offset: int

    @classmethod
    def from_json(cls, body: dict[str, Any]) -> "DocumentPage":
        return cls(
            items=[Document.from_json(item) for item in body.get("items", [])],
            total=int(body["total"]),
            limit=int(body["limit"]),
            offset=int(body["offset"]),
        )
