"""Tests for the state -> response-shape mapping in the API schemas."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

from qalam.database.models import DocumentStatus
from qalam.schemas.document import DocumentStatusResponse

_PREFIX = "/api/v1"
_ID = uuid.UUID("3fa85f64-5717-4562-b3fc-2c963f66afa6")


def _doc(status, **overrides):
    """Build a minimal ORM-Document stand-in with the given status."""
    base = dict(
        id=_ID,
        status=status,
        progress=42,
        markdown_path=None,
        error=None,
        filename=None,
        page_count=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_processing_has_progress_no_links_no_error():
    resp = DocumentStatusResponse.from_document(_doc(DocumentStatus.PROCESSING), _PREFIX)
    body = resp.model_dump(mode="json", exclude_none=True)
    assert body == {"id": str(_ID), "status": "processing", "progress": 42}


def test_completed_includes_links():
    resp = DocumentStatusResponse.from_document(
        _doc(DocumentStatus.COMPLETED, progress=100, markdown_path="/x.md"), _PREFIX
    )
    body = resp.model_dump(mode="json", exclude_none=True)
    assert body["links"] == {
        "pdf": f"{_PREFIX}/documents/{_ID}/pdf",
        "markdown": f"{_PREFIX}/documents/{_ID}/markdown",
    }
    assert "error" not in body


def test_failed_includes_error_no_links():
    resp = DocumentStatusResponse.from_document(
        _doc(DocumentStatus.FAILED, error="kaboom"), _PREFIX
    )
    body = resp.model_dump(mode="json", exclude_none=True)
    assert body["error"] == "kaboom"
    assert "links" not in body
