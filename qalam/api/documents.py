"""Document API routes (``/api/v1/documents``).

These functions are deliberately thin: each one binds/validates its inputs,
delegates to a service, and shapes the response. All OCR, storage, and
persistence logic lives in the services/worker layers behind the injected
dependencies. Domain errors raised downstream are turned into the standard
error envelope by the exception handlers registered in :mod:`qalam.main`.
"""
from __future__ import annotations

from typing import Annotated
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, File, Form, Query, UploadFile, status
from fastapi.responses import StreamingResponse

from qalam.api.deps import DocumentServiceDep, SettingsDep, WorkerDep
from qalam.core.logging import get_logger
from qalam.database.models import DocumentStatus
from qalam.schemas.document import (
    DocumentDeleteResponse,
    DocumentLinks,
    DocumentListItem,
    DocumentListResponse,
    DocumentStatusResponse,
)
from qalam.schemas.errors import ErrorResponse
from qalam.schemas.markdown import MarkdownUpdateRequest, MarkdownUpdateResponse
from qalam.schemas.upload import UploadMetadata, UploadResponse

logger = get_logger(__name__)

TAG_DOCUMENTS = "Documents"

router = APIRouter(prefix="/documents", tags=[TAG_DOCUMENTS])


def _content_disposition(filename: str) -> str:
    """Build an RFC 6266 ``Content-Disposition`` header value.

    HTTP header values must be Latin-1 encodable, but filenames here are often
    Arabic (non-Latin-1). We therefore emit an ASCII ``filename`` fallback *and*
    a UTF-8 percent-encoded ``filename*`` (which modern browsers prefer), so the
    header never raises ``UnicodeEncodeError`` and the user still gets the
    correct Arabic name.
    """
    ascii_fallback = (
        filename.encode("ascii", "replace").decode("ascii").replace('"', "_")
    )
    encoded = quote(filename, safe="")
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}"


# Reusable OpenAPI error responses (rendered with the shared envelope schema).
_NOT_FOUND = {
    "model": ErrorResponse,
    "description": "No document exists with the given id.",
}
_BAD_UPLOAD = {
    "model": ErrorResponse,
    "description": "The upload is not a PDF or exceeds the size limit.",
}
_NOT_READY = {
    "model": ErrorResponse,
    "description": "The requested output is not available yet.",
}


@router.post(
    "",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF for OCR",
    description=(
        "Accept a single PDF via multipart/form-data, store it locally, create "
        "a `queued` document record, and immediately schedule OCR on the "
        "background worker. Returns right away: poll the status endpoint to "
        "track progress. Non-PDF uploads are rejected. The optional `model` "
        "field picks the vision model for this document (for the provider the "
        "server runs); omit it for the server default. When `QALAM_LOCAL` is set "
        "in the server's configuration and the vision backend is not ready, the "
        "upload returns 503 with `VISION_NOT_CONFIGURED`, `LOCAL_SERVER_UNAVAILABLE` "
        "or `LOCAL_MODEL_UNAVAILABLE` and nothing is stored."
    ),
    responses={status.HTTP_400_BAD_REQUEST: _BAD_UPLOAD},
)
async def upload_document(
    service: DocumentServiceDep,
    worker: WorkerDep,
    file: Annotated[
        UploadFile,
        File(
            description="The source PDF to transcribe.",
            json_schema_extra={"format": "binary"},
        ),
    ],
    model: Annotated[
        str | None,
        Form(max_length=128, description="Optional vision model slug/tag for this upload."),
    ] = None,
) -> UploadResponse:
    """Store the upload, enqueue it, and return its queued identifier."""
    logger.debug("upload_document: filename=%r, model=%r", file.filename, model)
    document = await service.create_from_upload(file, model=model)
    await worker.enqueue(document.id)
    return UploadResponse(
        id=document.id,
        status=document.status,
        metadata=UploadMetadata(
            filename=document.filename,
            size=document.size_bytes,
            uploaded_at=document.created_at,
        ),
        provider=document.provider,
        model=document.model,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded documents",
    description=(
        "Return a page of uploaded documents, newest first. Supports pagination "
        "(`limit`/`offset`) and an optional `status` filter."
    ),
)
async def list_documents(
    service: DocumentServiceDep,
    settings: SettingsDep,
    limit: int = Query(50, ge=1, le=200, description="Max rows to return."),
    offset: int = Query(0, ge=0, description="Rows to skip (for paging)."),
    status_filter: DocumentStatus | None = Query(
        None, alias="status", description="Only return documents in this status."
    ),
) -> DocumentListResponse:
    """List documents (paginated, newest first)."""
    documents, total = await service.list_documents(
        limit=limit, offset=offset, status=status_filter
    )
    return DocumentListResponse(
        items=[DocumentListItem.from_document(d, settings.api_prefix) for d in documents],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentStatusResponse,
    response_model_exclude_none=True,
    summary="Get document status",
    description=(
        "Report a document's OCR job state. `queued`/`processing` responses "
        "carry `progress`; `completed` adds download `links`; `failed` carries "
        "the `error` message."
    ),
    responses={status.HTTP_404_NOT_FOUND: _NOT_FOUND},
)
async def get_document_status(
    document_id: UUID,
    service: DocumentServiceDep,
    settings: SettingsDep,
) -> DocumentStatusResponse:
    """Return the state-appropriate status view for a document."""
    document = await service.get_document(document_id)
    return DocumentStatusResponse.from_document(document, settings.api_prefix)


@router.get(
    "/{document_id}/pdf",
    summary="Download the source PDF",
    description="Stream back the originally uploaded PDF for this document.",
    response_class=StreamingResponse,
    responses={
        status.HTTP_200_OK: {
            "content": {"application/pdf": {}},
            "description": "The source PDF, streamed.",
        },
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
    },
)
async def download_pdf(
    document_id: UUID,
    service: DocumentServiceDep,
) -> StreamingResponse:
    """Stream the stored PDF (never buffered fully in memory)."""
    download = await service.get_pdf_download(document_id)
    return StreamingResponse(
        download.stream,
        media_type=download.media_type,
        headers={"Content-Disposition": _content_disposition(download.filename)},
    )


@router.get(
    "/{document_id}/markdown",
    summary="Download the generated Markdown",
    description=(
        "Stream back the transcribed Markdown. Returns 409 if OCR has not "
        "completed yet (the document is still queued/processing or failed)."
    ),
    response_class=StreamingResponse,
    responses={
        status.HTTP_200_OK: {
            "content": {"text/markdown": {}},
            "description": "The generated Markdown, streamed.",
        },
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
        status.HTTP_409_CONFLICT: _NOT_READY,
    },
)
async def download_markdown(
    document_id: UUID,
    service: DocumentServiceDep,
) -> StreamingResponse:
    """Stream the generated Markdown once it exists."""
    download = await service.get_markdown_download(document_id)
    return StreamingResponse(
        download.stream,
        media_type=download.media_type,
        headers={"Content-Disposition": _content_disposition(download.filename)},
    )


@router.put(
    "/{document_id}/markdown",
    response_model=MarkdownUpdateResponse,
    summary="Edit the generated Markdown",
    description=(
        "Replace a document's transcribed Markdown with edited content. The "
        "stored `.md` file is overwritten in place. Only documents whose OCR "
        "has completed can be edited; otherwise 409 is returned. Responds with "
        "the persisted (normalized) Markdown and the download links."
    ),
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND,
        status.HTTP_409_CONFLICT: _NOT_READY,
    },
)
async def edit_markdown(
    document_id: UUID,
    payload: MarkdownUpdateRequest,
    service: DocumentServiceDep,
    settings: SettingsDep,
) -> MarkdownUpdateResponse:
    """Overwrite the stored Markdown and return exactly what was persisted."""
    document, content = await service.update_markdown(document_id, payload.content)
    base = f"{settings.api_prefix}/documents/{document.id}"
    return MarkdownUpdateResponse(
        id=document.id,
        status=document.status,
        message="Markdown updated.",
        content=content,
        links=DocumentLinks(pdf=f"{base}/pdf", markdown=f"{base}/markdown"),
    )


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document",
    description=(
        "Delete a single document by id, removing its DB record and both stored "
        "files (source PDF and generated Markdown). An in-flight OCR run for it "
        "is cancelled."
    ),
    responses={status.HTTP_404_NOT_FOUND: _NOT_FOUND},
)
async def delete_document(
    document_id: UUID,
    service: DocumentServiceDep,
) -> DocumentDeleteResponse:
    """Delete one document and all of its files."""
    await service.delete_document(document_id)
    return DocumentDeleteResponse(
        id=document_id, deleted=True, message="Document deleted."
    )
