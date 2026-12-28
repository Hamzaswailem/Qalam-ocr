"""Offline tests for the Qalam client against a mocked HTTP transport."""
from __future__ import annotations

import io
import json
import uuid

import httpx
import pytest

from qalam_client import (
    AsyncQalamClient,
    Document,
    DocumentNotFound,
    FileTooLarge,
    NotReady,
    OcrFailed,
    QalamClient,
    QalamConnectionError,
    QalamError,
    UnsupportedFile,
    WaitTimeout,
)

BASE = "http://qalam.test"
DOC_ID = str(uuid.UUID("3fa85f64-5717-4562-b3fc-2c963f66afa6"))
DOCS = f"{BASE}/api/v1/documents"


def _upload_body(model="m1"):
    return {
        "id": DOC_ID,
        "status": "queued",
        "metadata": {"filename": "book.pdf", "size": 10, "uploaded_at": "2026-01-01T00:00:00"},
        "provider": "openrouter",
        "model": model,
    }


def _status(status, **extra):
    body = {"id": DOC_ID, "status": status, "progress": 100 if status == "completed" else 0}
    body.update(extra)
    return body


def _error(status, code, message="boom"):
    return httpx.Response(status, json={"detail": {"code": code, "message": message}})


class Recorder:
    """A MockTransport handler that records requests and replays canned responses."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0)
        return item(request) if callable(item) else item


def _client(handler) -> QalamClient:
    return QalamClient(BASE, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


# --- request shapes -----------------------------------------------------------


def test_health():
    rec = Recorder(httpx.Response(200, json={"status": "ok"}))
    assert _client(rec).health() is True
    assert rec.requests[0].url == f"{BASE}/health"


def test_upload_bytes_sends_multipart_with_model():
    rec = Recorder(httpx.Response(201, json=_upload_body("qwen/x")))
    doc = _client(rec).upload(b"%PDF-1.4 data", filename="كتاب.pdf", model="qwen/x")

    req = rec.requests[0]
    assert req.method == "POST" and str(req.url) == DOCS
    body = req.read()
    assert b'name="model"' in body and b"qwen/x" in body
    assert b'name="file"' in body and b"%PDF-1.4 data" in body
    assert "كتاب.pdf".encode() in body
    assert b"application/pdf" in body
    assert isinstance(doc, Document)
    assert doc.id == DOC_ID and doc.status == "queued" and doc.model == "qwen/x"
    assert doc.filename == "book.pdf" and doc.size == 10


def test_upload_without_model_omits_the_field():
    rec = Recorder(httpx.Response(201, json=_upload_body()))
    _client(rec).upload(b"%PDF-", filename="a.pdf")
    assert b'name="model"' not in rec.requests[0].read()


def test_upload_from_path_and_file_object(tmp_path):
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"%PDF-from-path")
    rec = Recorder(httpx.Response(201, json=_upload_body()), httpx.Response(201, json=_upload_body()))
    client = _client(rec)

    client.upload(path)
    client.upload(io.BytesIO(b"%PDF-from-fileobj"), filename="obj.pdf")

    first, second = (r.read() for r in rec.requests)
    assert b"%PDF-from-path" in first and b'filename="scan.pdf"' in first
    assert b"%PDF-from-fileobj" in second and b'filename="obj.pdf"' in second


def test_upload_bytes_without_filename_gets_a_default():
    rec = Recorder(httpx.Response(201, json=_upload_body()))
    _client(rec).upload(b"%PDF-")
    assert b'filename="document.pdf"' in rec.requests[0].read()


def test_get_and_list():
    rec = Recorder(
        httpx.Response(200, json=_status("processing", progress=40)),
        httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": DOC_ID, "filename": "a.pdf", "status": "completed", "progress": 100,
                        "size": 5, "created_at": "2026-01-01T00:00:00",
                        "updated_at": "2026-01-01T00:01:00", "page_count": 3,
                        "links": {"pdf": "/p", "markdown": "/m"},
                    }
                ],
                "total": 7, "limit": 1, "offset": 2,
            },
        ),
    )
    client = _client(rec)

    doc = client.get(DOC_ID)
    assert doc.status == "processing" and doc.progress == 40 and not doc.is_done

    page = client.list(limit=1, offset=2, status="completed")
    q = rec.requests[1].url.params
    assert q["limit"] == "1" and q["offset"] == "2" and q["status"] == "completed"
    assert page.total == 7 and page.limit == 1 and page.offset == 2
    assert page.items[0].page_count == 3 and page.items[0].is_completed


def test_list_without_status_sends_no_status_param():
    rec = Recorder(httpx.Response(200, json={"items": [], "total": 0, "limit": 50, "offset": 0}))
    _client(rec).list()
    assert "status" not in rec.requests[0].url.params


def test_downloads(tmp_path):
    rec = Recorder(
        httpx.Response(200, text="# نص", headers={"content-type": "text/markdown; charset=utf-8"}),
        httpx.Response(200, content=b"%PDF-bytes"),
        httpx.Response(200, content=b"%PDF-bytes"),
    )
    client = _client(rec)

    assert client.download_markdown(DOC_ID) == "# نص"
    assert client.download_pdf(DOC_ID) == b"%PDF-bytes"
    dest = client.download_pdf(DOC_ID, tmp_path / "out.pdf")
    assert dest == tmp_path / "out.pdf" and dest.read_bytes() == b"%PDF-bytes"
    assert [r.url.path for r in rec.requests] == [
        f"/api/v1/documents/{DOC_ID}/markdown",
        f"/api/v1/documents/{DOC_ID}/pdf",
        f"/api/v1/documents/{DOC_ID}/pdf",
    ]


def test_update_markdown_and_delete():
    rec = Recorder(
        httpx.Response(200, json={"id": DOC_ID, "status": "completed", "message": "ok",
                                  "content": "# جديد", "links": {"pdf": "/p", "markdown": "/m"}}),
        httpx.Response(200, json={"id": DOC_ID, "deleted": True, "message": "Document deleted."}),
    )
    client = _client(rec)

    assert client.update_markdown(DOC_ID, "# جديد") == "# جديد"
    put = rec.requests[0]
    assert put.method == "PUT" and json.loads(put.read()) == {"content": "# جديد"}

    client.delete(DOC_ID)
    assert rec.requests[1].method == "DELETE"
    assert rec.requests[1].url.path == f"/api/v1/documents/{DOC_ID}"


def test_base_url_trailing_slash_is_ignored():
    rec = Recorder(httpx.Response(200, json={"status": "ok"}))
    handler = httpx.MockTransport(rec)
    QalamClient(BASE + "/", http_client=httpx.Client(transport=handler)).health()
    assert str(rec.requests[0].url) == f"{BASE}/health"


def test_default_http_client_is_built_from_base_url_and_closed():
    with QalamClient(BASE, timeout=5) as client:
        assert client._http.timeout.read == 5
    assert client._http.is_closed


# --- errors -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code", "exc"),
    [
        (404, "DOCUMENT_NOT_FOUND", DocumentNotFound),
        (409, "RESULT_NOT_READY", NotReady),
        (400, "UNSUPPORTED_FILE_TYPE", UnsupportedFile),
        (400, "FILE_TOO_LARGE", FileTooLarge),
        (422, "VALIDATION_ERROR", QalamError),
        (500, "INTERNAL_ERROR", QalamError),
    ],
)
def test_error_envelope_maps_to_exceptions(status, code, exc):
    rec = Recorder(_error(status, code, "nope"))
    with pytest.raises(exc) as info:
        _client(rec).get(DOC_ID)
    err = info.value
    assert isinstance(err, QalamError)
    assert err.code == code and err.message == "nope" and err.status == status


def test_non_envelope_error_still_raises_qalam_error():
    rec = Recorder(httpx.Response(502, text="<html>Bad gateway</html>"))
    with pytest.raises(QalamError) as info:
        _client(rec).health()
    assert info.value.status == 502 and info.value.code == "HTTP_ERROR"


def test_connection_failure_raises_connection_error():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(QalamConnectionError):
        _client(refuse).health()


# --- wait / transcribe --------------------------------------------------------


def test_wait_polls_until_completed():
    rec = Recorder(
        httpx.Response(200, json=_status("queued")),
        httpx.Response(200, json=_status("processing", progress=50)),
        httpx.Response(200, json=_status("completed", page_count=2)),
    )
    seen = []
    doc = _client(rec).wait(DOC_ID, poll_interval=0, on_progress=lambda d: seen.append(d.status))
    assert doc.is_completed and doc.page_count == 2
    assert seen == ["queued", "processing", "completed"]
    assert len(rec.requests) == 3


def test_wait_raises_ocr_failed_with_the_server_error():
    rec = Recorder(httpx.Response(200, json=_status("failed", error="OPENROUTER_API_KEY is not set.")))
    with pytest.raises(OcrFailed) as info:
        _client(rec).wait(DOC_ID, poll_interval=0)
    assert "OPENROUTER_API_KEY" in str(info.value)
    assert info.value.document.error == "OPENROUTER_API_KEY is not set."


def test_wait_times_out():
    rec = Recorder(*[httpx.Response(200, json=_status("processing")) for _ in range(1000)])
    with pytest.raises(WaitTimeout) as info:
        _client(rec).wait(DOC_ID, poll_interval=0.01, timeout=0.05)
    assert info.value.document.status == "processing"


def test_transcribe_uploads_waits_and_returns_markdown():
    rec = Recorder(
        httpx.Response(201, json=_upload_body()),
        httpx.Response(200, json=_status("completed")),
        httpx.Response(200, text="# مرحبا"),
    )
    assert _client(rec).transcribe(b"%PDF-", filename="a.pdf", poll_interval=0) == "# مرحبا"
    assert [r.method for r in rec.requests] == ["POST", "GET", "GET"]


def test_transcribe_delete_after_removes_the_document_even_on_failure():
    ok = Recorder(
        httpx.Response(201, json=_upload_body()),
        httpx.Response(200, json=_status("completed")),
        httpx.Response(200, text="# x"),
        httpx.Response(200, json={"id": DOC_ID, "deleted": True, "message": "x"}),
    )
    assert _client(ok).transcribe(b"%PDF-", delete_after=True, poll_interval=0) == "# x"
    assert ok.requests[-1].method == "DELETE"

    failed = Recorder(
        httpx.Response(201, json=_upload_body()),
        httpx.Response(200, json=_status("failed", error="bad")),
        httpx.Response(200, json={"id": DOC_ID, "deleted": True, "message": "x"}),
    )
    with pytest.raises(OcrFailed):
        _client(failed).transcribe(b"%PDF-", delete_after=True, poll_interval=0)
    assert failed.requests[-1].method == "DELETE"


# --- async --------------------------------------------------------------------


async def test_async_client_round_trip():
    rec = Recorder(
        httpx.Response(201, json=_upload_body()),
        httpx.Response(200, json=_status("processing")),
        httpx.Response(200, json=_status("completed")),
        httpx.Response(200, text="# async"),
        _error(404, "DOCUMENT_NOT_FOUND"),
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    async with AsyncQalamClient(BASE, http_client=http) as client:
        assert await client.transcribe(b"%PDF-", filename="a.pdf", model="m", poll_interval=0) == "# async"
        with pytest.raises(DocumentNotFound):
            await client.get(DOC_ID)
    assert b'name="model"' in rec.requests[0].read()


async def test_async_wait_failed_and_timeout():
    rec = Recorder(httpx.Response(200, json=_status("failed", error="e")))
    http = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    async with AsyncQalamClient(BASE, http_client=http) as client:
        with pytest.raises(OcrFailed):
            await client.wait(DOC_ID, poll_interval=0)

    rec = Recorder(*[httpx.Response(200, json=_status("queued")) for _ in range(1000)])
    http = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    async with AsyncQalamClient(BASE, http_client=http) as client:
        with pytest.raises(WaitTimeout):
            await client.wait(DOC_ID, poll_interval=0.01, timeout=0.05)
