"""End-to-end API tests driven through the real app + background worker.

OCR is stubbed (see `conftest.StubOcrService`) so these run offline and fast,
but every other layer — routing, DI, the async worker, storage, the repository,
and the exception handlers — is the real thing.
"""
from __future__ import annotations

import time

from tests.conftest import StubOcrService

_DOCS = "/api/v1/documents"


def _upload(client, pdf_bytes, filename="book.pdf", content_type="application/pdf"):
    """POST a file to the upload endpoint and return the raw response."""
    return client.post(_DOCS, files={"file": (filename, pdf_bytes, content_type)})


def _wait_for(client, doc_id, status, timeout=10.0):
    """Poll the status endpoint until `status` is reached (or time out)."""
    deadline = time.time() + timeout
    body = {}
    while time.time() < deadline:
        body = client.get(f"{_DOCS}/{doc_id}").json()
        if body["status"] == status:
            return body
        time.sleep(0.05)
    raise AssertionError(f"document never reached {status!r}; last was {body}")


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_documents_are_accessible_without_an_authorization_header(client):
    r = client.get(_DOCS)
    assert r.status_code == 200


def test_upload_openapi_declares_a_binary_file_input(client):
    spec = client.get("/openapi.json").json()
    body_schema = spec["paths"][_DOCS]["post"]["requestBody"]["content"][
        "multipart/form-data"
    ]["schema"]
    schema_name = body_schema["$ref"].rsplit("/", maxsplit=1)[-1]
    file_schema = spec["components"]["schemas"][schema_name]["properties"]["file"]

    assert file_schema["type"] == "string"
    assert file_schema["format"] == "binary"


def test_upload_returns_201_with_metadata(client, pdf_bytes):
    r = _upload(client, pdf_bytes)
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "queued"
    assert body["metadata"]["filename"] == "book.pdf"
    assert body["metadata"]["size"] == len(pdf_bytes)
    assert "uploaded_at" in body["metadata"]
    assert len(body["id"]) == 36  # UUID string
    # The stub OCR service supplies the provider and default model.
    assert body["provider"] == "stub"
    assert body["model"] == "stub-model"


def test_upload_records_requested_model(client, pdf_bytes):
    """The optional `model` form field overrides the default for that upload."""
    r = client.post(
        _DOCS,
        files={"file": ("book.pdf", pdf_bytes, "application/pdf")},
        data={"model": "qwen/qwen3-vl-8b-instruct"},
    )
    assert r.status_code == 201
    assert r.json()["model"] == "qwen/qwen3-vl-8b-instruct"


def test_upload_ignores_unknown_form_fields(client, pdf_bytes):
    """Form fields that aren't bound params are ignored."""
    r = client.post(
        _DOCS,
        files={"file": ("book.pdf", pdf_bytes, "application/pdf")},
        data={"author_name": "Ibn Kathir", "year": "1300"},
    )
    assert r.status_code == 201
    assert "author_name" not in r.json()


def test_full_lifecycle_to_completed(client, pdf_bytes):
    doc_id = _upload(client, pdf_bytes).json()["id"]
    body = _wait_for(client, doc_id, "completed")

    assert body["progress"] == 100
    assert body["links"] == {
        "pdf": f"{_DOCS}/{doc_id}/pdf",
        "markdown": f"{_DOCS}/{doc_id}/markdown",
    }
    assert "error" not in body

    # Markdown download returns the stubbed transcription.
    md = client.get(f"{_DOCS}/{doc_id}/markdown")
    assert md.status_code == 200
    assert md.headers["content-type"].startswith("text/markdown")
    assert StubOcrService.MARKDOWN.split("\n")[0] in md.text

    # PDF download streams back the exact uploaded bytes.
    pdf = client.get(f"{_DOCS}/{doc_id}/pdf")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content == pdf_bytes


def test_markdown_before_ready_returns_409(client, pdf_bytes):
    doc_id = _upload(client, pdf_bytes).json()["id"]
    r = client.get(f"{_DOCS}/{doc_id}/markdown")
    if r.status_code == 409:
        assert r.json()["detail"]["code"] == "RESULT_NOT_READY"
    else:
        # Raced to completion — then it must be a valid markdown response.
        assert r.status_code == 200


def test_unknown_document_returns_404_envelope(client):
    r = client.get(f"{_DOCS}/00000000-0000-4000-8000-000000000000")
    assert r.status_code == 404
    assert r.json() == {
        "detail": {"code": "DOCUMENT_NOT_FOUND", "message": "Document does not exist."}
    }


def test_malformed_uuid_returns_422_envelope(client):
    """A non-UUID path id is rejected by format validation before any lookup."""
    r = client.get(f"{_DOCS}/not-a-uuid")
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "VALIDATION_ERROR"


def test_non_pdf_upload_returns_400_envelope(client):
    r = _upload(client, b"\x89PNG\r\n", filename="pic.png", content_type="image/png")
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "UNSUPPORTED_FILE_TYPE"


def test_missing_file_field_returns_422_envelope(client):
    r = client.post(_DOCS)
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "VALIDATION_ERROR"


def test_list_empty_initially(client):
    r = client.get(_DOCS)
    assert r.status_code == 200
    body = r.json()
    assert body["items"] == []
    assert body["total"] == 0
    assert body["limit"] == 50 and body["offset"] == 0


def test_list_returns_uploaded_documents(client, pdf_bytes):
    # Upload two documents.
    id1 = _upload(client, pdf_bytes, filename="one.pdf").json()["id"]
    id2 = _upload(client, pdf_bytes, filename="two.pdf").json()["id"]

    body = client.get(_DOCS).json()
    assert body["total"] == 2
    ids = {row["id"] for row in body["items"]}
    assert ids == {id1, id2}

    row = next(r for r in body["items"] if r["id"] == id1)
    # Fields the dashboard/content table needs are present.
    assert row["filename"] == "one.pdf"
    assert row["size"] == len(pdf_bytes)
    assert "status" in row and "progress" in row
    assert "created_at" in row and "updated_at" in row
    assert "page_count" in row and "provider" in row and "model" in row


def test_list_pagination(client, pdf_bytes):
    for i in range(3):
        _upload(client, pdf_bytes, filename=f"f{i}.pdf")
    page = client.get(f"{_DOCS}?limit=2&offset=0").json()
    assert page["limit"] == 2 and page["offset"] == 0
    assert len(page["items"]) == 2
    assert page["total"] >= 3


def test_list_status_filter(client, pdf_bytes):
    doc_id = _upload(client, pdf_bytes).json()["id"]
    _wait_for(client, doc_id, "completed")
    body = client.get(f"{_DOCS}?status=completed").json()
    assert all(row["status"] == "completed" for row in body["items"])
    # A completed row exposes download links.
    row = next(r for r in body["items"] if r["id"] == doc_id)
    assert row["links"]["markdown"].endswith(f"/{doc_id}/markdown")


def test_list_rejects_bad_pagination(client):
    assert client.get(f"{_DOCS}?limit=0").status_code == 422
    assert client.get(f"{_DOCS}?limit=999").status_code == 422
    assert client.get(f"{_DOCS}?offset=-1").status_code == 422


def test_cors_headers_present(client):
    r = client.get(_DOCS, headers={"Origin": "https://dashboard.example.test"})
    assert r.headers.get("access-control-allow-origin") in {
        "*",
        "https://dashboard.example.test",
    }


def test_openapi_documents_all_endpoints(client):
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    assert set(paths) >= {
        "/health",
        _DOCS,
        f"{_DOCS}/{{document_id}}",
        f"{_DOCS}/{{document_id}}/pdf",
        f"{_DOCS}/{{document_id}}/markdown",
    }
    assert "201" in paths[_DOCS]["post"]["responses"]
    assert "400" in paths[_DOCS]["post"]["responses"]
    assert "put" in paths[f"{_DOCS}/{{document_id}}/markdown"]
    assert "delete" in paths[f"{_DOCS}/{{document_id}}"]
    # Only the OCR core is exposed: no metadata, chunk, summary or approval routes.
    assert not [p for p in paths if any(
        word in p for word in ("metadata", "chunk", "summary", "approval", "ingest", "ocr-models")
    )]


# --- Markdown editing --------------------------------------------------------


def test_edit_markdown_overwrites_and_returns_content(client, pdf_bytes):
    doc_id = _upload(client, pdf_bytes).json()["id"]
    _wait_for(client, doc_id, "completed")

    new_md = "# محرَّر\n\nنص جديد بعد التدقيق."
    r = client.put(f"{_DOCS}/{doc_id}/markdown", json={"content": new_md})
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == doc_id
    assert body["status"] == "completed"
    assert body["content"].strip() == new_md.strip()
    assert body["links"]["markdown"].endswith(f"/{doc_id}/markdown")

    # The download now streams back the edited content (overwritten in place).
    md = client.get(f"{_DOCS}/{doc_id}/markdown")
    assert md.status_code == 200
    assert "نص جديد بعد التدقيق." in md.text
    # The original stubbed text is gone — no duplicate file.
    assert "Stubbed OCR" not in md.text


def test_edit_markdown_before_completed_returns_409(client, pdf_bytes):
    doc_id = _upload(client, pdf_bytes).json()["id"]
    # Immediately (before OCR finishes) editing may 409; if it raced to
    # completion, the edit succeeds instead.
    r = client.put(f"{_DOCS}/{doc_id}/markdown", json={"content": "x"})
    assert r.status_code in (200, 409)
    if r.status_code == 409:
        assert r.json()["detail"]["code"] == "RESULT_NOT_READY"


def test_edit_markdown_unknown_document_returns_404(client):
    r = client.put(
        f"{_DOCS}/00000000-0000-4000-8000-000000000000/markdown",
        json={"content": "x"},
    )
    assert r.status_code == 404
    assert r.json()["detail"]["code"] == "DOCUMENT_NOT_FOUND"


def test_edit_markdown_empty_content_rejected(client, pdf_bytes):
    doc_id = _upload(client, pdf_bytes).json()["id"]
    _wait_for(client, doc_id, "completed")
    r = client.put(f"{_DOCS}/{doc_id}/markdown", json={"content": ""})
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "VALIDATION_ERROR"


# --- Deletion ----------------------------------------------------------------


def test_delete_single_document_removes_record_and_files(client, pdf_bytes):
    doc_id = _upload(client, pdf_bytes).json()["id"]
    _wait_for(client, doc_id, "completed")

    r = client.delete(f"{_DOCS}/{doc_id}")
    assert r.status_code == 200
    assert r.json() == {"id": doc_id, "deleted": True, "message": "Document deleted."}

    # It is gone: status 404, and its files no longer download.
    assert client.get(f"{_DOCS}/{doc_id}").status_code == 404
    assert client.get(f"{_DOCS}/{doc_id}/pdf").status_code == 404


def test_delete_unknown_document_returns_404(client):
    r = client.delete(f"{_DOCS}/00000000-0000-4000-8000-000000000000")
    assert r.status_code == 404
    assert r.json()["detail"]["code"] == "DOCUMENT_NOT_FOUND"


def test_delete_while_processing_cancels_and_advances_queue(client, pdf_bytes, monkeypatch):
    """Deleting a `processing` document must stop OCR and not orphan a file.

    Swaps the worker's OCR instance's `transcribe_pdf` (already a `StubOcrService`
    from the `client` fixture) with one that blocks until it observes
    cancellation, so the delete-while-processing race is deterministic instead
    of relying on timing against the (instant) default stub.
    """
    import threading
    import time as time_module

    import qalam.main as main
    from qalam.core.config import get_settings
    from qalam.core.exceptions import OcrCancelledError

    started = threading.Event()
    cancelled_seen = threading.Event()

    def blocking_transcribe(pdf_path, *, pages=None, progress_cb=None, metrics=None,
                             is_cancelled=None):
        started.set()
        deadline = time_module.time() + 5.0
        while time_module.time() < deadline:
            if is_cancelled is not None and is_cancelled():
                cancelled_seen.set()
                raise OcrCancelledError("cancelled for test")
            time_module.sleep(0.02)
        raise AssertionError("cancellation was never observed by the OCR thread")

    worker = main.app.state.ocr_worker
    monkeypatch.setattr(worker._ocr, "transcribe_pdf", blocking_transcribe)

    doc_id = _upload(client, pdf_bytes).json()["id"]
    assert started.wait(timeout=5.0), "OCR never started"
    assert client.get(f"{_DOCS}/{doc_id}").json()["status"] == "processing"

    r = client.delete(f"{_DOCS}/{doc_id}")
    assert r.status_code == 200

    assert cancelled_seen.wait(timeout=5.0), "cancellation was never observed"
    assert client.get(f"{_DOCS}/{doc_id}").status_code == 404

    markdown_path = get_settings().markdown_dir / f"{doc_id}.md"
    assert not markdown_path.exists(), "cancelled OCR must not persist an orphaned markdown file"

    # The worker loop must still be alive and move straight on to the next job.
    monkeypatch.setattr(worker._ocr, "transcribe_pdf", StubOcrService().transcribe_pdf)
    doc_id2 = _upload(client, pdf_bytes).json()["id"]
    _wait_for(client, doc_id2, "completed")


# --- List metadata (upload time, processing time, cost, model) ---------------


def test_list_exposes_completion_metadata(client, pdf_bytes):
    doc_id = _upload(client, pdf_bytes).json()["id"]
    _wait_for(client, doc_id, "completed")

    row = next(r for r in client.get(_DOCS).json()["items"] if r["id"] == doc_id)
    # Upload date/time is present.
    assert "created_at" in row
    # Processing time is stored at completion (a real, non-negative number).
    assert isinstance(row["processing_time"], (int, float))
    assert row["processing_time"] >= 0
    # Provider/model that produced the transcription are recorded.
    assert row["provider"] == "stub"
    assert row["model"] == "stub-model"
    # Cost is present in the payload; the stub reports none, so it is null.
    assert "cost" in row and row["cost"] is None
    # page_count is populated once OCR completes (reused from the stub's
    # reported total, not recalculated).
    assert isinstance(row["page_count"], int)
    assert row["page_count"] >= 0
