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


# --- local-api-switch: upload preflight, startup log ---------------------------

import asyncio  # noqa: E402
import contextlib  # noqa: E402
import logging  # noqa: E402

import pytest  # noqa: E402

from qalam.core.config import Settings  # noqa: E402
from qalam.services.ocr_service import OcrService  # noqa: E402
from tests.conftest import _clear_documents_table  # noqa: E402
from tests.test_vision_mode import FakeNet  # noqa: E402

_VL = {"type": "llm", "key": "qwen-vl", "loaded_instances": [{}], "capabilities": {"vision": True}}
_EMBED = {"type": "embedding", "key": "embed-x", "loaded_instances": [{}]}


@contextlib.contextmanager
def _real_service_client(monkeypatch, tmp_path, **ocr_settings):
    """The real app with a real `OcrService` built from `ocr_settings` (HTTP faked by caller)."""
    import qalam.main as main
    from fastapi.testclient import TestClient

    from qalam.core.config import get_settings

    ocr_settings.setdefault("storage_dir", tmp_path)
    ocr_settings.setdefault("retry_base_delay", 0.0)
    service = OcrService(Settings(**ocr_settings))
    monkeypatch.setattr(main, "OcrService", lambda *a, **k: service)
    app_settings = get_settings()
    for field_name in type(app_settings).model_fields:
        monkeypatch.setattr(app_settings, field_name, getattr(app_settings, field_name))
    with TestClient(main.app) as test_client:
        _clear_documents_table()
        yield test_client, service


def _stored_pdfs() -> list:
    from qalam.core.config import get_settings

    return list(get_settings().pdf_dir.glob("*"))


def test_upload_503_when_switch_off_and_no_key(monkeypatch, tmp_path, pdf_bytes):
    """Scenario 4: QALAM_LOCAL=off and no API key -> 503 with the envelope, nothing stored."""
    net = FakeNet(monkeypatch)
    with _real_service_client(monkeypatch, tmp_path, local="off", openrouter_api_key="") as (c, _):
        before = len(_stored_pdfs())
        r = _upload(c, pdf_bytes)
        assert r.status_code == 503
        detail = r.json()["detail"]
        assert detail["code"] == "VISION_NOT_CONFIGURED"
        assert "OPENROUTER_API_KEY" in detail["message"]
        assert "QALAM_LOCAL=on" in detail["message"]
        assert len(_stored_pdfs()) == before
        assert c.get(_DOCS).json()["total"] == 0
    assert net.urls == []


def test_legacy_upload_missing_key_201_then_failed(monkeypatch, tmp_path, pdf_bytes):
    """BR-6a: without QALAM_LOCAL the upload is accepted; the document fails later."""
    FakeNet(monkeypatch)
    with _real_service_client(
        monkeypatch, tmp_path, vision_provider="openrouter", openrouter_api_key=""
    ) as (c, _):
        r = _upload(c, pdf_bytes)
        assert r.status_code == 201
        body = _wait_for(c, r.json()["id"], "failed")
        assert "OPENROUTER_API_KEY is not set" in body["error"]


def test_legacy_upload_makes_no_probe(monkeypatch, tmp_path, pdf_bytes):
    net = FakeNet(monkeypatch)
    with _real_service_client(monkeypatch, tmp_path, vision_provider="ollama") as (c, _):
        probes_after_startup = len(net.urls)
        r = _upload(c, pdf_bytes)
        assert r.status_code == 201
        uploaded_probes = [u for _, u in net.urls[probes_after_startup:] if u.endswith("/api/version")]
        assert uploaded_probes == []


def test_switch_set_local_upload_probes_once_per_upload(monkeypatch, tmp_path, pdf_bytes):
    net = FakeNet(monkeypatch)
    with _real_service_client(monkeypatch, tmp_path, local="on") as (c, _):
        startup = len(net.urls)
        assert _upload(c, pdf_bytes).status_code == 201
        first = [u for _, u in net.urls[startup:] if u.endswith("/api/version")]
        assert len(first) == 1
        assert _upload(c, pdf_bytes).status_code == 201
        assert len([u for _, u in net.urls[startup:] if u.endswith("/api/version")]) == 2


def test_api_mode_upload_makes_no_network_call(monkeypatch, tmp_path, pdf_bytes):
    net = FakeNet(monkeypatch)
    with _real_service_client(monkeypatch, tmp_path, local="off", openrouter_api_key="k") as (c, _):
        assert _upload(c, pdf_bytes).status_code == 201
        assert [u for _, u in net.urls if "/api/version" in u or "/api/v1/models" in u] == []


def test_lmstudio_upload_records_detected_provider_and_model(monkeypatch, tmp_path, pdf_bytes):
    FakeNet(monkeypatch, lm_models=[_VL, _EMBED])
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="lmstudio") as (c, _):
        r = _upload(c, pdf_bytes)
        assert r.status_code == 201
        assert (r.json()["provider"], r.json()["model"]) == ("lmstudio", "qwen-vl")
        assert c.get(f"{_DOCS}/{r.json()['id']}").json()["provider"] == "lmstudio"


def test_two_uploads_record_their_own_detected_model(monkeypatch, tmp_path, pdf_bytes):
    net = FakeNet(monkeypatch, lm_models=[_VL])
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="lmstudio") as (c, _):
        first = _upload(c, pdf_bytes).json()
        other = dict(_VL, key="other-vl")
        net.lm_models = [other]
        second = _upload(c, pdf_bytes).json()
        assert first["model"] == "qwen-vl" and second["model"] == "other-vl"


def test_blank_model_upload_is_treated_as_unset(monkeypatch, tmp_path, pdf_bytes):
    FakeNet(monkeypatch, lm_models=[_VL])
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="lmstudio") as (c, _):
        r = c.post(
            _DOCS, files={"file": ("b.pdf", pdf_bytes, "application/pdf")}, data={"model": "   "}
        )
        assert r.status_code == 201 and r.json()["model"] == "qwen-vl"
        r = c.post(
            _DOCS, files={"file": ("b.pdf", pdf_bytes, "application/pdf")}, data={"model": "mine"}
        )
        assert r.status_code == 201 and r.json()["model"] == "mine"


def test_lmstudio_nothing_loaded_503_E7(monkeypatch, tmp_path, pdf_bytes):
    FakeNet(monkeypatch, lm_models=[])
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="lmstudio") as (c, _):
        r = _upload(c, pdf_bytes)
        assert r.status_code == 503
        assert r.json()["detail"]["code"] == "LOCAL_MODEL_UNAVAILABLE"
        assert "no model loaded" in r.json()["detail"]["message"]


def test_lmstudio_only_embedding_503_E10(monkeypatch, tmp_path, pdf_bytes):
    FakeNet(monkeypatch, lm_models=[_EMBED])
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="lmstudio") as (c, _):
        r = _upload(c, pdf_bytes)
        assert r.status_code == 503
        assert r.json()["detail"]["code"] == "LOCAL_MODEL_UNAVAILABLE"
        assert "no vision model loaded" in r.json()["detail"]["message"]


def test_local_server_down_503_E5(monkeypatch, tmp_path, pdf_bytes):
    FakeNet(monkeypatch, refuse=True)
    with _real_service_client(monkeypatch, tmp_path, local="on") as (c, _):
        r = _upload(c, pdf_bytes)
        assert r.status_code == 503
        assert r.json()["detail"]["code"] == "LOCAL_SERVER_UNAVAILABLE"


def test_no_worker_no_preflight(tmp_path):
    """Without a worker nothing is recorded and ensure_ready is never called."""
    from qalam.services.document_service import DocumentService

    class Spy:
        preflight_on_upload = True

        def ensure_ready(self, requested=None):  # pragma: no cover - must not run
            raise AssertionError("preflight ran without a worker")

    service = DocumentService(None, None, Settings(storage_dir=tmp_path), worker=None)
    assert asyncio.run(service._preflight(None)) is None
    assert service._resolve_model("  m ") == (None, "m")


def _startup_lines(caplog, settings_kwargs, tmp_path):
    import qalam.main as main

    service = OcrService(Settings(storage_dir=tmp_path, **settings_kwargs))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="qalam.main"):
        asyncio.run(main._check_vision_backend(service))
    return [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "qalam.main"]


def test_startup_logs_backend_line_per_mode(monkeypatch, tmp_path, caplog):
    FakeNet(monkeypatch, lm_models=[_VL])
    cases = [
        (dict(local="off", openrouter_api_key="sk-secret-9"),
         "Vision backend: mode=api provider=openrouter url=https://openrouter.ai/api/v1 "
         "model=qwen/qwen3-vl-235b-a22b-instruct rate_limit=20/min decided_by=QALAM_LOCAL"),
        (dict(local="on"),
         "Vision backend: mode=local provider=ollama url=http://localhost:11434 "
         "model=qwen2.5vl:7b decided_by=QALAM_LOCAL"),
        (dict(local="on", local_server="lmstudio"),
         "Vision backend: mode=local provider=lmstudio url=http://localhost:1234 "
         "model=qwen-vl (auto-detected) decided_by=QALAM_LOCAL"),
        (dict(vision_provider="ollama"),
         "Vision backend: mode=local provider=ollama url=http://localhost:11434 "
         "model=qwen2.5vl:7b decided_by=VISION_PROVIDER"),
        (dict(vision_provider="openrouter", openrouter_api_key="sk-secret-9"),
         "Vision backend: mode=api provider=openrouter url=https://openrouter.ai/api/v1 "
         "model=qwen/qwen3-vl-235b-a22b-instruct rate_limit=20/min decided_by=VISION_PROVIDER"),
    ]
    for kwargs, expected in cases:
        lines = _startup_lines(caplog, kwargs, tmp_path)
        assert ("INFO", expected) in lines, lines
        assert "sk-secret-9" not in caplog.text


def test_startup_error_line_names_env_var(monkeypatch, tmp_path, caplog):
    net = FakeNet(monkeypatch, lm_models=[])
    cases = [
        (dict(local="off", openrouter_api_key=""), "OPENROUTER_API_KEY", "VISION_NOT_CONFIGURED"),
        (dict(local="maybe"), "QALAM_LOCAL", "VISION_NOT_CONFIGURED"),
        (dict(local="on", local_server="lmstudio"), "QALAM_LOCAL_MODEL", "LOCAL_MODEL_UNAVAILABLE"),
    ]
    for kwargs, var, code in cases:
        lines = _startup_lines(caplog, kwargs, tmp_path)
        errors = [m for lvl, m in lines if lvl == "ERROR"]
        assert len(errors) == 1
        assert errors[0].startswith(f"Vision backend not ready [{code}]: fix {var} in .env: ")
        assert "documents will fail" not in errors[0]  # the switch is written
    net.refuse = True
    lines = _startup_lines(caplog, dict(local="on"), tmp_path)
    errors = [m for lvl, m in lines if lvl == "ERROR"]
    assert "fix QALAM_LOCAL_URL in .env" in errors[0]
    assert ("INFO", "Vision backend: mode=local provider=ollama url=http://localhost:11434 "
            "model=(not detected) decided_by=QALAM_LOCAL") in lines


def test_startup_error_for_legacy_setup_says_uploads_still_accepted(monkeypatch, tmp_path, caplog):
    FakeNet(monkeypatch)
    lines = _startup_lines(
        caplog, dict(vision_provider="openrouter", openrouter_api_key=""), tmp_path
    )
    errors = [m for lvl, m in lines if lvl == "ERROR"]
    assert errors[0].endswith("(uploads are still accepted; documents will fail)")


def test_startup_logs_W2_warning_both_variants(monkeypatch, tmp_path, caplog):
    FakeNet(monkeypatch)
    lines = _startup_lines(
        caplog, dict(vision_provider="ollama", local_server="lmstudio"), tmp_path
    )
    assert ("WARNING", "QALAM_LOCAL_SERVER=lmstudio is ignored because QALAM_LOCAL is not set "
            "(VISION_PROVIDER=ollama selects Ollama). Add QALAM_LOCAL=on to use it.") in lines
    lines = _startup_lines(
        caplog,
        dict(vision_provider="ollama", local_server="lmstudio", local_url="http://gpu:1234"),
        tmp_path,
    )
    warnings = [m for lvl, m in lines if lvl == "WARNING"]
    assert len(warnings) == 1 and warnings[0].startswith(
        "QALAM_LOCAL_URL=http://gpu:1234 is being used for Ollama"
    )


def test_app_starts_with_broken_config(monkeypatch, tmp_path):
    """BR-6b: a bad QALAM_LOCAL does not stop the server."""
    FakeNet(monkeypatch)
    with _real_service_client(monkeypatch, tmp_path, local="maybe") as (c, _):
        assert c.get("/health").json() == {"status": "ok"}
