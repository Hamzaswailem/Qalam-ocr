"""The real client against the real app (stub OCR), so the two can't drift apart."""
from __future__ import annotations

import uuid

import pytest

from qalam_client import DocumentNotFound, NotReady, QalamClient, UnsupportedFile
from tests.conftest import StubOcrService


@pytest.fixture
def qalam(client):
    """A QalamClient that talks to the in-process app through the TestClient."""
    return QalamClient("http://testserver", http_client=client)


def test_full_lifecycle_through_the_client(qalam, pdf_bytes):
    assert qalam.health() is True

    doc = qalam.upload(pdf_bytes, filename="كتاب.pdf", model="other-model")
    assert doc.status == "queued" and doc.filename == "كتاب.pdf" and doc.model == "other-model"

    done = qalam.wait(doc.id, poll_interval=0.05, timeout=10)
    assert done.is_completed and done.progress == 100 and done.model == "other-model"

    assert qalam.download_markdown(doc.id).strip() == StubOcrService.MARKDOWN.strip()
    assert qalam.download_pdf(doc.id) == pdf_bytes

    page = qalam.list(status="completed")
    assert doc.id in {d.id for d in page.items} and page.total >= 1

    edited = "# مُراجَع\n\nنصٌّ مصحح."
    assert qalam.update_markdown(doc.id, edited).strip() == edited
    assert qalam.download_markdown(doc.id).strip() == edited

    qalam.delete(doc.id)
    with pytest.raises(DocumentNotFound):
        qalam.get(doc.id)


def test_transcribe_in_one_call(qalam, pdf_bytes):
    markdown = qalam.transcribe(pdf_bytes, filename="a.pdf", poll_interval=0.05, timeout=10,
                                delete_after=True)
    assert "مرحبا بالعالم" in markdown
    assert qalam.list().total == 0


def test_errors_map_to_client_exceptions(qalam, client, pdf_bytes, monkeypatch):
    with pytest.raises(DocumentNotFound):
        qalam.get(str(uuid.uuid4()))
    with pytest.raises(UnsupportedFile):
        qalam.upload(b"hello", filename="notes.txt")

    # Hold the job in `queued` so the Markdown isn't ready yet.
    worker = client.app.state.ocr_worker

    async def hold(document_id):
        return None

    monkeypatch.setattr(worker, "enqueue", hold)
    doc = qalam.upload(pdf_bytes, filename="b.pdf")
    with pytest.raises(NotReady):
        qalam.download_markdown(doc.id)
