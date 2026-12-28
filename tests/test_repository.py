"""Persistence-layer tests for :class:`DocumentRepository`."""
from __future__ import annotations

import uuid

import pytest

from qalam.database.models import DocumentStatus
from qalam.repositories.document_repository import DocumentRepository


async def _make(session, *, document_id=None, **overrides):
    """Create a document (with a real UUID id) and return (repo, document)."""
    repo = DocumentRepository(session)
    kwargs = dict(
        document_id=document_id or uuid.uuid4(),
        filename="book.pdf",
        original_path="/storage/pdf/book.pdf",
        size_bytes=1234,
    )
    kwargs.update(overrides)
    return repo, await repo.create(**kwargs)


async def test_create_starts_queued_with_zero_progress(db_session):
    doc_id = uuid.uuid4()
    _, doc = await _make(db_session, document_id=doc_id)
    assert doc.id == doc_id
    assert doc.status is DocumentStatus.QUEUED
    assert doc.progress == 0
    assert doc.markdown_path is None
    assert doc.created_at is not None and doc.updated_at is not None


async def test_get_returns_none_for_missing(db_session):
    repo = DocumentRepository(db_session)
    assert await repo.get(uuid.uuid4()) is None


async def test_set_processing_resets_progress_and_error(db_session):
    repo, doc = await _make(db_session)
    await repo.set_failed(doc.id, "boom")
    await repo.set_processing(doc.id)
    doc = await repo.get(doc.id)
    assert doc.status is DocumentStatus.PROCESSING
    assert doc.progress == 0
    assert doc.error is None


@pytest.mark.parametrize("value", [0, 50, 100])
async def test_set_progress_stores_value(db_session, value):
    """The repository is a pure setter — it stores exactly what it's given
    (clamping to 0-100 is the worker's responsibility)."""
    repo, doc = await _make(db_session)
    await repo.set_progress(doc.id, value)
    assert (await repo.get(doc.id)).progress == value


async def test_set_completed_records_path_and_full_progress(db_session):
    repo, doc = await _make(db_session)
    await repo.set_completed(doc.id, "/storage/markdown/x.md")
    doc = await repo.get(doc.id)
    assert doc.status is DocumentStatus.COMPLETED
    assert doc.progress == 100
    assert doc.markdown_path == "/storage/markdown/x.md"
    assert doc.error is None


async def test_set_failed_records_error(db_session):
    repo, doc = await _make(db_session)
    await repo.set_failed(doc.id, "model unreachable")
    doc = await repo.get(doc.id)
    assert doc.status is DocumentStatus.FAILED
    assert doc.error == "model unreachable"


async def test_set_completed_records_completion_metrics(db_session):
    repo, doc = await _make(db_session)
    await repo.set_completed(
        doc.id,
        "/storage/markdown/x.md",
        processing_time_seconds=12.5,
        cost=0.0321,
        provider="openrouter",
        model="qwen/qwen3-vl-32b-instruct",
    )
    doc = await repo.get(doc.id)
    assert doc.processing_time_seconds == 12.5
    assert doc.cost == 0.0321
    assert doc.provider == "openrouter"
    assert doc.model == "qwen/qwen3-vl-32b-instruct"


async def test_create_leaves_page_count_null_by_default(db_session):
    _, doc = await _make(db_session)
    assert doc.page_count is None


async def test_set_completed_records_page_count(db_session):
    repo, doc = await _make(db_session)
    await repo.set_completed(doc.id, "/storage/markdown/x.md", page_count=42)
    doc = await repo.get(doc.id)
    assert doc.page_count == 42


async def test_delete_removes_row_and_reports(db_session):
    repo, doc = await _make(db_session)
    assert await repo.delete(doc.id) is True
    assert await repo.get(doc.id) is None
    # Deleting a missing id reports False (idempotent).
    assert await repo.delete(doc.id) is False


async def test_touch_bumps_updated_at(db_session):
    repo, doc = await _make(db_session)
    before = (await repo.get(doc.id)).updated_at
    await repo.touch(doc.id)
    after = (await repo.get(doc.id)).updated_at
    # Normalize tzinfo: the app writes tz-aware UTC but SQLite reads back naive,
    # so compare both as naive UTC (all timestamps are UTC by construction).
    assert after.replace(tzinfo=None) >= before.replace(tzinfo=None)


async def test_list_by_status(db_session):
    repo, a = await _make(db_session)
    _, b = await _make(db_session)
    await repo.set_completed(b.id, "/x.md")
    queued = await repo.list_by_status(DocumentStatus.QUEUED)
    completed = await repo.list_by_status(DocumentStatus.COMPLETED)
    assert [d.id for d in queued] == [a.id]
    assert [d.id for d in completed] == [b.id]


async def test_update_missing_document_is_a_noop(db_session):
    """Updating an unknown id logs and returns without raising."""
    repo = DocumentRepository(db_session)
    await repo.set_progress(uuid.uuid4(), 50)  # must not raise


async def test_list_documents_paginates(db_session):
    repo = DocumentRepository(db_session)
    for i in range(5):
        await repo.create(
            document_id=uuid.uuid4(),
            filename=f"f{i}.pdf",
            original_path=f"/p/{i}.pdf",
            size_bytes=i,
        )
    page1 = await repo.list_documents(limit=2, offset=0)
    page2 = await repo.list_documents(limit=2, offset=2)
    assert len(page1) == 2 and len(page2) == 2
    assert await repo.count() == 5
    # No overlap between pages.
    assert not ({d.id for d in page1} & {d.id for d in page2})


async def test_list_documents_status_filter_and_count(db_session):
    repo, a = await _make(db_session)
    _, b = await _make(db_session)
    await repo.set_completed(b.id, "/b.md")

    completed = await repo.list_documents(limit=10, offset=0, status=DocumentStatus.COMPLETED)
    assert [d.id for d in completed] == [b.id]
    assert await repo.count(status=DocumentStatus.COMPLETED) == 1
    assert await repo.count(status=DocumentStatus.QUEUED) == 1
    assert await repo.count() == 2
