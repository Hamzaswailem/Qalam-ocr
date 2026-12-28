"""One full document lifecycle through the real app, plus schema-chain checks.

OCR is stubbed (`conftest.StubOcrService`); routing, DI, the background worker,
storage, the repository, Alembic and the error envelope are all real.
"""
from __future__ import annotations

import time
from pathlib import Path

from tests.conftest import StubOcrService

_DOCS = "/api/v1/documents"


def _wait_for(client, doc_id, status, timeout=10.0):
    deadline = time.time() + timeout
    body = {}
    while time.time() < deadline:
        body = client.get(f"{_DOCS}/{doc_id}").json()
        if body["status"] == status:
            return body
        time.sleep(0.05)
    raise AssertionError(f"document never reached {status!r}; last was {body}")


def test_upload_ocr_download_edit_delete(client, pdf_bytes):
    from qalam.core.config import get_settings

    settings = get_settings()

    # Upload -> queued, files stored.
    r = client.post(_DOCS, files={"file": ("كتاب.pdf", pdf_bytes, "application/pdf")})
    assert r.status_code == 201
    doc_id = r.json()["id"]
    pdf_path = settings.pdf_dir / f"{doc_id}.pdf"
    md_path = settings.markdown_dir / f"{doc_id}.md"
    assert pdf_path.is_file()

    # Background worker -> completed, with metrics recorded.
    status = _wait_for(client, doc_id, "completed")
    assert status["progress"] == 100
    assert status["provider"] == "stub" and status["model"] == "stub-model"
    assert status["filename"] == "كتاب.pdf"

    # Both downloads stream, with an RFC 6266 header for the Arabic filename.
    pdf = client.get(f"{_DOCS}/{doc_id}/pdf")
    assert pdf.status_code == 200 and pdf.content == pdf_bytes
    assert "filename*=UTF-8''" in pdf.headers["content-disposition"]
    md = client.get(f"{_DOCS}/{doc_id}/markdown")
    assert md.status_code == 200
    assert "مرحبا بالعالم" in md.text
    assert md.text.strip() == StubOcrService.MARKDOWN.strip()

    # Edit overwrites the stored Markdown in place.
    edited = "# مُراجَع\n\nنصٌّ بعد التدقيق."
    r = client.put(f"{_DOCS}/{doc_id}/markdown", json={"content": edited})
    assert r.status_code == 200
    assert client.get(f"{_DOCS}/{doc_id}/markdown").text.strip() == edited
    assert sorted(p.name for p in settings.markdown_dir.glob(f"{doc_id}*")) == [md_path.name]

    # Delete removes the row and both files.
    r = client.delete(f"{_DOCS}/{doc_id}")
    assert r.status_code == 200 and r.json()["deleted"] is True
    assert not pdf_path.exists() and not md_path.exists()
    gone = client.get(f"{_DOCS}/{doc_id}")
    assert gone.status_code == 404
    assert gone.json()["detail"]["code"] == "DOCUMENT_NOT_FOUND"


def test_requested_model_reaches_the_ocr_service(client, pdf_bytes, monkeypatch):
    """A per-upload model is passed to transcribe_pdf and recorded on completion."""
    seen: list[str | None] = []
    original = StubOcrService.transcribe_pdf

    def spy(self, pdf_path, **kwargs):
        seen.append(kwargs.get("model"))
        return original(self, pdf_path, **kwargs)

    monkeypatch.setattr(StubOcrService, "transcribe_pdf", spy)

    r = client.post(
        _DOCS,
        files={"file": ("book.pdf", pdf_bytes, "application/pdf")},
        data={"model": "other-model"},
    )
    doc_id = r.json()["id"]
    status = _wait_for(client, doc_id, "completed")
    assert status["model"] == "other-model"
    assert seen == ["other-model"]


def test_non_pdf_is_rejected_and_nothing_is_stored(client):
    from qalam.core.config import get_settings

    before = set(get_settings().pdf_dir.iterdir())
    r = client.post(_DOCS, files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "UNSUPPORTED_FILE_TYPE"
    assert set(get_settings().pdf_dir.iterdir()) == before


def test_alembic_has_exactly_one_head():
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    root = Path(__file__).resolve().parent.parent
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    assert len(ScriptDirectory.from_config(cfg).get_heads()) == 1


def test_migrations_match_the_models(tmp_path):
    """`alembic upgrade head` yields exactly the schema the ORM models describe."""
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.config import Config
    from alembic.migration import MigrationContext
    from sqlalchemy import create_engine

    from qalam.database.models import Base

    root = Path(__file__).resolve().parent.parent
    db = tmp_path / "mig.db"
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite+aiosqlite:///{db}")
    cfg.attributes["configure_logging"] = False
    command.upgrade(cfg, "head")

    engine = create_engine(f"sqlite:///{db}")
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    engine.dispose()
    assert diff == []
