"""Shared pytest fixtures.

Isolation strategy:

  * **Before importing anything from `qalam`**, redirect the app's storage tree and
    database at a throwaway temp directory via `QALAM_`-prefixed env vars. The
    settings object and the module-level async engine are built at import time
    from these, so they must be set first — hence the top-of-module placement
    and the lazy, inside-fixture imports of `qalam`.
  * OCR never touches Ollama in tests: a `StubOcrService` returns deterministic
    Markdown, so the *real* worker/storage/repository/API layers are exercised
    end to end, offline and fast.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

# --- Redirect app storage + DB to a temp dir BEFORE app is imported ---------
_TMP = Path(tempfile.mkdtemp(prefix="qalam-tests-"))
(_TMP / "storage").mkdir(parents=True, exist_ok=True)
os.environ["QALAM_STORAGE_DIR"] = str(_TMP / "storage")
os.environ["QALAM_DATABASE_URL"] = f"sqlite+aiosqlite:///{_TMP / 'storage' / 'test.db'}"
os.environ["QALAM_LOG_LEVEL"] = "WARNING"
os.environ["QALAM_CORS_ORIGINS"] = '["https://dashboard.example.test"]'

# A shell that exports the local/API switch must not change test behaviour.
for _name in ("QALAM_LOCAL", "QALAM_LOCAL_SERVER", "QALAM_LOCAL_URL", "QALAM_LOCAL_MODEL"):
    os.environ.pop(_name, None)

# Nothing may leak in from a developer's or the server's .env either (e.g. an
# OPENROUTER_MODEL override would break test_vision's default-model assertion): tests read only the
# environment set above and each test's explicit Settings(...) arguments. Importing the config
# module builds no settings object (get_settings is lazy), so this runs before any is created.
from qalam.core.config import Settings as _Settings  # noqa: E402

_Settings.model_config["env_file"] = None

import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine  # noqa: E402


class StubOcrService:
    """Drop-in for :class:`qalam.services.ocr_service.OcrService` — no Ollama.

    Matches the real signature so the worker's ``transcribe_pdf(path,
    progress_cb=...)`` call works unchanged, reports one page of progress, and
    returns fixed Markdown the tests can assert on.
    """

    MARKDOWN = "# Stubbed OCR\n\nمرحبا بالعالم"

    # Mirror the real OcrService accessors the worker reads to record which
    # backend produced a document (see OcrWorker._process).
    provider_name = "stub"
    model_name = "stub-model"

    def __init__(self, settings=None) -> None:
        self._settings = settings

    def transcribe_pdf(
        self, pdf_path, *, pages=None, progress_cb=None, metrics=None, is_cancelled=None,
        model=None,
    ) -> str:
        """Report one page of progress and return the fixed Markdown."""
        if progress_cb is not None:
            progress_cb(1, 1)
        return self.MARKDOWN

    def transcribe_image(self, image_path, *, metrics=None) -> str:
        """Return the fixed Markdown (mirrors the real service's image path)."""
        return self.MARKDOWN


@pytest.fixture
def pdf_bytes() -> bytes:
    """Bytes of a minimal, valid single-page PDF (passes the `%PDF` magic check)."""
    import fitz

    doc = fitz.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def settings(tmp_path):
    """A Settings instance whose storage tree is an isolated temp dir."""
    from qalam.core.config import Settings

    return Settings(storage_dir=tmp_path)


@pytest_asyncio.fixture
async def db_session(tmp_path):
    """An `AsyncSession` bound to a fresh temp SQLite DB with the schema created.

    Uses `Base.metadata.create_all` directly (not Alembic) so pure persistence
    tests stay fast and independent of the migration machinery.
    """
    from qalam.database.models import Base

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'unit.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with factory() as session:
        yield session
    await engine.dispose()


def _clear_documents_table() -> None:
    """Truncate the documents table so each API test starts from empty.

    All `client` tests share one session-wide app engine/DB; a plain synchronous
    sqlite connection avoids cross-event-loop issues with the async engine.
    """
    import sqlite3

    from qalam.core.config import get_settings

    path = get_settings().database_url.split(":///", 1)[-1]
    try:
        con = sqlite3.connect(path, timeout=5)
        con.execute("DELETE FROM documents")
        con.commit()
        con.close()
    except sqlite3.OperationalError:
        pass  # table not created yet — nothing to clear


@pytest.fixture
def client(monkeypatch):
    """A `TestClient` running the real app with OCR stubbed.

    Entering the context manager triggers the app lifespan (Alembic upgrade on
    the temp DB + the background worker), so uploads flow through the genuine
    async worker. The shared documents table is cleared on entry so each test is
    isolated.
    """
    import qalam.main as main
    from fastapi.testclient import TestClient

    # The worker is built inside lifespan via `main.OcrService(...)`; swap the
    # symbol so the stub is used instead of the real (Ollama-backed) service.
    monkeypatch.setattr(main, "OcrService", StubOcrService)

    # `get_settings()` is process-wide (`lru_cache`), so a test that mutates a
    # field directly on it (e.g. `worker._settings.openrouter_api_key = key`,
    # not via `monkeypatch.setattr`) would otherwise leak that value into every
    # later test for the rest of the run. Register every field with
    # `monkeypatch` up front so its teardown restores each one regardless of
    # how it was changed.
    from qalam.core.config import get_settings

    settings = get_settings()
    for field_name in type(settings).model_fields:
        monkeypatch.setattr(settings, field_name, getattr(settings, field_name))

    with TestClient(main.app) as test_client:
        _clear_documents_table()
        yield test_client
