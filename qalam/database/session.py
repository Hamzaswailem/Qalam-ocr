"""Async database engine and session management.

Uses SQLAlchemy 2.x async API over a local SQLite file (via aiosqlite). A
FastAPI dependency (`get_db_session`) yields a request-scoped session; the
background worker uses `session_scope()` for its own transactions.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from qalam.core.config import get_settings
from qalam.core.logging import get_logger

logger = get_logger(__name__)

_settings = get_settings()

# `check_same_thread` is a SQLite/aiosqlite concern; the async driver manages
# its own connection thread, so we leave the default. Pool pre-ping keeps
# long-lived connections healthy for an unattended overnight batch.
engine: AsyncEngine = create_async_engine(
    _settings.database_url,
    echo=False,
    pool_pre_ping=True,
)

AsyncSessionFactory: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    expire_on_commit=False,
    autoflush=False,
)


async def init_db() -> None:
    """Bring the database schema up to date by running Alembic migrations.

    Alembic is the single source of truth for the schema. On startup we upgrade
    to ``head`` so a fresh install self-provisions and an existing install picks
    up any new migrations — the app stays zero-config to launch. Alembic's
    ``command.upgrade`` is synchronous (it manages its own event loop inside
    ``env.py``), so we run it in a worker thread to avoid blocking ours.
    """
    await asyncio.to_thread(_upgrade_to_head)
    logger.info("Database ready at %s", _settings.database_url)


def _upgrade_to_head() -> None:
    """Run ``alembic upgrade head`` against the configured database (blocking)."""
    from alembic import command
    from alembic.config import Config

    from qalam.core.config import BASE_DIR

    cfg = Config(str(BASE_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BASE_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", _settings.database_url)
    # Don't let Alembic's env.py reconfigure logging in-process: fileConfig()
    # would tear down the app's stdout handler, reset the root level, and
    # disable every app.* logger (disable_existing_loggers defaults to True),
    # silencing all request-flow logging after startup. env.py honors this flag;
    # the standalone `alembic` CLI leaves it unset and still configures logging.
    cfg.attributes["configure_logging"] = False
    command.upgrade(cfg, "head")


async def dispose_db() -> None:
    """Dispose of the engine's connection pool on shutdown."""
    await engine.dispose()
    logger.info("Database connection pool disposed")


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding a request-scoped async session."""
    async with AsyncSessionFactory() as session:
        yield session


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Standalone async session context (for the worker and CLI paths)."""
    async with AsyncSessionFactory() as session:
        yield session
