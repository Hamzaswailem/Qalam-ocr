"""Alembic migration environment.

Wired into the application so migrations share one source of truth with the app:

  * The target schema is ``qalam.database.models.Base.metadata`` — the same models
    the ORM uses — so ``alembic revision --autogenerate`` diffs against them.
  * The database URL comes from ``qalam.core.config.Settings`` (honoring the
    ``QALAM_DATABASE_URL`` env override), not from ``alembic.ini`` — so migrations
    always target the same local SQLite file the app does.

SQLite batch mode (``render_as_batch=True``) is enabled because SQLite cannot
``ALTER`` most columns in place; batch mode rewrites the table so future
migrations (add/drop/alter column) work on SQLite.
"""
from __future__ import annotations

import asyncio
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context

from qalam.core.config import get_settings
from qalam.database.models import Base

# Alembic Config object (values from alembic.ini).
config = context.config

# Point Alembic at the app's configured database, replacing the ini placeholder.
# A URL set programmatically (init_db, tests) is kept as given.
_ini_url = config.get_main_option("sqlalchemy.url") or ""
if not _ini_url or _ini_url.startswith("driver://"):
    config.set_main_option("sqlalchemy.url", get_settings().database_url)

# Configure logging from alembic.ini for the standalone CLI, but NOT when the
# app runs migrations in-process (init_db sets configure_logging=False): there,
# fileConfig would tear down the app's own logging (handler, level, and it
# disables existing loggers), silencing the service's request-flow logs.
if config.config_file_name is not None and config.attributes.get(
    "configure_logging", True
):
    fileConfig(config.config_file_name)

# Target schema for autogenerate.
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emit SQL without a DBAPI)."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Configure the migration context on a live connection and run migrations."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=True,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create an async Engine and run migrations against a live connection."""
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
