"""Structured logging configuration.

Emits single-line, timestamped, level-tagged records to stdout. No `print()`
is used anywhere in the application code — modules obtain a logger via
`get_logger(__name__)`.

The active level is chosen at startup from ``settings.log_level`` (env var
``QALAM_LOG_LEVEL``) and defaults to ``INFO``. Set ``QALAM_LOG_LEVEL=DEBUG`` to
trace the full request flow (route → service → worker → vision provider).
"""
from __future__ import annotations

import logging
import sys

_CONFIGURED = False

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"

# The levels `QALAM_LOG_LEVEL` may name. A value outside this set falls back to
# INFO rather than raising, so a typo never crashes app startup.
_VALID_LEVELS = frozenset(logging._nameToLevel)  # DEBUG/INFO/WARNING/ERROR/CRITICAL/…
_DEFAULT_LEVEL = "INFO"

# Third-party loggers pinned to WARNING regardless of the root level: at DEBUG
# they drown out the application's request-flow logs with library internals.
_NOISY_LOGGERS = (
    "uvicorn.access",   # redundant with our request/response middleware line
    "aiosqlite",        # logs every cursor operation
    "asyncio",          # event-loop selector chatter
    "sqlalchemy.engine",  # echoes every SQL statement
)


def _resolve_level(level: str) -> str:
    """Normalize a configured level name, falling back to INFO if unknown."""
    normalized = (level or "").strip().upper()
    if normalized in _VALID_LEVELS:
        return normalized
    logging.getLogger(__name__).warning(
        "Unknown log level %r; falling back to %s", level, _DEFAULT_LEVEL
    )
    return _DEFAULT_LEVEL


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger once, idempotently.

    Safe to call multiple times (e.g. from app startup and from the CLI); only
    the first call installs handlers. An unrecognized ``level`` degrades to INFO
    instead of raising.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))

    root = logging.getLogger()
    root.setLevel(_resolve_level(level))
    # Replace any pre-existing handlers so we control the format.
    root.handlers = [handler]

    # Tame noisy third-party loggers so DEBUG surfaces the app's request flow
    # rather than library internals. At DEBUG these emit a firehose (every
    # SQLite cursor op, event-loop selector, engine statement) that buries our
    # own logs; the access log is also redundant with our request/response
    # middleware line (qalam.main). Our own `app.*` loggers keep the root level.
    for noisy in _NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
