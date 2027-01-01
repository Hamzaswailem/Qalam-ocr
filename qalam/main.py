"""FastAPI application entrypoint.

Wires together configuration, logging, the local SQLite database, the background
OCR worker, the consistent error envelope, and the document API router. Storage
and database are always local; page transcription goes to the configured vision
provider — OpenRouter (cloud) by default, or a local Ollama / LM Studio / Hugging Face (TGI or vLLM) server
with ``QALAM_LOCAL=on`` (or, in older setups, ``VISION_PROVIDER=ollama``). The app
starts even when the chosen backend is not ready; the startup log then says which
``.env`` variable to fix.

Run with:
    ./.venv/bin/python -m uvicorn qalam.main:app --reload
"""
from __future__ import annotations

import asyncio
import dataclasses
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from qalam.api import documents
from qalam.core.config import get_settings
from qalam.core.exceptions import AppError, VisionUnavailableError
from qalam.core.logging import configure_logging, get_logger
from qalam.database.session import dispose_db, init_db
from qalam.repositories.storage_repository import StorageRepository
from qalam.services.markdown_service import MarkdownService
from qalam.services.ocr_service import OcrService
from qalam.services.vision.target import resolve_vision_target
from qalam.workers.ocr_worker import OcrWorker

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)

OPENAPI_TAGS = [
    {"name": "Documents", "description": "Upload PDFs, track OCR, and download or edit the Markdown."},
    {"name": "system", "description": "Service health endpoints."},
]


def _error_body(code: str, message: str) -> dict[str, dict[str, Any]]:
    """Build the standard ``{"detail": {"code", "message"}}`` envelope."""
    return {"detail": {"code": code, "message": message}}


# HTTP status -> stable error code for framework-raised HTTPExceptions.
_STATUS_CODES = {400: "BAD_REQUEST", 404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}


def _effective_provider() -> str | None:
    """The provider the settings select (``None`` when they are invalid). Never raises."""
    try:
        return resolve_vision_target(settings).provider
    except VisionUnavailableError:
        return None


async def _check_vision_backend(ocr: Any) -> None:
    """Log which vision backend is in use and whether it is ready. Never raises.

    The app starts either way (so ``/health`` works); when the backend is not ready
    an ERROR line names the ``.env`` variable to fix. Setups that do not write
    ``QALAM_LOCAL`` still accept uploads, so the line says documents will fail.
    """
    ensure_ready = getattr(ocr, "ensure_ready", None)
    if ensure_ready is None:  # duck-typed stand-ins (tests)
        return
    legacy = not getattr(ocr, "preflight_on_upload", False)
    try:
        target = await asyncio.to_thread(ensure_ready)
    except VisionUnavailableError as exc:
        try:
            resolved = ocr.resolve_target()
        except VisionUnavailableError:
            resolved = None
        if resolved is not None:
            if resolved.mode == "local":
                resolved = dataclasses.replace(resolved, model=None)
            logger.info("Vision backend: %s", resolved.describe(settings))
            for note in resolved.notes:
                logger.warning(note)
        suffix = " (uploads are still accepted; documents will fail)" if legacy else ""
        logger.error(
            "Vision backend not ready [%s]: fix %s in .env: %s%s",
            exc.code, exc.env_var, exc.message, suffix,
        )
        return
    except Exception:  # noqa: BLE001 - startup must never fail because of this check
        logger.exception("Vision backend check failed unexpectedly")
        return
    logger.info("Vision backend: %s", target.describe(settings))
    for note in target.notes:
        logger.warning(note)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown lifecycle.

    Startup: ensure the local storage tree exists, create DB tables, and start
    the background OCR worker (which re-enqueues any interrupted jobs).
    Shutdown: stop the worker (draining the in-flight job) and dispose the DB
    connection pool.
    """
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    logger.debug(
        "Boot config: log_level=%s, vision_provider=%s, api_prefix=%s, "
        "max_upload_bytes=%d, max_concurrent_requests=%d",
        settings.log_level, _effective_provider(), settings.api_prefix,
        settings.max_upload_bytes, settings.max_concurrent_requests,
    )

    settings.ensure_dirs()
    logger.debug("Storage tree ready at %s", settings.storage_dir)
    await init_db()
    logger.debug("Database ready (%s)", settings.database_url)

    # Assemble the worker's object graph once, at app scope (no global state).
    storage = StorageRepository(settings)
    worker = OcrWorker(
        ocr_service=OcrService(settings),
        markdown_service=MarkdownService(storage),
    )
    app.state.ocr_worker = worker
    await _check_vision_backend(worker.ocr_service)
    logger.debug("Worker object graph assembled; starting worker")
    await worker.start()

    yield

    logger.debug("Shutting down: draining worker and disposing DB pool")
    await worker.stop()
    await dispose_db()
    logger.info("Shutdown complete")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "End-to-end OCR service. Upload a PDF and a vision-language model "
        "transcribes each page to Markdown (tuned for Arabic books). "
        "No authentication: run it on a private network."
    ),
    lifespan=lifespan,
    openapi_tags=OPENAPI_TAGS,
)

# Allow the configured browser origins (e.g. a hosted dashboard) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every request's entry, exit, status, and latency (observation only).

    Gives uniform end-to-end visibility across all endpoints without adding
    per-route boilerplate. Entry is DEBUG (verbose); the completion line is INFO
    so a quieter level still shows what was served and how long it took.
    """
    query = f"?{request.url.query}" if request.url.query else ""
    logger.debug("→ %s %s%s", request.method, request.url.path, query)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # The exception handlers below produce the actual response; log the
        # timing here so a failed request still reports its latency.
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.debug(
            "← %s %s raised after %.1fms", request.method, request.url.path, elapsed_ms
        )
        raise
    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "← %s %s %s %.1fms",
        request.method, request.url.path, response.status_code, elapsed_ms,
    )
    return response


# --- Exception handlers: every error becomes the same envelope --------------


@app.exception_handler(AppError)
async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
    """Map domain errors to their status code and error envelope."""
    logger.warning("%s on %s: %s", exc.code, request.url.path, exc.message)
    return JSONResponse(status_code=exc.status_code, content=_error_body(exc.code, exc.message))


@app.exception_handler(RequestValidationError)
async def handle_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Turn request-validation failures (422) into the envelope shape."""
    first = exc.errors()[0] if exc.errors() else {}
    location = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    message = first.get("msg", "Invalid request.")
    if location:
        message = f"{message} ({location})"
    logger.warning(
        "422 VALIDATION_ERROR on %s: %s", request.url.path, message
    )
    return JSONResponse(
        status_code=422, content=_error_body("VALIDATION_ERROR", message)
    )


@app.exception_handler(StarletteHTTPException)
async def handle_http_exception(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Wrap framework HTTPExceptions (404 routes, 405, ...) in the envelope."""
    code = _STATUS_CODES.get(exc.status_code, "HTTP_ERROR")
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    logger.info(
        "%d %s on %s: %s", exc.status_code, code, request.url.path, message
    )
    return JSONResponse(status_code=exc.status_code, content=_error_body(code, message))


@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    """Last-resort handler: log the traceback, return a clean 500 envelope."""
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content=_error_body("INTERNAL_ERROR", "An unexpected error occurred."),
    )


# --- Routes -----------------------------------------------------------------


@app.get("/health", tags=["system"], summary="Liveness probe")
async def health() -> dict[str, str]:
    """Simple liveness check used to confirm the service is up."""
    return {"status": "ok"}


app.include_router(documents.router, prefix=settings.api_prefix)

