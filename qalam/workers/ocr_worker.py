"""Background OCR worker.

A single, dedicated async worker that drains a queue of document ids and runs
the (blocking) OCR pipeline for each one, off the event loop. This is the
"dedicated worker abstraction" the architecture calls for — deliberately *not*
FastAPI ``BackgroundTasks`` (which are per-request and die with the app's task
group) and deliberately *not* Celery/Redis (no external broker; everything stays
local and offline).

Design:

  * One consumer task processes documents **sequentially**. OCR is GPU/CPU-bound
    and already saturates the machine, so concurrency would only thrash; this
    also naturally serializes SQLite writes.
  * The blocking pipeline (:class:`OcrService`) runs in a worker thread via
    ``asyncio.to_thread``; its per-page progress callback is marshaled back onto
    the event loop with ``run_coroutine_threadsafe`` to write progress to the DB.
  * Each unit of work uses its own short-lived :func:`session_scope`, so the
    worker shares no session with the request path.
  * On startup, documents left ``queued``/``processing`` by a previous run
    (e.g. a crash or restart) are re-enqueued so no upload is silently lost.

A failure in one document is caught, recorded as ``status = failed`` with the
exception message, and never propagates — the worker loop and the API server
keep running.
"""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
from pathlib import Path

from qalam.core.exceptions import OcrCancelledError
from qalam.core.logging import get_logger
from qalam.database.models import DocumentStatus
from qalam.database.session import session_scope
from qalam.repositories.document_repository import DocumentRepository
from qalam.services.markdown_service import MarkdownService
from qalam.services.metrics import OcrRunMetrics
from qalam.services.ocr_service import OcrService

logger = get_logger(__name__)

# Sentinel pushed onto the queue by `stop()` to unblock the consumer cleanly.
_SHUTDOWN = None


class OcrWorker:
    """Serial background consumer that OCRs queued documents.

    Args:
        ocr_service: The blocking transcription pipeline.
        markdown_service: Persists the generated Markdown to local storage.
    """

    def __init__(self, ocr_service: OcrService, markdown_service: MarkdownService) -> None:
        self._ocr = ocr_service
        self._markdown = markdown_service
        self._queue: asyncio.Queue[uuid.UUID | None] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        # Documents whose deletion was requested while queued/processing. Read
        # from the OCR worker thread via `is_cancelled`, written from the
        # (single-threaded) event loop and that same worker thread's cleanup —
        # the lock only needs to guard the mutations, not the membership check.
        self._cancelled_docs: set[uuid.UUID] = set()
        self._cancel_lock = threading.Lock()

    # --- Lifecycle --------------------------------------------------------

    @property
    def ocr_service(self) -> OcrService:
        """The OCR service this worker transcribes with (its provider and default model)."""
        return self._ocr

    async def start(self) -> None:
        """Requeue any interrupted jobs and launch the consumer task."""
        await self._requeue_interrupted()
        self._task = asyncio.create_task(self._run(), name="ocr-worker")
        logger.info("OCR worker started")

    async def stop(self) -> None:
        """Signal shutdown and wait for the in-flight document to finish."""
        if self._task is None:
            return
        await self._queue.put(_SHUTDOWN)
        try:
            await self._task
        finally:
            self._task = None
        logger.info("OCR worker stopped")

    async def enqueue(self, document_id: uuid.UUID) -> None:
        """Add a document to the processing queue (returns immediately)."""
        await self._queue.put(document_id)
        logger.info("Queued document %s for OCR (depth=%d)", document_id, self._queue.qsize())

    def request_cancel(self, document_id: uuid.UUID) -> None:
        """Ask an in-flight or still-queued OCR run to stop.

        Best-effort: `_process` polls this via `is_cancelled` between pages,
        so already in-flight page requests still finish naturally. Safe to
        call for a document that isn't actually running (e.g. still sitting
        in the queue, or already finished) — it's just a no-op marker that
        `_process`'s `finally` block cleans up either way.
        """
        with self._cancel_lock:
            self._cancelled_docs.add(document_id)
        logger.info("Cancellation requested for document %s", document_id)

    # --- Consumer loop ----------------------------------------------------

    async def _run(self) -> None:
        """Consume the queue forever, one document at a time, until shutdown."""
        while True:
            document_id = await self._queue.get()
            try:
                if document_id is _SHUTDOWN:
                    logger.debug("Worker received shutdown sentinel; exiting loop")
                    return
                logger.debug(
                    "Dequeued document %s (remaining depth=%d)",
                    document_id, self._queue.qsize(),
                )
                await self._process(document_id)
            except Exception:  # pragma: no cover - final safety net
                # _process already records failures; this only guards against a
                # bug in the worker itself so the loop never dies.
                logger.exception("Unexpected error handling document %s", document_id)
            finally:
                self._queue.task_done()

    async def _requeue_interrupted(self) -> None:
        """Re-enqueue documents left mid-flight by a previous process."""
        async with session_scope() as session:
            repo = DocumentRepository(session)
            stuck = await repo.list_by_status(DocumentStatus.PROCESSING)
            stuck += await repo.list_by_status(DocumentStatus.QUEUED)
        for document in stuck:
            logger.info("Re-enqueuing interrupted document %s", document.id)
            await self._queue.put(document.id)

    # --- Per-document work ------------------------------------------------

    def _model_is_auto(self) -> bool:
        """``True`` when the active target detects its model at run time (LM Studio, Hugging Face)."""
        try:
            return bool(self._ocr.resolve_target().model_auto)
        except Exception:  # noqa: BLE001 - invalid settings or a duck-typed service
            return False

    def _model_for(
        self, document_id: uuid.UUID, recorded_provider: str | None, recorded_model: str | None
    ) -> tuple[str | None, str | None, dict[str, str]]:
        """(provider, model) to transcribe and record with, and the ``transcribe_pdf`` override.

        The model recorded at upload wins. It is passed as ``model=`` only when it differs
        from the OCR service's own default, so a default run calls ``transcribe_pdf`` without
        an override. A document with no recorded model, or one recorded for a different
        provider than the service now runs, uses the service default.
        """
        current_provider = getattr(self._ocr, "provider_name", None)
        default_model = getattr(self._ocr, "model_name", None)
        if not recorded_model:
            return current_provider, default_model, {}
        if recorded_provider and recorded_provider != current_provider:
            logger.warning(
                "Document %s was recorded for provider %s but the service runs %s; "
                "using the service default model",
                document_id, recorded_provider, current_provider,
            )
            return current_provider, default_model, {}
        # An auto-detecting target (LM Studio, Hugging Face) may re-detect a different model between this
        # read and the run, so the recorded model is always passed explicitly for it.
        override = (
            {"model": recorded_model}
            if recorded_model != default_model or self._model_is_auto()
            else {}
        )
        return current_provider, recorded_model, override

    async def _process(self, document_id: uuid.UUID) -> None:
        """Run the full OCR pipeline for one document and record the outcome."""
        try:
            async with session_scope() as session:
                repo = DocumentRepository(session)
                document = await repo.get(document_id)
                if document is None:
                    logger.warning("Document %s vanished before OCR; skipping", document_id)
                    return
                pdf_path = Path(document.original_path)
                provider, model, override = self._model_for(
                    document_id, document.provider, document.model
                )
                logger.debug(
                    "Document %s transition queued/processing → processing (%s, %d bytes)",
                    document_id, pdf_path.name, document.size_bytes,
                )
                await repo.set_processing(document_id, provider=provider, model=model)

            logger.info(
                "OCR started for document %s (%s, provider=%s, model=%s)",
                document_id, pdf_path.name, provider, model,
            )
            loop = asyncio.get_running_loop()

            def on_progress(done: int, total: int) -> None:
                # Runs in the OCR worker thread. Marshal the DB write back onto the
                # loop and wait for it so progress updates stay serialized. Clamp to
                # 0-100 here (the repository is a pure setter).
                pct = max(0, min(100, int(done / total * 100))) if total else 0
                future = asyncio.run_coroutine_threadsafe(
                    self._save_progress(document_id, pct), loop
                )
                future.result()

            # One metrics instance per document lets us total the OpenRouter cost
            # (recorded per page inside the provider) alongside timing.
            run = OcrRunMetrics()
            started = time.monotonic()
            try:
                markdown = await asyncio.to_thread(
                    self._ocr.transcribe_pdf,
                    pdf_path,
                    progress_cb=on_progress,
                    metrics=run,
                    is_cancelled=lambda: document_id in self._cancelled_docs,
                    **override,
                )
                processing_time = time.monotonic() - started
                logger.debug(
                    "Document %s transcribed (%d chars); persisting markdown",
                    document_id, len(markdown),
                )
                markdown_path = self._markdown.persist(document_id, markdown)

                snap = run.snapshot()
                # Only attach a cost when a cloud provider actually reported usage
                # accounting; a local run leaves it NULL (free).
                cost = snap["cost_total"] if snap["cost_reported"] else None
                # transcribe_pdf already computed this as the number of pages it
                # selected for transcription; reuse it rather than reopening the PDF.
                page_count = snap["total_pages"]

                async with session_scope() as session:
                    await DocumentRepository(session).set_completed(
                        document_id,
                        str(markdown_path),
                        processing_time_seconds=processing_time,
                        cost=cost,
                        provider=provider,
                        model=model,
                        page_count=page_count,
                    )
                logger.info(
                    "OCR completed for document %s in %.1fs (provider=%s, model=%s, cost=%s)",
                    document_id, processing_time, provider, model,
                    f"${cost:.4f}" if cost is not None else "n/a",
                )
            except OcrCancelledError:
                # The document was deleted mid-processing: its DB row and files
                # are already gone, so there is nothing left to persist or
                # transition — just drop the result and let the queue advance.
                logger.info(
                    "OCR cancelled for document %s after %.1fs (deleted mid-processing); "
                    "discarding result",
                    document_id, time.monotonic() - started,
                )
            except Exception as exc:
                elapsed = time.monotonic() - started
                logger.exception(
                    "OCR failed for document %s after %.1fs (transition → failed)",
                    document_id, elapsed,
                )
                async with session_scope() as session:
                    await DocumentRepository(session).set_failed(document_id, str(exc))
        finally:
            with self._cancel_lock:
                self._cancelled_docs.discard(document_id)

    async def _save_progress(self, document_id: uuid.UUID, progress: int) -> None:
        """Best-effort progress write; a failure here must not abort the job."""
        try:
            logger.debug("Progress for document %s: %d%%", document_id, progress)
            async with session_scope() as session:
                await DocumentRepository(session).set_progress(document_id, progress)
        except Exception:  # pragma: no cover - progress is non-critical
            logger.warning("Could not update progress for document %s", document_id)
