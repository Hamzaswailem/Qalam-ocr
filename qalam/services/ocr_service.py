"""OCR service — the core transcription pipeline.

Whole-page VLM transcription (the technique Mistral OCR uses):

    PDF page --(PyMuPDF)--> PNG --(base64)--> VisionProvider --> Markdown

Inference is abstracted behind :class:`~qalam.services.vision.base.VisionProvider`
(OpenRouter by default; a local Ollama, LM Studio or Hugging Face (TGI or vLLM) server with ``QALAM_LOCAL=on``,
or, in older setups, ``VISION_PROVIDER=ollama``), so this
pipeline knows nothing about HTTP APIs, credentials, or retries — those live in
:mod:`qalam.services.vision`.

Pages are transcribed **concurrently**, bounded by
``settings.max_concurrent_requests`` worker threads, with backpressure so at
most a couple of batches of rendered PNGs are in memory at once. PyMuPDF is not
thread-safe, so rendering stays on the calling thread; only the provider calls
fan out. A page whose retries are exhausted is recorded as failed and replaced
by a placeholder comment — a single bad page never fails the whole document
(the job fails only if *every* non-blank page does; blank pages are
skipped and never count as a success).

The service is synchronous and blocking from the caller's perspective (the
background worker runs it via ``asyncio.to_thread``; the CLI calls it
directly). It raises :class:`OcrError` rather than HTTP exceptions and knows
nothing about the database.
"""
from __future__ import annotations

import base64
import dataclasses
import io
import math
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageStat

from qalam.core.config import Settings, get_settings
from qalam.core.config import is_set
from qalam.core.exceptions import OcrCancelledError, OcrError, VisionUnavailableError
from qalam.core.logging import get_logger
from qalam.core.rate_limiter import RateLimiter, get_rate_limiter
from qalam.services.metrics import OcrRunMetrics, format_duration
from qalam.services.sources import (
    SourcePolicy,
    extract_page_images,
    load_markdown_passthrough,
    load_plain_text,
    plain_text_to_markdown,
)
from qalam.services.vision import (
    VisionProvider,
    VisionTarget,
    create_vision_provider,
    resolve_vision_target,
)

logger = get_logger(__name__)

# The instruction that shapes the output. Tuned for Arabic books — this is the
# main quality-tuning surface, shared by every provider and both entrypoints.
PROMPT = (
    "You are a precise OCR engine for Arabic books, including books that mix "
    "Arabic with English or other Latin-script text. Transcribe ALL text in "
    "this page image into clean GitHub-flavored Markdown, in the original "
    "reading order (right-to-left for Arabic, left-to-right for English/Latin "
    "text). Preserve each script's own natural internal direction: a run of "
    "English words or numbers embedded inside an Arabic sentence stays "
    "left-to-right and stays in its original position within that sentence, "
    "and a run of Arabic words embedded inside an English sentence stays "
    "right-to-left and stays in its original position — never reverse, "
    "reorder, or move an embedded run relative to the text around it.\n"
    "Rules:\n"
    "- Transcribe verbatim. NEVER translate, paraphrase, summarize, or "
    "convert text from one language or script into another — reproduce "
    "exactly the words and script that appear in the image, in whatever "
    "language(s) they are written.\n"
    "- Output ONLY the transcribed content. No commentary, no ```markdown fences, "
    "no 'Here is the text'.\n"
    "- Preserve Arabic diacritics (tashkeel) exactly as printed.\n"
    "- Do NOT repeat words, phrases, lines, or sentences. Transcribe each "
    "piece of text on the page exactly once; if you notice you are about to "
    "re-emit something already transcribed, stop and continue with the next "
    "new text instead of looping.\n"
    "- Use # / ## for headings, - for lists, and | tables | for tables.\n"
    "- Use a level-one heading (#) for the book title, each edition preface "
    "(مقدمة الطبعة), the book's own introduction (المقدمة), each chapter "
    "(الفصل / الباب), and the conclusion (الخاتمة) — give the edition preface "
    "and the book's own introduction separate '#' headings, never merged "
    "into one. Use ## for a section (المبحث) and ### for a numbered "
    "sub-section.\n"
    "- A numbered section heading, in any language (e.g. '2.3. Title', "
    "'3. Methodology'), is a real heading even with no chapter/section word "
    "before it — give it a Markdown heading level matching its numbering "
    "depth (one number = ##, two numbers = ###, and so on), never leave it "
    "as a plain paragraph line.\n"
    "- Render a table of contents as a plain list under one "
    "'# فهرس المحتويات' heading, never as a Markdown table.\n"
    "- If a page is a chapter cover page (it only lists that chapter's "
    "sections), transcribe it under that chapter's own heading; never "
    "re-list those sections as their own separate headings.\n"
    "- Keep paragraph breaks. Merge lines that belong to the same paragraph.\n"
    "- Render footnotes as a footnote list at the bottom of the page. Before "
    "a page's footnote list, write a '---' line on its own line, then the "
    "footnotes below it, so the boundary between body text and footnotes is "
    "unambiguous.\n"
    "- Keep each bibliography entry — its author line, title, and "
    "publication details — together in one unbroken block; never split an "
    "entry's author from its title across a line or page boundary.\n"
    "- If a region is an image/figure with no text, write ![figure](figure). "
    "If a caption is visibly printed next to or under a figure, include it as "
    "*Figure: caption text* directly beneath that figure's marker.\n"
    "- Ignore purely decorative elements — logos, ornamental borders, "
    "watermarks, and calligraphic flourishes with no legible words — do not "
    "transcribe them as text.\n"
    "- Do not transcribe running headers, footers, or page-number lines "
    "repeated at the top/bottom of the page; the page is already identified "
    "separately, so omit these from the body.\n"
    "- If the page is blank, output nothing."
)

# Separator between per-page Markdown chunks.
_PAGE_SEPARATOR = "\n\n---\n\n"

# Grayscale pixel stddev thresholds (a cheap "how much ink is on this page"
# proxy): below _BLANK, the page is treated as blank/near-blank and the model
# is never called — VLMs are prone to hallucinating unrelated boilerplate
# instead of honoring "if blank, output nothing" when given a truly empty
# page (observed directly: a real document had 4 blank pages each produce
# near-identical fabricated text). Below _LOW_INK (but above _BLANK), the
# page is still sent to the model, but a long response is logged as suspect
# since there's little visible ink to have produced it from.
_BLANK_PAGE_STDDEV_THRESHOLD = 3.0
_LOW_INK_STDDEV_THRESHOLD = 15.0
_LOW_INK_SUSPECT_CHARS = 200

# Progress callback signature: (pages_done, pages_total) -> None. Invoked once
# per finished page from a worker thread; calls are serialized and monotonic.
ProgressCallback = Callable[[int, int], None]

# Cancellation check signature: () -> True once the caller wants the run
# stopped. Polled between pages only — see `transcribe_pdf`'s docstring.
CancelCheck = Callable[[], bool]


class OcrService:
    """Renders PDF pages and transcribes them via the configured vision provider.

    Constructed with a :class:`Settings` instance (dependency-injected) so it
    carries no global state. The provider can be injected directly (tests) or
    is created lazily from the resolved :class:`VisionTarget` (``QALAM_LOCAL``,
    else ``VISION_PROVIDER``) on first use — lazy so that a misconfigured
    provider (e.g. missing API key) fails the OCR job with a clear message
    instead of crashing app startup.

    :meth:`ensure_ready` is the preflight: it checks the chosen backend can work
    (and, for LM Studio and Hugging Face, finds the loaded model) before any page is sent.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        provider: VisionProvider | None = None,
        *,
        decided_by_override: str | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._provider_instance = provider
        self._provider_lock = threading.Lock()
        self._decided_by_override = decided_by_override
        self._ready: VisionTarget | None = None  # last successful preflight (no model override)
        self._ready_lock = threading.Lock()

    def resolve_target(self) -> VisionTarget:
        """The backend the settings select (pure: no network).

        Raises:
            VisionConfigError: A switch, server name or URL setting is invalid.
        """
        return resolve_vision_target(
            self._settings, decided_by_override=self._decided_by_override
        )

    @property
    def _provider(self) -> VisionProvider:
        """The active vision provider, created on first use."""
        with self._provider_lock:
            if self._provider_instance is None:
                self._provider_instance = create_vision_provider(
                    self._settings, self.resolve_target()
                )
            return self._provider_instance

    def ensure_ready(self, requested_model: str | None = None) -> VisionTarget:
        """Check the chosen backend can run now and return the target with its model.

        Always runs the provider's readiness check (for a local server: one cheap
        request), so every upload sees a model swap or a stopped server. Failures
        are never cached. The result is remembered (for the page pipeline and the
        ``provider_name``/``model_name`` accessors) only when no `requested_model`
        was given.

        Raises:
            VisionUnavailableError: Not configured (E1-E4), server unreachable (E5,
                E6, E9) or no usable model (E7, E8, E10). Nothing falls back to
                the other mode.
        """
        target = self.resolve_target()
        provider = self._provider  # builds the provider; the API key is checked here
        check = getattr(provider, "check_ready", None)  # duck-typed test providers lack it
        model = check(requested_model) if check is not None else requested_model
        model = model or target.model
        ready = dataclasses.replace(
            target,
            model=model,
            model_auto=target.model_auto and not requested_model,
        )
        if not requested_model:
            with self._ready_lock:
                self._ready = ready
        return ready

    @property
    def preflight_on_upload(self) -> bool:
        """Whether uploads are checked up front (only when ``QALAM_LOCAL`` is written).

        Setups that do not use the switch keep today's behaviour: the upload is
        accepted and the document fails later with the reason. Never raises.
        """
        return is_set(self._settings.local)

    @property
    def provider_name(self) -> str | None:
        """The effective backend name (``openrouter``/``ollama``/``lmstudio``/``huggingface``).

        ``None`` when the settings are invalid. Never raises, no network.
        """
        try:
            return self.resolve_target().provider
        except VisionUnavailableError:
            return "ollama" if self._legacy_ollama() else None

    def _legacy_ollama(self) -> bool:
        """``VISION_PROVIDER=ollama`` alone selects Ollama, even if its URL is malformed (BR-5)."""
        s = self._settings
        return (
            self._decided_by_override is None
            and not is_set(s.local)
            and s.vision_provider == "ollama"
        )

    @property
    def model_name(self) -> str | None:
        """The model the active provider will use.

        For LM Studio or Hugging Face without ``QALAM_LOCAL_MODEL`` this is the model found by the
        last preflight, or ``None`` before any. Never raises, no network.
        """
        try:
            target = self.resolve_target()
        except VisionUnavailableError:
            if self._legacy_ollama():
                local_model = self._settings.local_model
                if is_set(local_model):
                    return local_model.strip()  # type: ignore[union-attr]
                return self._settings.ocr_model
            return None
        with self._ready_lock:
            ready = self._ready
        if ready is not None and ready.provider == target.provider:
            return ready.model
        return target.model

    def _preflight_unless_overridden(self, model: str | None) -> dict[str, str]:
        """Run :meth:`ensure_ready` once before pages are sent, unless already done.

        Skipped when a model override is given (the upload already ran it) or a
        result is cached. Returns the ``model`` kwarg to send with every page of
        this run: the auto-detected model (LM Studio, Hugging Face) pinned once here, so a
        concurrent upload's re-detection cannot change it mid-run; empty for
        every other case, which keeps today's call shape.
        """
        if model is not None:
            return {}
        with self._ready_lock:
            ready = self._ready
        if ready is None:
            ready = self.ensure_ready()
        if ready.model_auto and ready.model:
            return {"model": ready.model}
        return {}

    def _rate_limiter_for(self, provider: VisionProvider) -> RateLimiter | None:
        """The rate limiter to apply to `provider`, or ``None`` for no throttling.

        This is where the OCR service — not the provider — decides whether rate
        limiting applies: only cloud providers (``is_cloud``) draw from the
        global token bucket, and only when it is enabled
        (``requests_per_minute > 0``). Local backends always get ``None``.
        ``getattr`` keeps duck-typed test providers (no ``is_cloud``) working.
        """
        if not getattr(provider, "is_cloud", False):
            return None
        return get_rate_limiter(self._settings)

    # --- Public API -------------------------------------------------------

    def transcribe_pdf(
        self,
        pdf_path: Path | str,
        *,
        pages: Sequence[int] | None = None,
        progress_cb: ProgressCallback | None = None,
        metrics: OcrRunMetrics | None = None,
        is_cancelled: CancelCheck | None = None,
        model: str | None = None,
    ) -> str:
        """Transcribe a PDF to Markdown with bounded page concurrency.

        Args:
            pdf_path: Local path to the source PDF.
            pages: Optional zero-based page indices to restrict to (defaults to
                every page). Out-of-range indices are ignored.
            progress_cb: Optional callback invoked as ``(done, total)`` after
                each page finishes (success or failure). Calls are serialized.
            metrics: Optional per-run metrics; callers that display live
                progress pass their own instance, otherwise one is created.
            is_cancelled: Optional callback polled once before each page is
                submitted. When it returns True, no further pages are sent to
                the vision model — pages already in flight still finish
                naturally — and `OcrCancelledError` is raised once they drain.
            model: Optional model for every page instead of the configured one (the model
                recorded on the document at upload). ``None`` sends no override, so
                providers use their configured model.

        Returns:
            The combined Markdown: each page tagged with an ``<!-- page N -->``
            comment and joined by a horizontal rule, in page order regardless
            of completion order. A permanently failed page contributes a
            ``<!-- page N — OCR FAILED: ... -->`` placeholder. A page detected
            as blank before it was ever sent to the model contributes a
            ``<!-- page N — blank -->`` placeholder instead.

        Raises:
            OcrError: If the PDF cannot be opened, or every page failed.
            OcrCancelledError: If `is_cancelled` reported cancellation.
        """
        pdf_path = Path(pdf_path)
        owns_metrics = metrics is None  # headless caller -> we log the summary
        run = metrics or OcrRunMetrics()
        pipeline_started = time.monotonic()
        logger.debug(
            "transcribe_pdf: opening %s (pages=%s)",
            pdf_path.name, "all" if pages is None else list(pages),
        )
        doc = self._open_pdf(pdf_path)
        try:
            indices = self._resolve_pages(doc.page_count, pages)
            total = len(indices)
            logger.debug(
                "%s has %d page(s); %d selected for transcription",
                pdf_path.name, doc.page_count, total,
            )
            if total == 0:
                logger.warning("No pages to transcribe in %s", pdf_path)
                return ""
            run.begin_run(total)

            concurrency = self._settings.max_concurrent_requests
            logger.debug("Resolving vision provider for %s", pdf_path.name)
            pinned = self._preflight_unless_overridden(model)  # fails before any page is sent
            provider = self._provider  # resolve once, before spawning workers
            rate_limiter = self._rate_limiter_for(provider)  # None unless cloud+enabled
            logger.info(
                "Transcribing %s: %d page(s), provider=%s, dpi=%d, concurrency=%d, "
                "rate_limited=%s",
                pdf_path.name, total, provider.name, self._settings.ocr_dpi, concurrency,
                rate_limiter is not None,
            )

            # Only pass `model` when overriding, so providers without it keep working.
            model_override = {"model": model} if model is not None else pinned

            results: dict[int, str] = {}
            failures: dict[int, str] = {}
            blank_pages: set[int] = set()
            state = threading.Lock()
            done_count = 0

            def finish_page(index: int, *, markdown: str | None, error: str | None,
                            duration: float, blank: bool = False) -> None:
                """Record one page's outcome and report progress (serialized)."""
                nonlocal done_count
                with state:
                    if error is None:
                        results[index] = markdown or ""
                        if blank:
                            blank_pages.add(index)
                        run.page_done(duration)
                    else:
                        failures[index] = error
                        run.page_failed(duration)
                    done_count += 1
                    done = done_count
                    snap = run.snapshot()
                    if error is None:
                        if blank:
                            logger.info(
                                "Page %d blank — skipped OCR call (%d/%d, %.1f%%)",
                                index + 1, done, total, snap["percent"],
                            )
                        else:
                            logger.info(
                                "Page %d done (%d/%d, %.1f%%) in %.1fs | %.2f req/s | ETA %s",
                                index + 1, done, total, snap["percent"], duration,
                                snap["requests_per_sec"],
                                format_duration(snap["eta_seconds"]) if snap["eta_seconds"] else "?",
                            )
                    else:
                        logger.error("Page %d FAILED (%d/%d): %s", index + 1, done, total, error)
                    # Called under the lock so (done, total) stays monotonic.
                    if progress_cb is not None:
                        progress_cb(done, total)

            def transcribe_page(index: int, image_b64: str, low_ink: bool) -> None:
                """Worker-thread body: one page image -> Markdown (or failure).

                The PNG was rendered and base64-encoded on the calling thread
                *before* this ran, so that CPU work overlaps with other workers'
                rate-limiter waits — only the network request below is gated by
                the token bucket (inside ``provider.transcribe``).
                """
                started = time.monotonic()
                logger.debug("Page %d: sending to %s", index + 1, provider.name)
                try:
                    markdown = provider.transcribe(
                        PROMPT, image_b64, metrics=run, rate_limiter=rate_limiter,
                        **model_override,
                    )
                except OcrError as exc:
                    finish_page(index, markdown=None, error=str(exc),
                                duration=time.monotonic() - started)
                except Exception as exc:  # noqa: BLE001
                    # Any non-OcrError (e.g. an unwrapped JSONDecodeError from a
                    # provider) must still be recorded as a *page* failure, not
                    # left to escape this pool task where it would be swallowed
                    # and later surface as a KeyError during page assembly.
                    finish_page(index, markdown=None,
                                error=f"unexpected error: {exc!r}",
                                duration=time.monotonic() - started)
                else:
                    if low_ink and markdown and len(markdown) > _LOW_INK_SUSPECT_CHARS:
                        # Little visible ink but a long response: a plausible
                        # hallucination signature (see module-level threshold
                        # comment). Not blocked — just surfaced for review.
                        logger.warning(
                            "Page %d has low ink coverage but produced %d chars of "
                            "output — possible hallucination, worth reviewing",
                            index + 1, len(markdown),
                        )
                    finish_page(index, markdown=markdown, error=None,
                                duration=time.monotonic() - started)
                finally:
                    render_slots.release()

            # Backpressure: rendered PNGs are big (~1-3 MB base64), so never
            # hold more than 2x the concurrency in memory at once.
            render_slots = threading.BoundedSemaphore(concurrency * 2)
            cancelled = False
            with ThreadPoolExecutor(
                max_workers=concurrency, thread_name_prefix="ocr-page"
            ) as pool:
                for index in indices:
                    if is_cancelled is not None and is_cancelled():
                        logger.info(
                            "Cancellation detected before page %d of %s; "
                            "stopping new submissions (in-flight pages still finish)",
                            index + 1, pdf_path.name,
                        )
                        cancelled = True
                        break
                    render_slots.acquire()
                    try:
                        # PyMuPDF is not thread-safe: render on this thread.
                        logger.debug(
                            "Page %d: rendering to PNG at %d dpi",
                            index + 1, self._settings.ocr_dpi,
                        )
                        pix = self._render_page(doc[index])
                    except OcrError as exc:
                        render_slots.release()
                        finish_page(index, markdown=None, error=str(exc), duration=0.0)
                        continue

                    ink_stddev = self._page_ink_stddev(pix)
                    if ink_stddev < _BLANK_PAGE_STDDEV_THRESHOLD:
                        render_slots.release()
                        logger.debug(
                            "Page %d of %s is blank (ink stddev %.2f); skipping OCR call",
                            index + 1, pdf_path.name, ink_stddev,
                        )
                        finish_page(index, markdown="", error=None, duration=0.0, blank=True)
                        continue

                    run.page_started()
                    low_ink = ink_stddev < _LOW_INK_STDDEV_THRESHOLD
                    pool.submit(
                        transcribe_page, index, self._encode_png_b64(pix), low_ink
                    )
                # Exiting the pool context waits for all in-flight pages.

            if cancelled:
                raise OcrCancelledError(
                    f"OCR cancelled for {pdf_path.name}: document deleted"
                )

            # Blank pages count as results but carry no text, so they must not
            # mask a book whose every content page failed (e.g. a deprecated model).
            if failures and not (results.keys() - blank_pages):
                skipped = f" ({len(blank_pages)} blank page(s) skipped)" if blank_pages else ""
                raise OcrError(
                    f"OCR failed for all {len(failures)} page(s) of {pdf_path.name}{skipped}; "
                    f"first error: {failures[min(failures)]}"
                )
            if failures:
                logger.warning(
                    "%s finished with %d failed page(s): %s",
                    pdf_path.name, len(failures),
                    ", ".join(str(i + 1) for i in sorted(failures)),
                )
            if owns_metrics:
                # No display is attached (API worker path): the log carries the
                # full end-of-run statistics block.
                logger.info("Run summary for %s:\n%s", pdf_path.name, run.format_summary())
            else:
                # A display owns the metrics (CLI dashboard): one line is enough.
                snap = run.snapshot()
                logger.info(
                    "Finished %s: %d ok, %d failed in %s",
                    pdf_path.name, snap["pages_done"], snap["pages_failed"],
                    format_duration(snap["elapsed"]),
                )

            chunks = []
            for index in indices:
                if index in blank_pages:
                    chunks.append(f"<!-- page {index + 1} — blank -->")
                elif index in results:
                    # Page label is 1-based to match what a reader sees.
                    chunks.append(f"<!-- page {index + 1} -->\n\n{results[index]}")
                else:
                    # `.get` is a safety net: every index should be in results
                    # or failures, but never let a missing one raise a KeyError
                    # that would discard the whole (otherwise good) document.
                    reason = failures.get(index, "page not recorded (unexpected)")
                    chunks.append(f"<!-- page {index + 1} — OCR FAILED: {reason} -->")
            markdown = _PAGE_SEPARATOR.join(chunks)
            logger.debug(
                "transcribe_pdf finished for %s: %d ok, %d failed, %d chars in %.1fs",
                pdf_path.name, len(results), len(failures), len(markdown),
                time.monotonic() - pipeline_started,
            )
            return markdown
        finally:
            doc.close()

    def transcribe_image(
        self, image_path: Path | str, *, metrics: OcrRunMetrics | None = None
    ) -> str:
        """Transcribe a single standalone image to Markdown.

        The image is downscaled (longest side capped by ``ocr_max_image_side``)
        before being sent to the provider.
        """
        image_path = Path(image_path)
        run = metrics or OcrRunMetrics()
        run.begin_run(1)
        logger.debug("transcribe_image: %s", image_path.name)
        pinned = self._preflight_unless_overridden(None)
        provider = self._provider
        rate_limiter = self._rate_limiter_for(provider)
        # Encode before acquiring: the (local, CPU-bound) image prep overlaps
        # with any rate-limiter wait, which gates only the network request.
        image_b64 = self._image_file_to_png_b64(image_path)
        run.page_started()
        started = time.monotonic()
        try:
            markdown = provider.transcribe(
                PROMPT, image_b64, metrics=run, rate_limiter=rate_limiter, **pinned
            )
        except OcrError:
            run.page_failed(time.monotonic() - started)
            raise
        run.page_done(time.monotonic() - started)
        return markdown

    def transcribe_document(
        self,
        path: Path | str,
        *,
        source_policy: SourcePolicy,
        progress_cb: ProgressCallback | None = None,
        metrics: OcrRunMetrics | None = None,
    ) -> str:
        """Transcribe a non-PDF source to Markdown according to its ``SourcePolicy``.

        ``PASSTHROUGH_MD`` returns the file verbatim and ``TEXT_TO_MD`` converts plain text
        locally; neither calls the vision provider. ``VLM`` sends each image page (one, or
        every frame of a TIFF) through :meth:`transcribe_image`, tagging each with
        ``<!-- page N -->`` and joining them like :meth:`transcribe_pdf` does.

        ``progress_cb(done, total)`` is called after each page (once, as ``(1, 1)``, for the
        text policies).
        """
        path = Path(path)
        logger.debug("transcribe_document: %s (%s)", path.name, source_policy.value)
        if source_policy is SourcePolicy.PASSTHROUGH_MD:
            markdown = load_markdown_passthrough(path)
        elif source_policy is SourcePolicy.TEXT_TO_MD:
            markdown = plain_text_to_markdown(load_plain_text(path))
        elif source_policy is SourcePolicy.VLM:
            return self._transcribe_image_pages(path, progress_cb=progress_cb, metrics=metrics)
        else:  # pragma: no cover - every SourcePolicy member is handled above
            raise OcrError(f"Unsupported source policy: {source_policy!r}")
        if progress_cb is not None:
            progress_cb(1, 1)
        return markdown

    def _transcribe_image_pages(
        self,
        image_path: Path,
        *,
        progress_cb: ProgressCallback | None,
        metrics: OcrRunMetrics | None,
    ) -> str:
        """Transcribe every page of an image file; the temp PNGs are always removed."""
        pages = extract_page_images(image_path)
        try:
            chunks: list[str] = []
            for index, page in enumerate(pages, start=1):
                markdown = self.transcribe_image(page, metrics=metrics)
                chunks.append(f"<!-- page {index} -->\n\n{markdown}")
                if progress_cb is not None:
                    progress_cb(index, len(pages))
            return _PAGE_SEPARATOR.join(chunks)
        finally:
            for page in pages:
                page.unlink(missing_ok=True)

    # --- Rendering --------------------------------------------------------

    def _open_pdf(self, pdf_path: Path) -> "fitz.Document":
        """Open a PDF, translating any failure into an :class:`OcrError`."""
        try:
            return fitz.open(pdf_path)
        except Exception as exc:  # PyMuPDF raises a variety of error types
            logger.warning("Failed to open PDF %s: %s", pdf_path.name, exc)
            raise OcrError(f"Could not open PDF {pdf_path.name}: {exc}") from exc

    def _render_page(self, page: "fitz.Page") -> "fitz.Pixmap":
        """Render one PDF page to a Pixmap at the configured DPI."""
        try:
            return page.get_pixmap(dpi=self._settings.ocr_dpi)
        except Exception as exc:
            raise OcrError(f"Could not render PDF page: {exc}") from exc

    def _encode_png_b64(self, pix: "fitz.Pixmap") -> str:
        """Base64-encode an already-rendered pixmap as PNG."""
        try:
            return base64.b64encode(pix.tobytes("png")).decode()
        except Exception as exc:
            raise OcrError(f"Could not encode PDF page: {exc}") from exc

    @staticmethod
    def _page_ink_stddev(pix: "fitz.Pixmap") -> float:
        """Grayscale pixel stddev of a rendered page — a cheap "how much ink" proxy.

        Near-zero for a blank/uniform page; a page with real text or images has
        much higher variance from the contrast between ink and paper. Used to
        skip the vision model entirely on blank pages (see the module-level
        threshold constants) rather than relying on the model to honor a
        "if blank, output nothing" prompt instruction.
        """
        mode = {1: "L", 3: "RGB", 4: "RGBA"}.get(pix.n, "RGB")
        image = Image.frombytes(mode, (pix.width, pix.height), pix.samples).convert("L")
        return math.sqrt(max(ImageStat.Stat(image).var[0], 0.0))

    def _image_file_to_png_b64(self, path: Path) -> str:
        """Load an image, downscale if oversized, return a base64 PNG."""
        max_side = self._settings.ocr_max_image_side
        try:
            img = Image.open(path).convert("RGB")
            if max(img.size) > max_side:
                scale = max_side / max(img.size)
                img = img.resize((int(img.width * scale), int(img.height * scale)))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode()
        except OSError as exc:
            raise OcrError(f"Could not read image {path.name}: {exc}") from exc

    # --- Helpers ----------------------------------------------------------

    @staticmethod
    def _resolve_pages(
        page_count: int, pages: Sequence[int] | None
    ) -> list[int]:
        """Return the ordered, de-duplicated, in-range zero-based page indices."""
        if pages is None:
            return list(range(page_count))
        return sorted({i for i in pages if 0 <= i < page_count})
