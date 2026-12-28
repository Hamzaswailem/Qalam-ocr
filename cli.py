#!/usr/bin/env python3
"""Arabic-book OCR — command-line interface.

Batch-transcribes PDFs/images to Markdown using the same pipeline as the REST
API (:class:`qalam.services.ocr_service.OcrService`): pages are rendered with
PyMuPDF and transcribed by the configured vision provider — OpenRouter by
default, or a local Ollama instance with ``--provider ollama`` /
``VISION_PROVIDER=ollama``.

While running, a live Rich dashboard shows the progress bar, requests/sec,
active workers, retries, 429s, timeouts, and ETA; a statistics summary is
printed after each document.

Usage:
    ./.venv/bin/python cli.py input/book.pdf
    ./.venv/bin/python cli.py input/book.pdf --pages 1-10 --concurrency 5
    ./.venv/bin/python cli.py input/            # batch every pdf/image in a folder
    ./.venv/bin/python cli.py input/book.pdf --provider ollama --model qwen2.5vl:7b

Output goes to output/<name>.md (one file per input document).
"""
from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import fitz  # PyMuPDF (page counting for --pages)

from qalam.core.config import Settings
from qalam.core.exceptions import OcrError
from qalam.services.metrics import OcrRunMetrics, format_duration
from qalam.services.ocr_service import OcrService

try:  # Rich is optional: without it the CLI falls back to plain log lines.
    from rich.console import Console, Group
    from rich.live import Live
    from rich.logging import RichHandler
    from rich.panel import Panel
    from rich.progress import (
        BarColumn,
        Progress,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
    )
    from rich.table import Table

    RICH = True
except ImportError:  # pragma: no cover - exercised only without rich installed
    RICH = False

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


# --- Input handling ---------------------------------------------------------


def parse_page_range(spec: str, n: int) -> list[int]:
    """'1-10' or '3,5,8' or '2-' -> zero-based page indices within [0, n)."""
    idx = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, _, b = part.partition("-")
            start = int(a) if a else 1
            end = int(b) if b else n
            idx.update(range(start, end + 1))
        elif part:
            idx.add(int(part))
    return sorted(i - 1 for i in idx if 1 <= i <= n)


def iter_inputs(target: Path):
    """Yield the documents to process: the file itself, or every PDF/image
    directly inside `target` when it is a directory."""
    if target.is_dir():
        for p in sorted(target.iterdir()):
            if p.suffix.lower() == ".pdf" or p.suffix.lower() in IMAGE_EXTS:
                yield p
    else:
        yield target


def page_indices(pdf_path: Path, spec: str | None) -> list[int] | None:
    """Resolve a --pages spec against the PDF's page count (None = all pages)."""
    if not spec:
        return None
    with fitz.open(pdf_path) as doc:
        return parse_page_range(spec, doc.page_count)


# --- Live dashboard ----------------------------------------------------------


class LiveDashboard:
    """Rich live display fed by an :class:`OcrRunMetrics` snapshot.

    A daemon thread re-renders a progress bar plus a statistics grid a few
    times per second; log lines (page completions, retry warnings) print above
    the live region because logging shares the same Console.
    """

    def __init__(self, metrics: OcrRunMetrics, title: str, console: "Console") -> None:
        self._metrics = metrics
        self._progress = Progress(
            TextColumn("[bold]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TextColumn("{task.completed}/{task.total} pages"),
            TimeElapsedColumn(),
        )
        self._task = self._progress.add_task(title, total=1)
        self._live = Live(self._render(), console=console, refresh_per_second=4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ocr-dashboard")

    def _render(self):
        """Build the renderable for the current metrics snapshot."""
        s = self._metrics.snapshot()
        self._progress.update(
            self._task,
            total=max(s["total_pages"], 1),
            completed=s["pages_done"] + s["pages_failed"],
        )
        grid = Table.grid(padding=(0, 3))
        grid.add_column(style="dim"), grid.add_column(), grid.add_column(style="dim"), grid.add_column()
        eta = format_duration(s["eta_seconds"]) if s["eta_seconds"] is not None else "—"
        grid.add_row(
            "Requests/sec", f"{s['requests_per_sec']:.2f}",
            "Active workers", str(s["requests_in_flight"]),
        )
        grid.add_row(
            "Pages/sec", f"{s['pages_per_sec']:.2f}",
            "Queued pages", str(s["pages_remaining"]),
        )
        grid.add_row(
            "Avg page time", f"{s['avg_page_seconds']:.2f}s",
            "ETA", eta,
        )
        grid.add_row(
            "Retries", str(s["retries"]),
            "429 responses", str(s["rate_limited"]),
        )
        grid.add_row(
            "Timeouts", str(s["timeouts"]),
            "Failed pages", str(s["pages_failed"]),
        )
        return Panel(Group(self._progress, grid), title="OCR", border_style="cyan")

    def _loop(self) -> None:
        """Refresh the display until stopped."""
        while not self._stop.wait(0.25):
            self._live.update(self._render())

    def __enter__(self) -> "LiveDashboard":
        self._live.start()
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._live.update(self._render())  # final state
        self._live.stop()


# --- CLI ---------------------------------------------------------------------


def build_settings(args: argparse.Namespace) -> Settings:
    """Materialize Settings from env/.env, then apply CLI overrides on top."""
    overrides: dict = {}
    if args.provider:
        overrides["vision_provider"] = args.provider
    if args.dpi is not None:
        overrides["ocr_dpi"] = args.dpi
    if args.concurrency is not None:
        overrides["max_concurrent_requests"] = args.concurrency
    settings = Settings(**overrides)
    if args.model:  # --model targets whichever provider is active
        field = "openrouter_model" if settings.vision_provider == "openrouter" else "ocr_model"
        settings = settings.model_copy(update={field: args.model})
    return settings


def configure_cli_logging(console: "Console | None") -> None:
    """Route logs through Rich (above the live display) or plain stdout."""
    if console is not None:
        handler = RichHandler(console=console, show_path=False, rich_tracebacks=False)
        logging.basicConfig(
            level=logging.INFO, format="%(message)s", datefmt="[%X]",
            handlers=[handler], force=True,
        )
    else:
        from qalam.core.logging import configure_logging

        configure_logging("INFO")
    # SQL/alembic layers aren't used by the CLI; keep any stray noise down.
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def main() -> None:
    """CLI entrypoint: parse arguments and OCR each input to output/<stem>.md."""
    ap = argparse.ArgumentParser(description="Local Arabic-book OCR (whole-page VLM).")
    ap.add_argument("target", help="PDF, image, or folder")
    ap.add_argument("--provider", choices=["openrouter", "ollama"],
                    help="Vision backend (default: VISION_PROVIDER env, else openrouter)")
    ap.add_argument("--model", help="Model override for the active provider")
    ap.add_argument("--dpi", type=int, help="PDF render DPI (higher=sharper, slower)")
    ap.add_argument("--pages", help="e.g. 1-10 or 3,5,8 (PDF only)")
    ap.add_argument("--concurrency", type=int,
                    help="Max pages transcribed in parallel (default: MAX_CONCURRENT_REQUESTS env, else 3)")
    ap.add_argument("--outdir", default=str(Path(__file__).parent / "output"))
    ap.add_argument("--no-dashboard", action="store_true",
                    help="Disable the live Rich dashboard (plain logs only)")
    args = ap.parse_args()

    use_rich = RICH and not args.no_dashboard and sys.stderr.isatty()
    console = Console(stderr=True) if use_rich else None
    configure_cli_logging(console)

    settings = build_settings(args)
    service = OcrService(settings)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    target = Path(args.target).expanduser()
    if not target.exists():
        sys.exit(f"Not found: {target}")

    model = (settings.openrouter_model if settings.vision_provider == "openrouter"
             else settings.ocr_model)
    print(f"Provider: {settings.vision_provider} | model: {model} | "
          f"concurrency: {settings.max_concurrent_requests}", file=sys.stderr)

    failed_docs = 0
    for src in iter_inputs(target):
        metrics = OcrRunMetrics()
        dashboard = (
            LiveDashboard(metrics, src.name, console) if console is not None else nullcontext()
        )
        t0 = time.time()
        try:
            with dashboard:
                if src.suffix.lower() == ".pdf":
                    text = service.transcribe_pdf(
                        src, pages=page_indices(src, args.pages), metrics=metrics
                    )
                else:
                    text = service.transcribe_image(src, metrics=metrics)
        except OcrError as exc:
            failed_docs += 1
            print(f"!! {src.name} failed: {exc}", file=sys.stderr)
            continue

        out = outdir / (src.stem + ".md")
        out.write_text(text, encoding="utf-8")

        summary = metrics.format_summary()
        if console is not None:
            console.print(Panel(summary, title=src.name, border_style="green"))
        else:
            print(f"\n{summary}\n", file=sys.stderr)
        print(f"--> {out}  ({format_duration(time.time() - t0)} total)", file=sys.stderr)

    if failed_docs:
        sys.exit(f"{failed_docs} document(s) failed")


if __name__ == "__main__":
    main()
