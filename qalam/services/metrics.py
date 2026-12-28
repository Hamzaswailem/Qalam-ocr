"""Per-run OCR metrics.

One :class:`OcrRunMetrics` instance tracks a single transcription run: page
progress, HTTP request outcomes (successes, retries, 429s, timeouts), a rolling
requests-per-second rate, and derived figures (percent done, average page time,
ETA). It is written to concurrently by the page worker threads and the retry
layer, and read by whoever is displaying progress (the CLI's live dashboard,
the API's log lines) — hence every mutation and snapshot takes the same lock.

Terminology used by the counters:

  * A **request** is one HTTP attempt against the vision provider.
  * A *retryable* attempt (429, 5xx, timeout, connection error that will be
    retried) counts toward ``retries``/``rate_limited``/``timeouts`` — not
    toward ``requests_failed``, which is reserved for *permanent* failures.
  * A **page** is done when its Markdown was produced, failed when every retry
    was exhausted (or it could not be rendered).
"""
from __future__ import annotations

import threading
import time
from collections import deque


def format_duration(seconds: float) -> str:
    """Render a duration as ``1h 03m``, ``32m 14s``, or ``42.1s``."""
    if seconds < 0:
        return "?"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {secs:02d}s"


class OcrRunMetrics:
    """Thread-safe counters and rates for one OCR run (one document)."""

    def __init__(self, *, rps_window: float = 30.0) -> None:
        self._lock = threading.Lock()
        self._rps_window = rps_window
        self._started_at = time.monotonic()

        # Pages.
        self.total_pages = 0
        self.pages_started = 0
        self.pages_done = 0
        self.pages_failed = 0
        self._page_seconds = 0.0  # summed wall time of finished pages

        # Requests (HTTP attempts against the provider).
        self.requests_sent = 0
        self.requests_ok = 0
        self.requests_failed = 0  # permanent failures only
        self.requests_in_flight = 0
        self.retries = 0
        self.rate_limited = 0  # 429 responses
        self.timeouts = 0

        # Cost (USD). Only cloud providers that report usage accounting populate
        # this; `cost_reported` distinguishes "free/local run" (stays False) from
        # "cloud run that genuinely cost 0".
        self.cost_total = 0.0
        self.cost_reported = False

        # Completion timestamps of recent attempts, for the rolling req/s rate.
        self._recent_requests: deque[float] = deque()

    # --- Recording (called from worker threads) ----------------------------

    def begin_run(self, total_pages: int) -> None:
        """Reset the clock and declare how many pages this run will process."""
        with self._lock:
            self.total_pages = total_pages
            self._started_at = time.monotonic()

    def page_started(self) -> None:
        """A page left the queue and entered the worker pool."""
        with self._lock:
            self.pages_started += 1

    def page_done(self, duration: float) -> None:
        """A page finished successfully after `duration` seconds."""
        with self._lock:
            self.pages_done += 1
            self._page_seconds += duration

    def page_failed(self, duration: float = 0.0) -> None:
        """A page failed permanently (render error or retries exhausted)."""
        with self._lock:
            self.pages_failed += 1
            self._page_seconds += duration

    def attempt_started(self) -> None:
        """An HTTP request is about to be sent."""
        with self._lock:
            self.requests_sent += 1
            self.requests_in_flight += 1

    def attempt_succeeded(self) -> None:
        """The in-flight request returned 2xx."""
        with self._lock:
            self.requests_ok += 1
            self._finish_attempt_locked()

    def attempt_retryable(self, *, rate_limited: bool = False, timed_out: bool = False) -> None:
        """The in-flight request failed transiently and will be retried."""
        with self._lock:
            self.retries += 1
            self.rate_limited += rate_limited
            self.timeouts += timed_out
            self._finish_attempt_locked()

    def attempt_failed(self, *, rate_limited: bool = False, timed_out: bool = False) -> None:
        """The in-flight request failed permanently (no retry follows)."""
        with self._lock:
            self.requests_failed += 1
            self.rate_limited += rate_limited
            self.timeouts += timed_out
            self._finish_attempt_locked()

    def record_cost(self, amount: float) -> None:
        """Add one request's reported inference cost (USD) to the run total."""
        with self._lock:
            self.cost_total += amount
            self.cost_reported = True

    def _finish_attempt_locked(self) -> None:
        """Common bookkeeping when any attempt completes (lock already held)."""
        self.requests_in_flight = max(0, self.requests_in_flight - 1)
        now = time.monotonic()
        self._recent_requests.append(now)
        cutoff = now - self._rps_window
        while self._recent_requests and self._recent_requests[0] < cutoff:
            self._recent_requests.popleft()

    # --- Derived figures ----------------------------------------------------

    @property
    def elapsed(self) -> float:
        """Seconds since :meth:`begin_run` (or construction)."""
        return time.monotonic() - self._started_at

    def _requests_per_sec_locked(self) -> float:
        """Rolling attempts/second over the recent window (lock already held)."""
        window = min(self._rps_window, max(self.elapsed, 1e-6))
        now = time.monotonic()
        cutoff = now - self._rps_window
        recent = sum(1 for t in self._recent_requests if t >= cutoff)
        return recent / window if window > 0 else 0.0

    def snapshot(self) -> dict:
        """Return a consistent point-in-time view of every metric.

        This is the single read API: displays and log lines build themselves
        from this dict instead of reading counters piecemeal (which could tear
        across concurrent updates).
        """
        with self._lock:
            elapsed = self.elapsed
            finished = self.pages_done + self.pages_failed
            remaining = max(0, self.total_pages - finished)
            pages_per_sec = finished / elapsed if elapsed > 0 else 0.0
            eta = remaining / pages_per_sec if pages_per_sec > 0 else None
            return {
                "total_pages": self.total_pages,
                "pages_started": self.pages_started,
                "pages_done": self.pages_done,
                "pages_failed": self.pages_failed,
                "pages_remaining": remaining,
                "percent": (finished / self.total_pages * 100) if self.total_pages else 0.0,
                "avg_page_seconds": (self._page_seconds / finished) if finished else 0.0,
                "requests_sent": self.requests_sent,
                "requests_ok": self.requests_ok,
                "requests_failed": self.requests_failed,
                "requests_in_flight": self.requests_in_flight,
                "retries": self.retries,
                "rate_limited": self.rate_limited,
                "timeouts": self.timeouts,
                "requests_per_sec": self._requests_per_sec_locked(),
                "pages_per_sec": pages_per_sec,
                "elapsed": elapsed,
                "eta_seconds": eta,
                "cost_total": self.cost_total,
                "cost_reported": self.cost_reported,
            }

    def format_summary(self) -> str:
        """Render the end-of-run statistics block (requests, retries, timing)."""
        s = self.snapshot()
        avg_rps = s["requests_sent"] / s["elapsed"] if s["elapsed"] > 0 else 0.0
        return "\n".join(
            [
                "OCR finished",
                "",
                f"Total pages:          {s['total_pages']}",
                f"Completed:            {s['pages_done']}",
                f"Failed:               {s['pages_failed']}",
                "",
                f"Elapsed time:         {format_duration(s['elapsed'])}",
                f"Average page time:    {s['avg_page_seconds']:.2f}s",
                f"Average requests/sec: {avg_rps:.2f}",
                "",
                f"Requests sent:        {s['requests_sent']}",
                f"Successful requests:  {s['requests_ok']}",
                f"Failed requests:      {s['requests_failed']}",
                f"Retries:              {s['retries']}",
                f"429 responses:        {s['rate_limited']}",
                f"Timeouts:             {s['timeouts']}",
            ]
        )
