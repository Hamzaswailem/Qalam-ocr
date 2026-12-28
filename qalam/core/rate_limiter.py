"""Global, thread-safe token-bucket rate limiter for cloud vision providers.

Purpose
-------
Cloud OCR providers (OpenRouter today; OpenAI/Gemini/Claude/Groq/… tomorrow)
enforce per-minute request quotas. Firing every page as fast as the worker pool
allows bursts straight past those quotas and earns 429s. This module caps the
*rate* of outgoing cloud requests without touching *concurrency*: the worker
pool keeps rendering and encoding pages at full speed; only the moment a request
is allowed to leave the machine is gated here.

Design
------
* **Token bucket**, not ``sleep``. A bucket holds up to ``capacity`` tokens and
  refills continuously at ``requests_per_minute / 60`` tokens per second. Each
  outgoing request spends one token; :meth:`acquire` blocks only when the bucket
  is empty, and only for exactly as long as it takes one token to refill. This
  permits small bursts (up to ``capacity``) while holding the long-run average
  to the configured rate — the standard, production-grade approach.
* **Global singleton** (:func:`get_rate_limiter`) so every request in the
  process — across all worker threads and both entrypoints (API + CLI) — draws
  from the same bucket. A single global cap is the whole point; a per-provider
  or per-request bucket would not bound the aggregate rate.
* **Thread-safe**: all bucket state is mutated under one lock; the blocking wait
  happens *outside* the lock (compute the deficit, release, sleep, re-check) so
  waiting threads never serialize on each other beyond the token math.
* **Provider-agnostic**: this module knows nothing about OpenRouter or any
  provider. The OCR service decides *whether* to rate-limit (only for cloud
  providers) by choosing to consult :func:`get_rate_limiter` at all; the limiter
  just hands out tokens.

The clock and sleep functions are injectable so tests run deterministically and
instantly without real wall-clock waits.
"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from qalam.core.config import Settings
from qalam.core.logging import get_logger

logger = get_logger(__name__)


class RateLimiter(ABC):
    """Interface for anything that gates the outgoing cloud-request rate."""

    @abstractmethod
    def acquire(self, tokens: int = 1) -> float:
        """Block until ``tokens`` are available, then consume them.

        Returns the number of seconds spent waiting (0.0 if a token was
        immediately available). Callers use the return value only for logging.
        """


class TokenBucketRateLimiter(RateLimiter):
    """A thread-safe token bucket.

    Args:
        requests_per_minute: Long-run average request rate. Must be > 0.
        capacity: Maximum tokens the bucket holds — i.e. the largest burst
            allowed before the average rate applies. Clamped to at least 1.
        monotonic: Injectable monotonic clock (tests pass a fake).
        sleep: Injectable sleep function (tests pass a fake).

    The bucket starts **full** so the first ``capacity`` requests proceed without
    waiting; steady-state requests are then paced to ``requests_per_minute``.
    """

    def __init__(
        self,
        *,
        requests_per_minute: float,
        capacity: int,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be > 0 for a token bucket")
        self._rate = requests_per_minute / 60.0  # tokens per second
        self._capacity = max(1, int(capacity))
        self._tokens = float(self._capacity)  # start full → allow the initial burst
        self._monotonic = monotonic
        self._sleep = sleep
        self._last = monotonic()
        self._lock = threading.Lock()

        interval = 60.0 / requests_per_minute
        logger.info(
            "Rate limiter initialized: requests/minute=%.4g, bucket capacity=%d, "
            "interval=%.2fs/token",
            requests_per_minute,
            self._capacity,
            interval,
        )

    def _refill_locked(self) -> None:
        """Add the tokens accrued since the last check (lock already held)."""
        now = self._monotonic()
        elapsed = now - self._last
        if elapsed > 0:
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._last = now

    def acquire(self, tokens: int = 1) -> float:
        """Consume ``tokens``, blocking until the bucket has enough.

        A request can never need more than ``capacity`` tokens, so a larger
        request is clamped (it simply waits for a full bucket). The wait is
        computed from the current deficit and performed outside the lock so
        other threads can make progress on the token math.
        """
        tokens = min(tokens, self._capacity)
        start = self._monotonic()
        while True:
            with self._lock:
                self._refill_locked()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    break
                deficit = tokens - self._tokens
                wait = deficit / self._rate
            logger.debug("Rate limiter: bucket empty, waiting %.2fs for next token", wait)
            self._sleep(wait)

        waited = self._monotonic() - start
        if waited > 0.01:
            logger.info("Rate limiter: token acquired after waiting %.2fs", waited)
        else:
            logger.debug("Rate limiter: token acquired immediately")
        return waited


# --- Global singleton ---------------------------------------------------------
#
# One bucket per process, shared by every worker thread and both entrypoints.

_INSTANCE: TokenBucketRateLimiter | None = None
_INSTANCE_LOCK = threading.Lock()


def get_rate_limiter(settings: Settings) -> RateLimiter | None:
    """Return the process-wide rate limiter, or ``None`` if disabled.

    Rate limiting is disabled (returns ``None``) when
    ``settings.requests_per_minute <= 0``. Otherwise a single
    :class:`TokenBucketRateLimiter` is created on first use and reused for the
    life of the process. The bucket capacity defaults to
    ``max_concurrent_requests`` (so one full batch of workers can fire before
    throttling) unless ``rate_limit_burst`` is set.

    The limiter is built once from the first call's settings; later configuration
    changes require :func:`reset_rate_limiter` (used by tests).
    """
    global _INSTANCE
    if settings.requests_per_minute <= 0:
        return None  # feature disabled — no throttling at all
    if _INSTANCE is None:
        with _INSTANCE_LOCK:
            if _INSTANCE is None:
                capacity = settings.rate_limit_burst or max(1, settings.max_concurrent_requests)
                _INSTANCE = TokenBucketRateLimiter(
                    requests_per_minute=settings.requests_per_minute,
                    capacity=capacity,
                )
    return _INSTANCE


def reset_rate_limiter() -> None:
    """Discard the cached global limiter so the next call rebuilds it.

    Intended for tests and for picking up reconfigured settings; not used on the
    normal request path.
    """
    global _INSTANCE
    with _INSTANCE_LOCK:
        _INSTANCE = None
