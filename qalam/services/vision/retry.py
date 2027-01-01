"""Retry layer for vision-provider HTTP requests.

Wraps a single HTTP attempt in production-grade retry behavior so one
rate-limited or flaky request never fails a whole OCR job:

  * Retries HTTP 429 and 5xx responses, timeouts, and connection errors.
  * Exponential backoff with randomized jitter between attempts.
  * Honors the ``Retry-After`` response header (seconds or HTTP-date form)
    when the server provides one.
  * Fails fast on non-retryable client errors (400/401/403/…).

Every attempt and its outcome is recorded on the run's
:class:`~qalam.services.metrics.OcrRunMetrics` so retries, 429s, and timeouts
show up in the live display and the final summary.
"""
from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING

import requests
from urllib3.exceptions import LocationValueError

from qalam.core.exceptions import OcrError
from qalam.core.logging import get_logger
from qalam.services.metrics import OcrRunMetrics

if TYPE_CHECKING:
    from qalam.core.rate_limiter import RateLimiter

logger = get_logger(__name__)

# Statuses worth retrying: rate limiting plus transient server-side failures.
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Never sleep longer than this, even if Retry-After asks for more.
_MAX_RETRY_AFTER = 300.0


@dataclass(frozen=True)
class RetryPolicy:
    """Backoff schedule for one logical request."""

    max_attempts: int = 5
    base_delay: float = 1.0  # seconds before the first retry
    max_delay: float = 60.0  # backoff ceiling
    multiplier: float = 2.0  # exponential growth factor


def _retry_after_seconds(response: requests.Response) -> float | None:
    """Parse a Retry-After header (delta-seconds or HTTP-date), if present."""
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def _backoff_delay(policy: RetryPolicy, attempt: int, retry_after: float | None) -> float:
    """Seconds to sleep before retry number `attempt` (1-based).

    Uses the server's Retry-After when given (plus up to 1s of jitter so
    concurrent workers don't stampede back in unison); otherwise exponential
    backoff with "equal jitter" — a random delay in [half, full] of the
    exponential step, which spreads retries out without ever retrying
    aggressively early.
    """
    if retry_after is not None:
        return min(retry_after, _MAX_RETRY_AFTER) + random.uniform(0.0, 1.0)
    step = min(policy.max_delay, policy.base_delay * policy.multiplier ** (attempt - 1))
    return random.uniform(step / 2, step)


def send_with_retries(
    send: Callable[[], requests.Response],
    *,
    policy: RetryPolicy,
    label: str,
    metrics: OcrRunMetrics | None = None,
    rate_limiter: "RateLimiter | None" = None,
    sleep: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """Call `send()` until it returns 2xx, retrying transient failures.

    Args:
        send: Zero-argument callable performing one HTTP attempt.
        policy: Backoff schedule and attempt budget.
        label: Human-readable tag for log lines (e.g. ``"openrouter page 12"``).
        metrics: Optional per-run metrics that record every attempt.
        rate_limiter: Optional global rate limiter. When provided, a token is
            acquired before **every** attempt — including retries, after their
            backoff — so no cloud request (initial or retried) ever bypasses the
            rate cap. When ``None`` (local providers), no throttling occurs.
        sleep: Injectable sleep function (tests pass a recorder).

    Returns:
        The successful (2xx) response.

    Raises:
        OcrError: On a non-retryable HTTP status, or when `policy.max_attempts`
            attempts were exhausted without success.
    """
    last_reason = "unknown error"
    for attempt in range(1, policy.max_attempts + 1):
        retry_after: float | None = None
        rate_limited = False
        timed_out = False

        # Acquire a rate-limiter token before EVERY attempt. On a retry this
        # runs after the backoff sleep below, so the flow is
        # request -> 429 -> backoff -> acquire -> retry: a retry never skips the
        # token. No-op for local providers (rate_limiter is None).
        if rate_limiter is not None:
            rate_limiter.acquire()

        if metrics:
            metrics.attempt_started()
        logger.debug("%s: attempt %d/%d", label, attempt, policy.max_attempts)
        try:
            response = send()
        except requests.Timeout as exc:
            timed_out = True
            last_reason = f"request timed out: {exc}"
        except requests.ConnectionError as exc:
            last_reason = f"connection failed: {exc}"
        except LocationValueError as exc:
            # An unparsable host (urllib3 raises a ValueError): retrying cannot help.
            if metrics:
                metrics.attempt_failed()
            raise OcrError(f"{label}: invalid server address: {exc}") from exc
        else:
            if 200 <= response.status_code < 300:
                if metrics:
                    metrics.attempt_succeeded()
                return response
            if response.status_code not in _RETRYABLE_STATUS:
                # Client-side error (bad key, bad model id, ...): retrying
                # cannot help, so surface it immediately.
                if metrics:
                    metrics.attempt_failed()
                raise OcrError(
                    f"{label}: HTTP {response.status_code}: {response.text[:300]}"
                )
            rate_limited = response.status_code == 429
            retry_after = _retry_after_seconds(response)
            last_reason = f"HTTP {response.status_code}: {response.text[:150]}"

        if attempt >= policy.max_attempts:
            if metrics:
                metrics.attempt_failed(rate_limited=rate_limited, timed_out=timed_out)
            raise OcrError(
                f"{label}: giving up after {policy.max_attempts} attempts; last error: {last_reason}"
            )

        if metrics:
            metrics.attempt_retryable(rate_limited=rate_limited, timed_out=timed_out)
        delay = _backoff_delay(policy, attempt, retry_after)
        logger.warning(
            "%s: attempt %d/%d failed (%s); retrying in %.1fs",
            label, attempt, policy.max_attempts, last_reason, delay,
        )
        sleep(delay)

    raise OcrError(f"{label}: retry loop exited unexpectedly")  # pragma: no cover
