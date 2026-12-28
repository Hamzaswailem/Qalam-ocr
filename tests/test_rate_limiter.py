"""Tests for the global token-bucket rate limiter and its wiring.

Covers three layers:
  * the :class:`TokenBucketRateLimiter` algorithm (deterministic, fake clock);
  * the :func:`get_rate_limiter` singleton/enable-disable behavior;
  * integration — the retry layer acquires a token per attempt (incl. retries),
    and the OCR service throttles cloud providers only, never local ones.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import fitz
import pytest

from qalam.core.config import Settings
from qalam.core.rate_limiter import (
    RateLimiter,
    TokenBucketRateLimiter,
    get_rate_limiter,
    reset_rate_limiter,
)
from qalam.services import ocr_service
from qalam.services.ocr_service import OcrService
from qalam.services.vision.base import VisionProvider
from qalam.services.vision.retry import RetryPolicy, send_with_retries


# --- Deterministic clock ------------------------------------------------------


class FakeClock:
    """A controllable monotonic clock; ``sleep`` advances virtual time."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)


def _bucket(requests_per_minute=60.0, capacity=3) -> tuple[TokenBucketRateLimiter, FakeClock]:
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(
        requests_per_minute=requests_per_minute,
        capacity=capacity,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )
    return limiter, clock


# --- Token bucket algorithm ---------------------------------------------------


def test_initial_burst_is_free_up_to_capacity():
    """The bucket starts full: the first `capacity` acquires never wait."""
    limiter, clock = _bucket(requests_per_minute=60.0, capacity=3)
    assert [limiter.acquire() for _ in range(3)] == [0.0, 0.0, 0.0]
    assert clock.now == 0.0  # no virtual time elapsed


def test_throttles_after_burst_at_configured_rate():
    """Once drained, each further token takes interval = 60/rpm seconds."""
    limiter, clock = _bucket(requests_per_minute=60.0, capacity=1)  # 1 token/sec
    limiter.acquire()  # spends the initial token, no wait
    waited = limiter.acquire()  # bucket empty -> must wait ~1s for one token
    assert waited == pytest.approx(1.0, abs=1e-6)
    assert clock.now == pytest.approx(1.0, abs=1e-6)


def test_average_rate_is_respected_over_many_requests():
    """N requests past the burst take (N-1)*interval of virtual time."""
    limiter, clock = _bucket(requests_per_minute=120.0, capacity=1)  # 0.5s/token
    for _ in range(5):
        limiter.acquire()
    # 1 free (initial) + 4 paced at 0.5s each = 2.0s total.
    assert clock.now == pytest.approx(2.0, abs=1e-6)


def test_bucket_refills_continuously_over_idle_time():
    """Tokens accrue while idle, up to capacity — enabling the next burst."""
    limiter, clock = _bucket(requests_per_minute=60.0, capacity=2)
    limiter.acquire()
    limiter.acquire()  # bucket now empty
    clock.now += 2.0  # idle 2s -> refills 2 tokens (capped at capacity=2)
    assert limiter.acquire() == 0.0
    assert limiter.acquire() == 0.0  # both refilled tokens available, no wait


def test_refill_is_capped_at_capacity():
    """Idling far longer than capacity does not let the bucket overflow."""
    limiter, clock = _bucket(requests_per_minute=60.0, capacity=2)
    limiter.acquire()
    limiter.acquire()
    clock.now += 100.0  # would be 100 tokens uncapped
    limiter.acquire()  # free
    limiter.acquire()  # free
    waited = limiter.acquire()  # only capacity(2) accrued -> 3rd must wait
    assert waited == pytest.approx(1.0, abs=1e-6)


def test_request_larger_than_capacity_is_clamped():
    """Asking for more than capacity waits for a full bucket, not forever."""
    limiter, clock = _bucket(requests_per_minute=60.0, capacity=2)
    # Drain, then ask for 5 tokens: clamped to capacity(2) => wait for 2 tokens.
    limiter.acquire()
    limiter.acquire()
    waited = limiter.acquire(tokens=5)
    assert waited == pytest.approx(2.0, abs=1e-6)


def test_rejects_non_positive_rate():
    with pytest.raises(ValueError):
        TokenBucketRateLimiter(requests_per_minute=0, capacity=1)


# --- Thread safety ------------------------------------------------------------


def test_thread_safe_under_concurrent_acquire():
    """Many threads sharing one bucket all complete and honor the average rate.

    Uses the real clock (fast: 100 tokens/sec) so the concurrency is genuine.
    """
    limiter = TokenBucketRateLimiter(requests_per_minute=6000.0, capacity=1)  # 100/s
    n = 12
    done = []
    done_lock = threading.Lock()

    def worker():
        limiter.acquire()
        with done_lock:
            done.append(1)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    import time

    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    elapsed = time.monotonic() - start

    assert sum(done) == n  # every thread got exactly one token, none deadlocked
    # 1 free + (n-1) paced at 0.01s each; allow generous slack for scheduling.
    assert elapsed >= (n - 1) * 0.01 * 0.5


# --- get_rate_limiter singleton / enable-disable ------------------------------


def test_get_rate_limiter_returns_none_when_disabled(tmp_path):
    settings = Settings(storage_dir=tmp_path, requests_per_minute=0)
    reset_rate_limiter()
    assert get_rate_limiter(settings) is None


def test_get_rate_limiter_is_a_singleton(tmp_path):
    settings = Settings(storage_dir=tmp_path, requests_per_minute=30)
    reset_rate_limiter()
    first = get_rate_limiter(settings)
    second = get_rate_limiter(settings)
    assert first is second and first is not None
    reset_rate_limiter()


def test_capacity_auto_defaults_to_concurrency(tmp_path):
    settings = Settings(
        storage_dir=tmp_path,
        requests_per_minute=60,
        rate_limit_burst=0,  # auto
        max_concurrent_requests=5,
    )
    reset_rate_limiter()
    limiter = get_rate_limiter(settings)
    assert isinstance(limiter, TokenBucketRateLimiter)
    assert limiter._capacity == 5  # auto == max_concurrent_requests
    reset_rate_limiter()


def test_explicit_burst_overrides_auto(tmp_path):
    settings = Settings(
        storage_dir=tmp_path, requests_per_minute=60, rate_limit_burst=2,
        max_concurrent_requests=5,
    )
    reset_rate_limiter()
    limiter = get_rate_limiter(settings)
    assert limiter._capacity == 2
    reset_rate_limiter()


# --- Retry layer acquires per attempt (including retries) ---------------------


@dataclass
class FakeResponse:
    status_code: int = 200
    payload: dict | None = None
    headers: dict = field(default_factory=dict)
    text: str = ""

    def json(self) -> dict:
        return self.payload or {}


class RecordingLimiter(RateLimiter):
    """Counts acquire() calls; never actually waits."""

    def __init__(self) -> None:
        self.acquired = 0

    def acquire(self, tokens: int = 1) -> float:
        self.acquired += 1
        return 0.0


def test_retry_acquires_a_token_before_every_attempt():
    """A 429 then success => two attempts => two token acquisitions.

    Proves requirement 7: after backoff, a retry re-acquires before sending.
    """
    responses = iter([FakeResponse(status_code=429), FakeResponse(status_code=200)])
    limiter = RecordingLimiter()
    send_with_retries(
        lambda: next(responses),
        policy=RetryPolicy(max_attempts=3, base_delay=0.0),
        label="test",
        rate_limiter=limiter,
        sleep=lambda s: None,
    )
    assert limiter.acquired == 2  # one per attempt: initial + the retry


def test_retry_without_limiter_never_acquires():
    """Local providers pass rate_limiter=None -> no throttling at all."""
    send_with_retries(
        lambda: FakeResponse(status_code=200),
        policy=RetryPolicy(max_attempts=2),
        label="test",
        rate_limiter=None,
    )  # no exception, nothing to acquire


# --- OCR service decides who gets throttled -----------------------------------


class RecordingCloudProvider(VisionProvider):
    name = "cloud-rec"
    is_cloud = True

    def __init__(self) -> None:
        self.received: list = []

    def transcribe(self, prompt, image_b64, *, metrics=None, rate_limiter=None) -> str:
        self.received.append(rate_limiter)
        if rate_limiter is not None:
            rate_limiter.acquire()
        return "ok"


class RecordingLocalProvider(VisionProvider):
    name = "local-rec"
    is_cloud = False

    def __init__(self) -> None:
        self.received: list = []

    def transcribe(self, prompt, image_b64, *, metrics=None, rate_limiter=None) -> str:
        self.received.append(rate_limiter)
        return "ok"


def _pdf(tmp_path, n):
    doc = fitz.open()
    for i in range(n):
        page = doc.new_page()
        # Non-blank: the blank-page short-circuit in OcrService.transcribe_pdf
        # would otherwise skip these pages before the provider is ever called.
        page.insert_text((72, 72), f"Page {i + 1} content")
    path = tmp_path / "doc.pdf"
    doc.save(path)
    doc.close()
    return path


def test_service_passes_limiter_to_cloud_provider(tmp_path, monkeypatch):
    limiter = RecordingLimiter()
    consulted: list = []
    monkeypatch.setattr(
        ocr_service, "get_rate_limiter", lambda s: consulted.append(s) or limiter
    )
    settings = Settings(storage_dir=tmp_path, requests_per_minute=60, max_concurrent_requests=2)
    provider = RecordingCloudProvider()
    service = OcrService(settings, provider=provider)

    service.transcribe_pdf(_pdf(tmp_path, 3))

    assert consulted, "cloud provider should consult the global limiter"
    assert all(r is limiter for r in provider.received)  # limiter forwarded to every page
    assert limiter.acquired == 3  # one token per page


def test_service_never_rate_limits_local_provider(tmp_path, monkeypatch):
    consulted: list = []
    monkeypatch.setattr(ocr_service, "get_rate_limiter", lambda s: consulted.append(s))
    settings = Settings(storage_dir=tmp_path, requests_per_minute=60, max_concurrent_requests=2)
    provider = RecordingLocalProvider()
    service = OcrService(settings, provider=provider)

    service.transcribe_pdf(_pdf(tmp_path, 3))

    assert consulted == []  # limiter never even consulted for a local provider
    assert all(r is None for r in provider.received)
