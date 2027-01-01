"""Tests for the vision-provider layer: factory, OpenRouter client, retries,
metrics, and the OCR pipeline's bounded page concurrency."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import fitz
import pytest

from qalam.core.config import Settings
from qalam.core.exceptions import OcrError
from qalam.services.metrics import OcrRunMetrics, format_duration
from qalam.services.ocr_service import OcrService
from qalam.services.vision import OllamaProvider, OpenRouterProvider, create_vision_provider
from qalam.services.vision.retry import RetryPolicy, send_with_retries


# --- Test doubles -------------------------------------------------------------


@dataclass
class FakeResponse:
    """Just enough of `requests.Response` for the retry layer and providers."""

    status_code: int = 200
    payload: dict | None = None
    headers: dict = field(default_factory=dict)
    text: str = ""

    def json(self) -> dict:
        return self.payload or {}


class FakeSession:
    """Records post() calls and plays back a scripted list of responses."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def post(self, url, *, json=None, timeout=None) -> FakeResponse:
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        return self.responses.pop(0)


def _openrouter_settings(tmp_path, **overrides) -> Settings:
    return Settings(
        storage_dir=tmp_path,
        vision_provider="openrouter",
        openrouter_api_key="test-key",
        retry_base_delay=0.0,  # no real sleeping in tests
        **overrides,
    )


# --- Provider factory ----------------------------------------------------------


def test_factory_selects_openrouter(tmp_path):
    provider = create_vision_provider(_openrouter_settings(tmp_path))
    assert isinstance(provider, OpenRouterProvider)


def test_factory_selects_ollama(tmp_path):
    provider = create_vision_provider(Settings(storage_dir=tmp_path, vision_provider="ollama"))
    assert isinstance(provider, OllamaProvider)


def test_openrouter_requires_api_key(tmp_path):
    settings = Settings(storage_dir=tmp_path, vision_provider="openrouter", openrouter_api_key="")
    with pytest.raises(OcrError, match="OPENROUTER_API_KEY"):
        create_vision_provider(settings)


def test_vision_provider_env_aliases(tmp_path, monkeypatch):
    """The bare env names from the spec (no OCR_ prefix) are honored."""
    monkeypatch.setenv("VISION_PROVIDER", "ollama")
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")
    monkeypatch.setenv("MAX_CONCURRENT_REQUESTS", "7")
    settings = Settings(storage_dir=tmp_path)
    assert settings.vision_provider == "ollama"
    assert settings.openrouter_api_key == "from-env"
    assert settings.max_concurrent_requests == 7


# --- OpenRouter provider --------------------------------------------------------


def test_openrouter_builds_chat_payload_and_parses_content(tmp_path):
    provider = OpenRouterProvider(_openrouter_settings(tmp_path))
    session = FakeSession(
        [FakeResponse(payload={"choices": [{"message": {"content": "  # نص  "}}]})]
    )
    provider._session = session

    result = provider.transcribe("PROMPT", "QUJD")

    assert result == "# نص"
    call = session.calls[0]
    assert call["url"] == "https://openrouter.ai/api/v1/chat/completions"
    body = call["json"]
    assert body["model"] == "qwen/qwen3-vl-235b-a22b-instruct"
    assert body["temperature"] == 0.0
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "PROMPT"}
    assert content[1]["image_url"]["url"] == "data:image/png;base64,QUJD"


def test_openrouter_rejects_error_body_with_200(tmp_path):
    """OpenRouter can return HTTP 200 whose body is an error object."""
    provider = OpenRouterProvider(_openrouter_settings(tmp_path))
    provider._session = FakeSession(
        [FakeResponse(payload={"error": {"message": "upstream exploded"}})]
    )
    with pytest.raises(OcrError, match="upstream exploded"):
        provider.transcribe("PROMPT", "QUJD")


def test_openrouter_requests_usage_accounting_and_records_cost(tmp_path):
    """The payload asks for usage accounting and reported cost feeds metrics."""
    provider = OpenRouterProvider(_openrouter_settings(tmp_path))
    provider._session = session = FakeSession(
        [
            FakeResponse(
                payload={
                    "choices": [{"message": {"content": "نص"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0123},
                }
            )
        ]
    )
    metrics = OcrRunMetrics()

    result = provider.transcribe("PROMPT", "QUJD", metrics=metrics)

    assert result == "نص"
    assert session.calls[0]["json"]["usage"] == {"include": True}
    snap = metrics.snapshot()
    assert snap["cost_reported"] is True
    assert snap["cost_total"] == pytest.approx(0.0123)


def test_openrouter_missing_usage_leaves_cost_unreported(tmp_path):
    """A response without usage accounting must not fabricate a cost."""
    provider = OpenRouterProvider(_openrouter_settings(tmp_path))
    provider._session = FakeSession(
        [FakeResponse(payload={"choices": [{"message": {"content": "نص"}}]})]
    )
    metrics = OcrRunMetrics()
    provider.transcribe("PROMPT", "QUJD", metrics=metrics)
    snap = metrics.snapshot()
    assert snap["cost_reported"] is False
    assert snap["cost_total"] == 0.0


# --- Retry layer ----------------------------------------------------------------


def _policy(**overrides) -> RetryPolicy:
    defaults = dict(max_attempts=4, base_delay=1.0, max_delay=60.0)
    defaults.update(overrides)
    return RetryPolicy(**defaults)


def test_retry_recovers_from_429_and_respects_retry_after():
    responses = iter(
        [
            FakeResponse(status_code=429, headers={"Retry-After": "7"}),
            FakeResponse(status_code=429),
            FakeResponse(status_code=200, payload={"ok": True}),
        ]
    )
    sleeps: list[float] = []
    metrics = OcrRunMetrics()

    response = send_with_retries(
        lambda: next(responses),
        policy=_policy(),
        label="test",
        metrics=metrics,
        sleep=sleeps.append,
    )

    assert response.status_code == 200
    # First delay honors Retry-After: 7 (+ up to 1s jitter).
    assert 7.0 <= sleeps[0] <= 8.0
    assert metrics.retries == 2
    assert metrics.rate_limited == 2
    assert metrics.requests_sent == 3
    assert metrics.requests_ok == 1
    assert metrics.requests_failed == 0  # transient failures are not permanent


def test_retry_backoff_grows_exponentially_with_jitter():
    responses = iter([FakeResponse(status_code=503)] * 3 + [FakeResponse(status_code=200)])
    sleeps: list[float] = []

    send_with_retries(
        lambda: next(responses),
        policy=_policy(base_delay=2.0, multiplier=2.0),
        label="test",
        sleep=sleeps.append,
    )

    # Equal jitter: each delay lands in [step/2, step] for steps 2s, 4s, 8s.
    assert 1.0 <= sleeps[0] <= 2.0
    assert 2.0 <= sleeps[1] <= 4.0
    assert 4.0 <= sleeps[2] <= 8.0


def test_retry_handles_timeouts():
    import requests

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.Timeout("too slow")
        return FakeResponse(status_code=200)

    metrics = OcrRunMetrics()
    send_with_retries(flaky, policy=_policy(), label="test", metrics=metrics, sleep=lambda s: None)
    assert metrics.timeouts == 1
    assert metrics.retries == 1


def test_retry_fails_fast_on_client_error():
    metrics = OcrRunMetrics()
    with pytest.raises(OcrError, match="HTTP 401"):
        send_with_retries(
            lambda: FakeResponse(status_code=401, text="bad key"),
            policy=_policy(),
            label="test",
            metrics=metrics,
            sleep=lambda s: None,
        )
    assert metrics.requests_sent == 1  # no retry on non-retryable status
    assert metrics.requests_failed == 1


def test_retry_gives_up_after_max_attempts():
    metrics = OcrRunMetrics()
    with pytest.raises(OcrError, match="giving up after 3 attempts"):
        send_with_retries(
            lambda: FakeResponse(status_code=429),
            policy=_policy(max_attempts=3),
            label="test",
            metrics=metrics,
            sleep=lambda s: None,
        )
    assert metrics.requests_sent == 3
    assert metrics.retries == 2
    assert metrics.requests_failed == 1


# --- Metrics ---------------------------------------------------------------------


def test_metrics_snapshot_and_summary():
    metrics = OcrRunMetrics()
    metrics.begin_run(4)
    metrics.page_started()
    metrics.attempt_started()
    metrics.attempt_succeeded()
    metrics.page_done(2.0)

    snap = metrics.snapshot()
    assert snap["total_pages"] == 4
    assert snap["pages_done"] == 1
    assert snap["pages_remaining"] == 3
    assert snap["percent"] == 25.0
    assert snap["avg_page_seconds"] == 2.0
    assert snap["eta_seconds"] is not None

    summary = metrics.format_summary()
    assert "Total pages:          4" in summary
    assert "Completed:            1" in summary
    assert "Successful requests:  1" in summary


def test_format_duration():
    assert format_duration(42.13) == "42.1s"
    assert format_duration(1934) == "32m 14s"
    assert format_duration(3780) == "1h 03m"


# --- Pipeline concurrency ----------------------------------------------------------


class GaugeProvider:
    """Fake provider that records the peak number of concurrent transcribe calls."""

    name = "gauge"

    def __init__(self, delay: float = 0.03) -> None:
        self._delay = delay
        self._lock = threading.Lock()
        self._active = 0
        self.peak = 0
        self.calls = 0

    def transcribe(self, prompt, image_b64, *, metrics=None, rate_limiter=None) -> str:
        with self._lock:
            self._active += 1
            self.calls += 1
            self.peak = max(self.peak, self._active)
        time.sleep(self._delay)
        with self._lock:
            self._active -= 1
        return f"content-{self.calls}"


def _pdf_with_pages(tmp_path, n: int):
    doc = fitz.open()
    for i in range(n):
        page = doc.new_page()
        # Non-blank: the blank-page short-circuit in OcrService.transcribe_pdf
        # would otherwise skip these pages before the provider is ever called.
        page.insert_text((72, 72), f"Page {i + 1} content")
    path = tmp_path / "multi.pdf"
    doc.save(path)
    doc.close()
    return path


def test_transcribe_pdf_bounds_concurrency_and_orders_pages(tmp_path):
    settings = Settings(storage_dir=tmp_path, max_concurrent_requests=2)
    provider = GaugeProvider()
    service = OcrService(settings, provider=provider)
    pdf = _pdf_with_pages(tmp_path, 6)

    progress: list[tuple[int, int]] = []
    markdown = service.transcribe_pdf(pdf, progress_cb=lambda d, t: progress.append((d, t)))

    assert provider.calls == 6
    assert provider.peak <= 2  # bounded by max_concurrent_requests
    # Output is in page order regardless of completion order.
    positions = [markdown.index(f"<!-- page {n} -->") for n in range(1, 7)]
    assert positions == sorted(positions)
    # Progress was monotonic and complete.
    assert progress == [(i, 6) for i in range(1, 7)]


class FlakyProvider:
    """Fails a specific page permanently; succeeds elsewhere."""

    name = "flaky"

    def __init__(self, fail_on_call: int) -> None:
        self._fail_on = fail_on_call
        self._lock = threading.Lock()
        self._calls = 0

    def transcribe(self, prompt, image_b64, *, metrics=None, rate_limiter=None) -> str:
        with self._lock:
            self._calls += 1
            call = self._calls
        if call == self._fail_on:
            raise OcrError("page exploded")
        return "ok"


def test_single_failed_page_does_not_fail_the_document(tmp_path):
    settings = Settings(storage_dir=tmp_path, max_concurrent_requests=1)
    service = OcrService(settings, provider=FlakyProvider(fail_on_call=2))
    pdf = _pdf_with_pages(tmp_path, 3)
    metrics = OcrRunMetrics()

    markdown = service.transcribe_pdf(pdf, metrics=metrics)

    assert "<!-- page 1 -->" in markdown
    assert "<!-- page 2 — OCR FAILED: page exploded -->" in markdown
    assert "<!-- page 3 -->" in markdown
    assert metrics.pages_done == 2
    assert metrics.pages_failed == 1


class AlwaysFailingProvider:
    name = "broken"

    def transcribe(self, prompt, image_b64, *, metrics=None, rate_limiter=None) -> str:
        raise OcrError("provider down")


def test_all_pages_failing_raises(tmp_path):
    settings = Settings(storage_dir=tmp_path, max_concurrent_requests=2)
    service = OcrService(settings, provider=AlwaysFailingProvider())
    pdf = _pdf_with_pages(tmp_path, 2)

    with pytest.raises(OcrError, match="all 2 page"):
        service.transcribe_pdf(pdf)


class AlwaysFailingProvider:
    name = "always-failing"

    def transcribe(self, prompt, image_b64, *, metrics=None, rate_limiter=None) -> str:
        raise OcrError("HTTP 404: model deprecated")


def test_document_fails_when_every_non_blank_page_failed(tmp_path):
    """Blank pages are not successes: a book whose every content page failed must
    fail, not complete with Markdown made only of placeholders."""
    doc = fitz.open()
    for i in range(3):
        page = doc.new_page()
        if i != 1:  # page 2 stays blank
            page.insert_text((72, 72), f"Page {i + 1} content")
    pdf = tmp_path / "with-blank.pdf"
    doc.save(pdf)
    doc.close()
    service = OcrService(Settings(storage_dir=tmp_path, max_concurrent_requests=1), provider=AlwaysFailingProvider())

    with pytest.raises(OcrError, match=r"all 2 page\(s\) .*1 blank page"):
        service.transcribe_pdf(pdf)


def test_blank_only_document_still_completes(tmp_path):
    doc = fitz.open()
    doc.new_page()
    pdf = tmp_path / "blank.pdf"
    doc.save(pdf)
    doc.close()
    service = OcrService(Settings(storage_dir=tmp_path), provider=AlwaysFailingProvider())

    assert "<!-- page 1 — blank -->" in service.transcribe_pdf(pdf)


# --- Model fixed at upload -----------------------------------------------------


def test_openrouter_transcribe_uses_model_override(tmp_path):
    """A per-call model replaces OPENROUTER_MODEL in the payload; no override keeps it."""
    provider = OpenRouterProvider(_openrouter_settings(tmp_path))
    provider._session = session = FakeSession(
        [
            FakeResponse(payload={"choices": [{"message": {"content": "# a"}}]}),
            FakeResponse(payload={"choices": [{"message": {"content": "# b"}}]}),
        ]
    )

    provider.transcribe("PROMPT", "QUJD", model="qwen/qwen3-vl-8b-instruct")
    provider.transcribe("PROMPT", "QUJD")

    assert session.calls[0]["json"]["model"] == "qwen/qwen3-vl-8b-instruct"
    assert session.calls[1]["json"]["model"] == "qwen/qwen3-vl-235b-a22b-instruct"


from qalam.services.vision.base import VisionProvider  # noqa: E402


class ModelRecordingProvider(VisionProvider):
    """Records the keyword arguments each page call received."""

    name = "recording"

    def __init__(self) -> None:
        self.kwargs: list[dict] = []
        self._lock = threading.Lock()

    def transcribe(self, prompt, image_b64, **kwargs) -> str:
        with self._lock:
            self.kwargs.append(dict(kwargs))
        return "page"


def test_transcribe_pdf_passes_model_override_to_every_page(tmp_path):
    """R8: `transcribe_pdf(model=...)` reaches every page; without it the kwarg is not sent."""
    provider = ModelRecordingProvider()
    service = OcrService(Settings(storage_dir=tmp_path), provider=provider)
    pdf = _pdf_with_pages(tmp_path, 3)

    service.transcribe_pdf(pdf, model="qwen/qwen3-vl-8b-instruct")
    assert [k.get("model") for k in provider.kwargs] == ["qwen/qwen3-vl-8b-instruct"] * 3

    provider.kwargs.clear()
    service.transcribe_pdf(pdf)
    assert len(provider.kwargs) == 3
    assert all("model" not in k for k in provider.kwargs)


# --- local-api-switch: characterization + new behaviour -------------------------


def test_openrouter_golden_payload_and_headers(tmp_path):
    """Pins today's exact OpenRouter request so refactors cannot change it."""
    provider = OpenRouterProvider(_openrouter_settings(tmp_path))
    session = FakeSession([FakeResponse(payload={"choices": [{"message": {"content": "x"}}]})])
    headers = dict(provider._session.headers)
    provider._session = session
    provider.transcribe("PROMPT", "QUJD")
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["X-Title"] == "Qalam OCR"
    call = session.calls[0]
    assert call["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert call["timeout"] == 600
    assert call["json"] == {
        "model": "qwen/qwen3-vl-235b-a22b-instruct",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "PROMPT"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 4000,
        "usage": {"include": True},
    }


def test_openrouter_missing_key_message_E1(tmp_path):
    from qalam.core.exceptions import VisionConfigError

    settings = Settings(storage_dir=tmp_path, openrouter_api_key="")
    with pytest.raises(VisionConfigError) as info:
        OpenRouterProvider(settings)
    assert info.value.env_var == "OPENROUTER_API_KEY"
    assert "OPENROUTER_API_KEY=" in info.value.message
    assert "QALAM_LOCAL=on" in info.value.message


def test_openrouter_check_ready_no_network(tmp_path, monkeypatch):
    import requests

    def boom(*a, **k):  # pragma: no cover - must not be called
        raise AssertionError("network used")

    monkeypatch.setattr(requests.Session, "request", boom)
    provider = OpenRouterProvider(_openrouter_settings(tmp_path))
    assert provider.check_ready() == "qwen/qwen3-vl-235b-a22b-instruct"
    assert provider.check_ready("other/model") == "other/model"


class ProbeSession:
    """Fake session with get() (readiness probe) and post() (page request)."""

    def __init__(self, post_responses=None, get_response=None, get_error=None) -> None:
        self.post_responses = list(post_responses or [])
        self.get_response = get_response
        self.get_error = get_error
        self.posts: list[dict] = []
        self.gets: list[dict] = []

    def post(self, url, *, json=None, timeout=None, **kw):
        self.posts.append({"url": url, "json": json, "timeout": timeout, **kw})
        return self.post_responses.pop(0)

    def get(self, url, *, timeout=None, **kw):
        self.gets.append({"url": url, "timeout": timeout, **kw})
        if self.get_error is not None:
            raise self.get_error
        return self.get_response


def test_ollama_legacy_golden_request(tmp_path):
    """Pins today's Ollama request (legacy VISION_PROVIDER=ollama, nothing else)."""
    from qalam.services.vision.ollama import _MODEL_OPTIONS

    provider = OllamaProvider(Settings(storage_dir=tmp_path, vision_provider="ollama"))
    session = ProbeSession([FakeResponse(payload={"response": " # hi "})])
    provider._session = session
    assert provider.transcribe("PROMPT", "QUJD") == "# hi"
    call = session.posts[0]
    assert call["url"] == "http://localhost:11434/api/generate"
    assert call["timeout"] == 600
    assert call["json"] == {
        "model": "qwen2.5vl:7b",
        "prompt": "PROMPT",
        "images": ["QUJD"],
        "stream": False,
        "options": _MODEL_OPTIONS,
    }
    assert _MODEL_OPTIONS == {
        "temperature": 0.0, "num_ctx": 8192, "repeat_penalty": 1.3,
        "repeat_last_n": 256, "num_predict": 2000,
    }


def test_ollama_local_on_only_defaults(tmp_path):
    """Scenario 2: QALAM_LOCAL=on and nothing else -> Ollama defaults."""
    settings = Settings(storage_dir=tmp_path, local="on", retry_base_delay=0.0)
    provider = OllamaProvider(settings)
    assert isinstance(provider, OllamaProvider)
    session = ProbeSession([FakeResponse(payload={"response": "ok"})])
    provider._session = session
    provider.transcribe("P", "QUJD")
    assert session.posts[0]["url"] == "http://localhost:11434/api/generate"
    assert session.posts[0]["json"]["model"] == "qwen2.5vl:7b"


def test_ollama_check_ready_refused_E5(tmp_path):
    import requests

    from qalam.core.exceptions import LocalServerUnavailableError

    settings = Settings(storage_dir=tmp_path, local="on", local_url="http://gpu-box:11434")
    provider = OllamaProvider(settings)
    provider._session = ProbeSession(get_error=requests.ConnectionError("refused"))
    with pytest.raises(LocalServerUnavailableError) as info:
        provider.check_ready()
    assert info.value.env_var == "QALAM_LOCAL_URL"
    assert "http://gpu-box:11434" in info.value.message
    assert "QALAM_LOCAL_URL=" in info.value.message
    assert "host.docker.internal" not in info.value.message  # not a localhost address


def test_ollama_check_ready_localhost_gets_docker_hint(tmp_path):
    import requests

    from qalam.core.exceptions import LocalServerUnavailableError

    provider = OllamaProvider(Settings(storage_dir=tmp_path, local="on"))
    provider._session = ProbeSession(get_error=requests.Timeout("slow"))
    with pytest.raises(LocalServerUnavailableError) as info:
        provider.check_ready()
    assert "host.docker.internal" in info.value.message


def test_ollama_check_ready_any_http_status_ok(tmp_path):
    provider = OllamaProvider(Settings(storage_dir=tmp_path, local="on"))
    session = ProbeSession(get_response=FakeResponse(status_code=404))
    provider._session = session
    assert provider.check_ready() == "qwen2.5vl:7b"
    assert provider.check_ready("custom:1b") == "custom:1b"
    assert session.gets[0]["url"] == "http://localhost:11434/api/version"
    assert session.gets[0]["timeout"] == 5
