"""Tests for the local/API switch: settings, error classes, target resolution, factory."""
from __future__ import annotations

import os

import pytest

from qalam.core.config import Settings, is_set
from qalam.core.exceptions import (
    LocalModelUnavailableError,
    LocalServerUnavailableError,
    OcrError,
    VisionConfigError,
    VisionUnavailableError,
)


# --- Step 1: settings fields, error classes, isolation -------------------------


def test_local_env_vars_reach_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("QALAM_LOCAL", "on")
    monkeypatch.setenv("QALAM_LOCAL_SERVER", "lmstudio")
    monkeypatch.setenv("QALAM_LOCAL_URL", "http://gpu:1234")
    monkeypatch.setenv("QALAM_LOCAL_MODEL", "some-model")
    s = Settings(storage_dir=tmp_path)
    assert (s.local, s.local_server, s.local_url, s.local_model) == (
        "on", "lmstudio", "http://gpu:1234", "some-model",
    )


def test_bare_LOCAL_is_ignored(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL", "on")
    assert Settings(storage_dir=tmp_path).local is None


@pytest.mark.parametrize("blank", ["", "  "])
def test_blank_local_values_are_not_set(monkeypatch, tmp_path, blank):
    monkeypatch.setenv("QALAM_LOCAL", blank)
    s = Settings(storage_dir=tmp_path)
    assert not is_set(s.local)
    assert not is_set(None)
    assert is_set("on")


def test_error_classes_codes_status_and_ocrerror_subclass():
    expected = {
        VisionUnavailableError: "VISION_UNAVAILABLE",
        VisionConfigError: "VISION_NOT_CONFIGURED",
        LocalServerUnavailableError: "LOCAL_SERVER_UNAVAILABLE",
        LocalModelUnavailableError: "LOCAL_MODEL_UNAVAILABLE",
    }
    for cls, code in expected.items():
        err = cls("boom", env_var="X")
        assert isinstance(err, OcrError)
        assert err.code == code and err.status_code == 503
        assert err.env_var == "X" and err.message == "boom"


def test_conftest_clears_local_env():
    for name in ("QALAM_LOCAL", "QALAM_LOCAL_SERVER", "QALAM_LOCAL_URL", "QALAM_LOCAL_MODEL"):
        assert name not in os.environ


# --- Step 2: target resolution -------------------------------------------------

from qalam.services.vision.target import resolve_vision_target  # noqa: E402


def _s(tmp_path, **kw) -> Settings:
    return Settings(storage_dir=tmp_path, **kw)


@pytest.mark.parametrize(
    "raw,expected",
    [("on", "local"), ("ON", "local"), (" True ", "local"), ("1", "local"),
     ("off", "api"), ("Off", "api"), (" false", "api"), ("0", "api")],
)
def test_switch_parsing(tmp_path, raw, expected):
    assert resolve_vision_target(_s(tmp_path, local=raw)).mode == expected


@pytest.mark.parametrize("raw", ["maybe", "yes"])
def test_bad_switch_raises_E2(tmp_path, raw):
    with pytest.raises(VisionConfigError) as info:
        resolve_vision_target(_s(tmp_path, local=raw))
    assert info.value.env_var == "QALAM_LOCAL"
    assert f"QALAM_LOCAL='{raw}'" in info.value.message
    assert "QALAM_LOCAL=on" in info.value.message and "QALAM_LOCAL=off" in info.value.message


@pytest.mark.parametrize(
    "local,vp,mode,provider,decided_by",
    [
        ("on", "openrouter", "local", "ollama", "QALAM_LOCAL"),
        ("on", "ollama", "local", "ollama", "QALAM_LOCAL"),
        ("off", "openrouter", "api", "openrouter", "QALAM_LOCAL"),
        ("off", "ollama", "api", "openrouter", "QALAM_LOCAL"),
        (None, "ollama", "local", "ollama", "VISION_PROVIDER"),
        (None, "openrouter", "api", "openrouter", "VISION_PROVIDER"),
        ("", "ollama", "local", "ollama", "VISION_PROVIDER"),
    ],
)
def test_precedence_table(tmp_path, local, vp, mode, provider, decided_by):
    t = resolve_vision_target(_s(tmp_path, local=local, vision_provider=vp))
    assert (t.mode, t.provider, t.decided_by) == (mode, provider, decided_by)


def test_default_is_api_openrouter(tmp_path):
    t = resolve_vision_target(_s(tmp_path))
    assert (t.mode, t.provider, t.is_cloud) == ("api", "openrouter", True)


def test_decided_by_override(tmp_path):
    t = resolve_vision_target(_s(tmp_path, local="on"), decided_by_override="command line")
    assert t.decided_by == "command line"


def test_legacy_vision_provider_ollama_runs_local(tmp_path):
    """SC-6: VISION_PROVIDER=ollama with no switch line still runs locally."""
    t = resolve_vision_target(_s(tmp_path, vision_provider="ollama"))
    assert t.mode == "local" and t.provider == "ollama"


def test_explicit_off_overrides_vision_provider_ollama(tmp_path):
    """SC-6: an explicit QALAM_LOCAL=off wins over VISION_PROVIDER=ollama."""
    t = resolve_vision_target(_s(tmp_path, vision_provider="ollama", local="off"))
    assert t.mode == "api" and t.provider == "openrouter"


def test_server_defaults(tmp_path):
    o = resolve_vision_target(_s(tmp_path, local="on"))
    assert (o.provider, o.root_url, o.endpoint, o.model, o.model_auto) == (
        "ollama", "http://localhost:11434", "http://localhost:11434/api/generate",
        "qwen2.5vl:7b", False,
    )
    lm = resolve_vision_target(_s(tmp_path, local="on", local_server="lmstudio"))
    assert (lm.provider, lm.root_url, lm.endpoint, lm.model, lm.model_auto) == (
        "lmstudio", "http://localhost:1234", "http://localhost:1234/v1/chat/completions",
        None, True,
    )


def test_server_name_case_insensitive(tmp_path):
    t = resolve_vision_target(_s(tmp_path, local="on", local_server=" LMStudio "))
    assert t.provider == "lmstudio"


def test_unknown_server_E3_only_in_local_mode(tmp_path):
    with pytest.raises(VisionConfigError) as info:
        resolve_vision_target(_s(tmp_path, local="on", local_server="vllm"))
    assert info.value.env_var == "QALAM_LOCAL_SERVER"
    assert "QALAM_LOCAL_SERVER='vllm'" in info.value.message
    # API mode ignores local settings entirely.
    assert resolve_vision_target(_s(tmp_path, local="off", local_server="vllm")).mode == "api"


def test_legacy_ollama_env_gives_todays_endpoint_and_model(tmp_path):
    """Scenario 5: an old .env keeps today's endpoint and model."""
    t = resolve_vision_target(
        _s(tmp_path, vision_provider="ollama",
           ollama_url="http://gpu:9999/api/generate", ocr_model="llava:7b")
    )
    assert t.endpoint == "http://gpu:9999/api/generate"
    assert t.root_url == "http://gpu:9999"
    assert t.model == "llava:7b"
    assert t.url_source == "QALAM_OLLAMA_URL" and t.url_var == "QALAM_OLLAMA_URL"
    d = resolve_vision_target(_s(tmp_path, vision_provider="ollama"))
    assert d.url_source == "default" and d.url_var == "QALAM_OLLAMA_URL"


def test_new_url_beats_old(tmp_path):
    t = resolve_vision_target(
        _s(tmp_path, local="on", local_url="http://new:1", local_model="new-m",
           ollama_url="http://old:2/api/generate", ocr_model="old-m")
    )
    assert t.endpoint == "http://new:1/api/generate" and t.model == "new-m"
    assert t.url_source == "QALAM_LOCAL_URL" and t.url_var == "QALAM_LOCAL_URL"


def test_blank_new_falls_back_to_old(tmp_path):
    t = resolve_vision_target(
        _s(tmp_path, local="on", local_url="  ", local_model="",
           ollama_url="http://old:2/api/generate", ocr_model="old-m")
    )
    assert t.endpoint == "http://old:2/api/generate" and t.model == "old-m"


def test_lmstudio_ignores_old_ollama_names(tmp_path):
    t = resolve_vision_target(
        _s(tmp_path, local="on", local_server="lmstudio",
           ollama_url="http://old:2/api/generate", ocr_model="old-m")
    )
    assert t.root_url == "http://localhost:1234" and t.model is None


@pytest.mark.parametrize(
    "server,raw,root",
    [
        ("ollama", "http://h:11434/", "http://h:11434"),
        ("ollama", " http://h:11434/api/generate ", "http://h:11434"),
        ("ollama", "http://h:11434/api", "http://h:11434"),
        ("lmstudio", "http://h:1234/v1", "http://h:1234"),
        ("lmstudio", "https://h/prefix/v1/", "https://h/prefix"),
        ("lmstudio", "http://h:1234", "http://h:1234"),
    ],
)
def test_url_normalization(tmp_path, server, raw, root):
    t = resolve_vision_target(_s(tmp_path, local="on", local_server=server, local_url=raw))
    assert t.root_url == root


@pytest.mark.parametrize("raw", ["localhost:1234", "ftp://h", "http://", "nonsense"])
def test_url_without_scheme_E4(tmp_path, raw):
    with pytest.raises(VisionConfigError) as info:
        resolve_vision_target(_s(tmp_path, local="on", local_server="lmstudio", local_url=raw))
    assert info.value.env_var == "QALAM_LOCAL_URL"
    assert "is not a valid URL" in info.value.message


def test_bad_legacy_ollama_url_E4_names_old_variable(tmp_path):
    with pytest.raises(VisionConfigError) as info:
        resolve_vision_target(_s(tmp_path, vision_provider="ollama", ollama_url="nope"))
    assert info.value.env_var == "QALAM_OLLAMA_URL"


def test_W2_server_ignored_note(tmp_path):
    t = resolve_vision_target(_s(tmp_path, vision_provider="ollama", local_server="lmstudio"))
    assert t.provider == "ollama"
    assert t.notes == (
        "QALAM_LOCAL_SERVER=lmstudio is ignored because QALAM_LOCAL is not set "
        "(VISION_PROVIDER=ollama selects Ollama). Add QALAM_LOCAL=on to use it.",
    )


def test_W2_local_url_used_for_ollama_note(tmp_path):
    t = resolve_vision_target(
        _s(tmp_path, vision_provider="ollama", local_server="lmstudio",
           local_url="http://gpu:1234")
    )
    assert t.root_url == "http://gpu:1234"
    assert len(t.notes) == 1
    assert t.notes[0].startswith("QALAM_LOCAL_URL=http://gpu:1234 is being used for Ollama")
    assert t.notes[0].endswith("Add QALAM_LOCAL=on to use lmstudio.")


def test_describe_never_contains_key(tmp_path):
    s = _s(tmp_path, openrouter_api_key="sk-secret-123")
    for style in ("log", "cli"):
        assert "sk-secret" not in resolve_vision_target(s).describe(s, style=style)
    a = resolve_vision_target(s).describe(s)
    assert a.startswith("mode=api provider=openrouter url=https://openrouter.ai/api/v1 model=")
    assert "rate_limit=20/min decided_by=VISION_PROVIDER" in a
    s2 = _s(tmp_path, local="on", local_server="lmstudio")
    t = resolve_vision_target(s2)
    assert "model=(not detected)" in t.describe(s2)
    import dataclasses
    t2 = dataclasses.replace(t, model="m1")
    assert t2.describe(s2) == (
        "mode=local provider=lmstudio url=http://localhost:1234 model=m1 (auto-detected) "
        "decided_by=QALAM_LOCAL"
    )
    assert t2.describe(s2, style="cli") == (
        "Mode: local (QALAM_LOCAL) | server: lmstudio | url: http://localhost:1234 | "
        "model: m1 (auto-detected) | concurrency: 3"
    )


def test_E1_to_E4_name_env_var(tmp_path):
    cases = [
        _s(tmp_path, local="maybe"),
        _s(tmp_path, local="on", local_server="x"),
        _s(tmp_path, local="on", local_url="bad"),
        _s(tmp_path, vision_provider="ollama", ollama_url="bad"),
    ]
    for s in cases:
        with pytest.raises(VisionConfigError) as info:
            resolve_vision_target(s)
        assert f"{info.value.env_var}=" in info.value.message


# --- Step 6: factory dispatch, scenarios 1 and SC-2 ----------------------------

from qalam.services.vision import (  # noqa: E402
    LMStudioProvider,
    OllamaProvider,
    OpenRouterProvider,
    create_vision_provider,
)


def test_scenario1_off_with_key_gives_openrouter(tmp_path):
    p = create_vision_provider(_s(tmp_path, local="off", openrouter_api_key="sk-x"))
    assert isinstance(p, OpenRouterProvider)


def test_sc2_one_line_switch(tmp_path):
    """SC-2: one settings set; only `local` changes between the two modes."""
    base = dict(
        openrouter_api_key="sk-x", local_server="lmstudio", local_model="vl-model",
        local_url="http://gpu:1234",
    )
    on = _s(tmp_path, local="on", **base)
    t_on = resolve_vision_target(on)
    assert (t_on.mode, t_on.provider, t_on.root_url, t_on.model) == (
        "local", "lmstudio", "http://gpu:1234", "vl-model",
    )
    assert isinstance(create_vision_provider(on), LMStudioProvider)
    off = _s(tmp_path, local="off", **base)
    t_off = resolve_vision_target(off)
    assert (t_off.mode, t_off.provider, t_off.model) == ("api", "openrouter", off.openrouter_model)
    assert isinstance(create_vision_provider(off), OpenRouterProvider)


def test_factory_builds_ollama_for_switch_on(tmp_path):
    assert isinstance(create_vision_provider(_s(tmp_path, local="on")), OllamaProvider)


# --- Step 7: OcrService preflight, no cloud traffic ---------------------------

import fitz  # noqa: E402
import requests  # noqa: E402

from qalam.core.exceptions import (  # noqa: E402
    LocalModelUnavailableError,
    LocalServerUnavailableError,
)
from qalam.services.ocr_service import OcrService  # noqa: E402


def _pdf(tmp_path, n=2):
    doc = fitz.open()
    for i in range(n):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1} content", fontsize=30)
    path = tmp_path / "doc.pdf"
    doc.save(path)
    doc.close()
    return path


def _response(status=200, payload=None, text=""):
    import json as _json

    r = requests.Response()
    r.status_code = status
    r._content = (_json.dumps(payload) if payload is not None else text).encode()
    r.headers["Content-Type"] = "application/json"
    return r


class FakeNet:
    """Replaces `requests.Session.request`; records every URL; serves canned answers."""

    def __init__(self, monkeypatch, *, lm_models=None, refuse=False):
        self.urls: list[tuple[str, str]] = []
        self.lm_models = lm_models if lm_models is not None else [
            {"type": "llm", "key": "qwen-vl", "loaded_instances": [{}],
             "capabilities": {"vision": True}}
        ]
        self.refuse = refuse
        monkeypatch.setattr(
            requests.Session, "request",
            lambda session, method, url, **kw: self._request(method, url),
        )

    def _request(self, method, url):
        self.urls.append((method.upper(), url))
        if self.refuse:
            raise requests.ConnectionError("connection refused")
        if url.endswith("/api/v1/models"):
            return _response(payload={"models": self.lm_models})
        if url.endswith("/api/version"):
            return _response(payload={"version": "0.5"})
        if url.endswith("/api/generate"):
            return _response(payload={"response": "Ollama text"})
        if url.endswith("/v1/chat/completions"):
            return _response(payload={"choices": [{"message": {"content": "LM text"}}]})
        raise AssertionError(f"unexpected URL {url}")

    def posts(self):
        return [u for m, u in self.urls if m == "POST"]


@pytest.mark.parametrize("server", ["ollama", "lmstudio"])
def test_no_openrouter_traffic_in_local_mode(tmp_path, monkeypatch, server):
    """SC-5: in local mode no request goes to the OpenRouter URL."""
    net = FakeNet(monkeypatch)
    settings = _s(
        tmp_path, local="on", local_server=server, openrouter_api_key="k",
        retry_base_delay=0.0,
    )
    service = OcrService(settings)
    service.ensure_ready()
    text = service.transcribe_pdf(_pdf(tmp_path, 2))
    assert ("Ollama text" if server == "ollama" else "LM text") in text
    assert net.urls and all("openrouter.ai" not in u for _, u in net.urls)
    assert len(net.posts()) == 2


@pytest.mark.parametrize("server", ["ollama", "lmstudio"])
def test_no_openrouter_traffic_when_local_refused(tmp_path, monkeypatch, server):
    net = FakeNet(monkeypatch, refuse=True)
    settings = _s(
        tmp_path, local="on", local_server=server, openrouter_api_key="k",
        retry_base_delay=0.0, retry_max_attempts=2,
    )
    service = OcrService(settings)
    with pytest.raises(LocalServerUnavailableError):
        service.ensure_ready()
    with pytest.raises(LocalServerUnavailableError):
        service.transcribe_pdf(_pdf(tmp_path, 2))
    assert net.urls and all("openrouter.ai" not in u for _, u in net.urls)


def test_api_mode_ensure_ready_makes_no_network_call(tmp_path, monkeypatch):
    net = FakeNet(monkeypatch)
    service = OcrService(_s(tmp_path, local="off", openrouter_api_key="k"))
    target = service.ensure_ready()
    assert target.provider == "openrouter" and target.model == service._settings.openrouter_model
    assert net.urls == []


def test_ensure_ready_failure_not_cached(tmp_path, monkeypatch):
    net = FakeNet(monkeypatch, lm_models=[])
    service = OcrService(_s(tmp_path, local="on", local_server="lmstudio"))
    with pytest.raises(LocalModelUnavailableError):
        service.ensure_ready()
    assert service.model_name is None
    net.lm_models = [
        {"type": "llm", "key": "qwen-vl", "loaded_instances": [{}], "capabilities": {"vision": True}}
    ]
    assert service.ensure_ready().model == "qwen-vl"
    assert service.model_name == "qwen-vl"
    assert [u for _, u in net.urls].count("http://localhost:1234/api/v1/models") == 2


def test_ensure_ready_probes_every_call_but_transcribe_uses_cache(tmp_path, monkeypatch):
    net = FakeNet(monkeypatch)
    service = OcrService(_s(tmp_path, local="on", local_server="lmstudio", retry_base_delay=0.0))
    service.ensure_ready()
    service.ensure_ready()
    assert len(net.urls) == 2
    service.transcribe_pdf(_pdf(tmp_path, 1))
    assert len([u for _, u in net.urls if u.endswith("/api/v1/models")]) == 2  # no third


def test_lmstudio_unreachable_raises_before_any_page_post(tmp_path, monkeypatch):
    net = FakeNet(monkeypatch, refuse=True)
    service = OcrService(_s(tmp_path, local="on", local_server="lmstudio", retry_base_delay=0.0))
    with pytest.raises(LocalServerUnavailableError):
        service.transcribe_pdf(_pdf(tmp_path, 3))
    assert net.posts() == []


def test_provider_without_check_ready_works(tmp_path):
    class Bare:
        name = "bare"
        calls = []

        def transcribe(self, prompt, image_b64, *, metrics=None, rate_limiter=None):
            self.calls.append(1)
            return "bare text"

    service = OcrService(_s(tmp_path), provider=Bare())
    assert service.ensure_ready().provider == "openrouter"  # no key needed: provider injected
    assert "bare text" in service.transcribe_pdf(_pdf(tmp_path, 1))


def test_accessors_never_raise_on_bad_config(tmp_path):
    service = OcrService(_s(tmp_path, local="maybe"))
    assert service.provider_name is None and service.model_name is None
    assert service.preflight_on_upload is True  # written, even if invalid
    with pytest.raises(VisionConfigError):
        service.ensure_ready()


def test_accessors_values(tmp_path):
    assert OcrService(_s(tmp_path, local="on")).provider_name == "ollama"
    assert OcrService(_s(tmp_path, local="on")).model_name == "qwen2.5vl:7b"
    assert OcrService(_s(tmp_path, local="on", local_server="lmstudio")).model_name is None
    assert OcrService(_s(tmp_path)).provider_name == "openrouter"


def test_preflight_on_upload_true_only_when_switch_set(tmp_path):
    assert OcrService(_s(tmp_path)).preflight_on_upload is False
    assert OcrService(_s(tmp_path, vision_provider="ollama")).preflight_on_upload is False
    assert OcrService(_s(tmp_path, local="  ")).preflight_on_upload is False
    assert OcrService(_s(tmp_path, local="off")).preflight_on_upload is True
    assert OcrService(_s(tmp_path, local="on")).preflight_on_upload is True


def test_lmstudio_rate_limiter_is_none(tmp_path):
    settings = _s(tmp_path, local="on", local_server="lmstudio", local_model="m")
    service = OcrService(settings)
    assert service._rate_limiter_for(create_vision_provider(settings)) is None


def test_local_run_cost_is_none(tmp_path, monkeypatch):
    from qalam.services.metrics import OcrRunMetrics

    FakeNet(monkeypatch)
    metrics = OcrRunMetrics()
    OcrService(_s(tmp_path, local="on", local_server="lmstudio")).transcribe_pdf(
        _pdf(tmp_path, 1), metrics=metrics
    )
    assert metrics.cost_reported is False


def test_model_override_not_added_when_absent(tmp_path, monkeypatch):
    """The preflight never changes the model argument sent with pages."""
    seen = []

    class Rec:
        name = "rec"

        def transcribe(self, prompt, image_b64, **kw):
            seen.append(kw)
            return "t"

    OcrService(_s(tmp_path), provider=Rec()).transcribe_pdf(_pdf(tmp_path, 1))
    assert "model" not in seen[0]
