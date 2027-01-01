"""Tests for the Hugging Face (TGI or vLLM) local server: target, detection, pages, API, CLI."""
from __future__ import annotations

import dataclasses

import pytest

from qalam.core.config import Settings
from qalam.core.exceptions import VisionConfigError
from qalam.services.vision.target import resolve_vision_target


def _s(tmp_path, **kw) -> Settings:
    return Settings(storage_dir=tmp_path, **kw)


def _hf(tmp_path, **kw) -> Settings:
    return _s(tmp_path, local="on", local_server="huggingface", **kw)


# --- Step 13: target resolution and E3 -------------------------------------------


def test_hf_defaults(tmp_path):
    t = resolve_vision_target(_hf(tmp_path))
    assert (t.mode, t.provider, t.is_cloud) == ("local", "huggingface", False)
    assert (t.root_url, t.endpoint) == (
        "http://localhost:8080", "http://localhost:8080/v1/chat/completions",
    )
    assert (t.model, t.model_auto, t.url_source, t.url_var) == (
        None, True, "default", "QALAM_LOCAL_URL",
    )
    assert t.decided_by == "QALAM_LOCAL"


def test_hf_name_case_insensitive(tmp_path):
    t = resolve_vision_target(_s(tmp_path, local="on", local_server=" HuggingFace "))
    assert t.provider == "huggingface"


@pytest.mark.parametrize(
    "raw,root",
    [
        ("http://gpu:8000", "http://gpu:8000"),
        (" http://gpu:8000/ ", "http://gpu:8000"),
        ("http://gpu:8000/v1", "http://gpu:8000"),
        ("https://gpu.example/v1/", "https://gpu.example"),
    ],
)
def test_hf_url_normalization(tmp_path, raw, root):
    t = resolve_vision_target(_hf(tmp_path, local_url=raw))
    assert t.root_url == root
    assert t.endpoint == root + "/v1/chat/completions"
    assert (t.url_source, t.url_var) == ("QALAM_LOCAL_URL", "QALAM_LOCAL_URL")


def test_hf_bad_url_E4_example_8080(tmp_path):
    with pytest.raises(VisionConfigError) as info:
        resolve_vision_target(_hf(tmp_path, local_url="gpu:8000"))
    assert info.value.env_var == "QALAM_LOCAL_URL"
    assert info.value.message == (
        "QALAM_LOCAL_URL='gpu:8000' is not a valid URL. Use a full address, "
        "e.g. QALAM_LOCAL_URL=http://localhost:8080."
    )


def test_hf_explicit_model_not_auto(tmp_path):
    t = resolve_vision_target(_hf(tmp_path, local_model=" Qwen/Qwen2.5-VL-7B-Instruct "))
    assert (t.model, t.model_auto) == ("Qwen/Qwen2.5-VL-7B-Instruct", False)


def test_hf_ignores_ollama_legacy_vars(tmp_path):
    t = resolve_vision_target(
        _hf(tmp_path, ollama_url="http://other:11434/api/generate", ocr_model="llama-x")
    )
    assert t.root_url == "http://localhost:8080"
    assert t.model is None and t.model_auto is True


def test_hf_legacy_vision_provider_ollama_gives_W2(tmp_path):
    s = _s(tmp_path, vision_provider="ollama", local_server="huggingface")
    t = resolve_vision_target(s)
    assert t.provider == "ollama"
    assert t.notes == (
        "QALAM_LOCAL_SERVER=huggingface is ignored because QALAM_LOCAL is not set "
        "(VISION_PROVIDER=ollama selects Ollama). Add QALAM_LOCAL=on to use it.",
    )


def test_hf_api_mode_ignores_server(tmp_path):
    t = resolve_vision_target(
        _s(tmp_path, local="off", local_server="huggingface", local_url="junk")
    )
    assert (t.mode, t.provider) == ("api", "openrouter")


def test_describe_hf_log_and_cli(tmp_path):
    s = _hf(tmp_path)
    t = resolve_vision_target(s)
    assert "model=(not detected)" in t.describe(s)
    t2 = dataclasses.replace(t, model="Qwen/Qwen2.5-VL-7B-Instruct")
    assert t2.describe(s) == (
        "mode=local provider=huggingface url=http://localhost:8080 "
        "model=Qwen/Qwen2.5-VL-7B-Instruct (auto-detected) decided_by=QALAM_LOCAL"
    )
    assert t2.describe(s, style="cli") == (
        "Mode: local (QALAM_LOCAL) | server: huggingface | url: http://localhost:8080 | "
        "model: Qwen/Qwen2.5-VL-7B-Instruct (auto-detected) | concurrency: 3"
    )


_E3 = (
    "QALAM_LOCAL_SERVER='{raw}' is not supported. Use QALAM_LOCAL_SERVER=ollama, "
    "QALAM_LOCAL_SERVER=lmstudio or QALAM_LOCAL_SERVER=huggingface."
)


def test_E3_lists_huggingface(tmp_path):
    with pytest.raises(VisionConfigError) as info:
        resolve_vision_target(_s(tmp_path, local="on", local_server="foo"))
    assert info.value.env_var == "QALAM_LOCAL_SERVER"
    assert info.value.message == _E3.format(raw="foo")


@pytest.mark.parametrize("raw", ["tgi", "vllm", "hf", "vLLM"])
def test_E3_vllm_and_tgi_hint_huggingface(tmp_path, raw):
    with pytest.raises(VisionConfigError) as info:
        resolve_vision_target(_s(tmp_path, local="on", local_server=raw))
    assert info.value.message == (
        _E3.format(raw=raw) + " TGI and vLLM are both QALAM_LOCAL_SERVER=huggingface."
    )


# --- Step 14: LM Studio characterization (must pass before and after the refactor) ---


class _Resp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = {}

    def json(self):
        return self._payload


class _PostSession:
    def __init__(self, post_resps):
        self.post_resps = list(post_resps)
        self.posts = []

    def post(self, url, *, json=None, timeout=None, **kw):
        self.posts.append({"url": url, "json": json, "timeout": timeout})
        return self.post_resps.pop(0)


def test_lmstudio_golden_request_label_and_payload(tmp_path, caplog):
    from qalam.core.exceptions import OcrError
    from qalam.services.vision.lmstudio import LMStudioProvider

    settings = Settings(
        storage_dir=tmp_path, local="on", local_server="lmstudio", local_model="m1",
        retry_max_attempts=1,
    )
    provider = LMStudioProvider(settings, resolve_vision_target(settings))
    ok = {"choices": [{"message": {"content": " hi "}, "finish_reason": "length"}]}
    bad = _Resp(422, text="too many tokens")
    session = _PostSession([_Resp(200, ok), bad, _Resp(200, {"error": {"message": "boom"}})])
    provider._session = session
    with caplog.at_level("DEBUG"):
        assert provider.transcribe("PROMPT", "QUJD") == "hi"
        with pytest.raises(OcrError) as failed:
            provider.transcribe("PROMPT", "QUJD")
        with pytest.raises(OcrError) as errbody:
            provider.transcribe("PROMPT", "QUJD")
    assert session.posts[0] == {
        "url": "http://localhost:1234/v1/chat/completions",
        "timeout": 600,
        "json": {
            "model": "m1",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "PROMPT"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
                ],
            }],
            "temperature": 0.0,
            "max_tokens": 4000,
            "stream": False,
        },
    }
    assert "lmstudio http://localhost:1234 (m1)" in str(failed.value)
    assert "too many tokens" in str(failed.value)
    assert "lmstudio: provider error: boom" in str(errbody.value)
    assert "lmstudio request: model=m1, image=4 b64 chars, url=http://localhost:1234/v1/chat/completions" in caplog.text
    assert "lmstudio response: HTTP 200" in caplog.text
    assert "lmstudio: response truncated" in caplog.text


def test_local_chat_provider_is_abstract(tmp_path):
    from qalam.services.vision.local_chat import LocalChatProvider

    settings = _hf(tmp_path)
    with pytest.raises(TypeError):
        LocalChatProvider(settings, resolve_vision_target(settings))  # type: ignore[abstract]


# --- Steps 15-17: detection, page requests, factory, no cloud traffic, API ----------

import asyncio  # noqa: E402
import json as _json  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

import fitz  # noqa: E402
import requests  # noqa: E402

from qalam.core.exceptions import (  # noqa: E402
    LocalModelUnavailableError,
    LocalServerUnavailableError,
    OcrError,
)
from qalam.services.metrics import OcrRunMetrics  # noqa: E402
from qalam.services.ocr_service import OcrService  # noqa: E402
from qalam.services.vision import (  # noqa: E402
    HuggingFaceProvider,
    create_vision_provider,
)
from qalam.services.vision.huggingface import (  # noqa: E402
    detect_served_model,
    list_served_models,
)
from qalam.workers.ocr_worker import OcrWorker  # noqa: E402

ROOT = "http://localhost:8080"
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


class Resp:
    def __init__(self, status_code=200, payload=None, text="", bad_json=False):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = {}
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._payload


class Session:
    def __init__(self, get_resp=None, post_resps=None, get_error=None):
        self.get_resp = get_resp
        self.get_error = get_error
        self.post_resps = list(post_resps or [])
        self.gets, self.posts = [], []

    def get(self, url, *, timeout=None, **kw):
        self.gets.append({"url": url, "timeout": timeout, **kw})
        if self.get_error:
            raise self.get_error
        return self.get_resp

    def post(self, url, *, json=None, timeout=None, **kw):
        self.posts.append({"url": url, "json": json, "timeout": timeout, **kw})
        return self.post_resps.pop(0)


def vllm(*ids):
    return Resp(payload={"object": "list", "data": [{"id": i, "object": "model"} for i in ids]})


def _provider(tmp_path, session, **kw) -> HuggingFaceProvider:
    settings = _hf(tmp_path, retry_base_delay=0.0, **kw)
    provider = HuggingFaceProvider(settings, resolve_vision_target(settings))
    provider._session = session
    return provider


def _ok(text="x"):
    return Resp(payload={"choices": [{"message": {"content": text}}]})


def test_hf_detect_vllm_list_one():
    s = Session(vllm(MODEL))
    assert detect_served_model(s, ROOT, 5) == MODEL


def test_hf_detect_tgi_list_one():
    body = {"object": "list", "data": [{"id": "tgi", "object": "model", "owned_by": "x"}]}
    assert detect_served_model(Session(Resp(payload=body)), ROOT) == "tgi"


def test_hf_detect_tgi_bare_object():
    body = {"id": MODEL, "object": "model", "created": 0, "owned_by": MODEL}
    assert detect_served_model(Session(Resp(payload=body)), ROOT) == MODEL


def test_hf_detect_empty_E13():
    with pytest.raises(LocalModelUnavailableError) as info:
        detect_served_model(Session(vllm()), ROOT)
    assert info.value.env_var == "QALAM_LOCAL_MODEL"
    assert info.value.message == (
        f"The Hugging Face server at {ROOT} serves no model. Start it with a vision "
        "model (TGI --model-id <model>, or `vllm serve <model>`), or set "
        "QALAM_LOCAL_MODEL=<model id> in .env."
    )


def test_hf_detect_two_E14_sorted():
    with pytest.raises(LocalModelUnavailableError) as info:
        detect_served_model(Session(vllm("b-model", "a-model")), ROOT)
    assert info.value.env_var == "QALAM_LOCAL_MODEL"
    assert info.value.message == (
        f"The Hugging Face server at {ROOT} serves 2 models (a-model, b-model). "
        "Set QALAM_LOCAL_MODEL=<one of them> in .env."
    )


def test_hf_detect_duplicate_id_counts_once():
    assert detect_served_model(Session(vllm("m", " m ", "m")), ROOT) == "m"


def test_hf_lora_adapter_counts_E14():
    with pytest.raises(LocalModelUnavailableError) as info:
        detect_served_model(Session(vllm(MODEL, "my-lora")), ROOT)
    assert "2 models (Qwen/Qwen2.5-VL-7B-Instruct, my-lora)" in info.value.message


def test_hf_404_E12_names_tgi_2_3_and_port_8000():
    with pytest.raises(LocalServerUnavailableError) as info:
        list_served_models(Session(Resp(404)), ROOT)
    assert info.value.env_var == "QALAM_LOCAL_URL"
    assert info.value.message == (
        f"The Hugging Face server at {ROOT} has no /v1/models endpoint (HTTP 404). "
        "Qalam needs a TGI version with /v1/models (2.3 or newer), or vLLM: update "
        "the server, or set QALAM_LOCAL_URL=http://<host>:8080 to point at one (not "
        "at Qalam's own port 8000)."
    )


def _unexpected(detail):
    return (
        f"The Hugging Face server at {ROOT} returned an unexpected model list "
        f"({detail}). Check that QALAM_LOCAL_URL points at TGI or vLLM, e.g. "
        "QALAM_LOCAL_URL=http://localhost:8080."
    )


def test_hf_500_E12():
    with pytest.raises(LocalServerUnavailableError) as info:
        list_served_models(Session(Resp(500)), ROOT)
    assert info.value.message == _unexpected("HTTP 500")


def test_hf_html_body_E12():
    with pytest.raises(LocalServerUnavailableError) as info:
        list_served_models(Session(Resp(200, bad_json=True)), ROOT)
    assert info.value.message == _unexpected("the response is not JSON")


@pytest.mark.parametrize("body", [{"object": "list"}, [], {"data": "x"}, {"id": "  "}])
def test_hf_no_data_E12(body):
    with pytest.raises(LocalServerUnavailableError) as info:
        list_served_models(Session(Resp(payload=body)), ROOT)
    assert info.value.message == _unexpected("no 'data' list or 'id' in the response")


@pytest.mark.parametrize("status", [401, 403])
def test_hf_401_E11(status):
    with pytest.raises(LocalServerUnavailableError) as info:
        list_served_models(Session(Resp(status)), ROOT)
    assert info.value.env_var == "QALAM_LOCAL_URL"
    assert info.value.message == (
        f"The Hugging Face server at {ROOT} requires an API key (HTTP {status}). "
        "Qalam does not send one: start TGI or vLLM without --api-key (and without "
        "VLLM_API_KEY), or set QALAM_LOCAL_URL=<address of a server without "
        "authentication>."
    )


def test_hf_403_E11():
    test_hf_401_E11(403)


def test_hf_refused_E5_with_docker_hint_8080():
    s = Session(get_error=requests.ConnectionError("connection refused"))
    with pytest.raises(LocalServerUnavailableError) as info:
        list_served_models(s, ROOT)
    msg = info.value.message
    assert info.value.env_var == "QALAM_LOCAL_URL"
    assert msg.startswith("Cannot reach TGI or vLLM at http://localhost:8080 (connection refused).")
    assert "-p 8080:80 ghcr.io/huggingface/text-generation-inference" in msg
    assert "vllm serve <model> --port 8080" in msg
    assert "or set QALAM_LOCAL_URL=<address of the server> in .env." in msg
    assert "QALAM_LOCAL_URL=http://host.docker.internal:8080" in msg


def test_hf_unparsable_host_E4():
    s = Session(get_error=requests.exceptions.InvalidURL("bad"))
    with pytest.raises(VisionConfigError) as info:
        list_served_models(s, "http://bad host")
    assert info.value.env_var == "QALAM_LOCAL_URL"
    assert info.value.message == (
        "QALAM_LOCAL_URL='http://bad host' is not a valid URL for TGI or vLLM. "
        "Use a full address, e.g. QALAM_LOCAL_URL=http://localhost:8080."
    )


def test_hf_model_set_skips_detection_with_two_served(tmp_path):
    s = Session(vllm("a", "b"))
    provider = _provider(tmp_path, s, local_model="chosen")
    assert provider.check_ready() == "chosen"
    assert provider.check_ready("upload-model") == "upload-model"
    assert len(s.gets) == 2  # still probes every time


def test_hf_model_set_still_probes_404_E12(tmp_path):
    provider = _provider(tmp_path, Session(Resp(404)), local_model="chosen")
    with pytest.raises(LocalServerUnavailableError):
        provider.check_ready()


def test_hf_probe_url_and_timeout(tmp_path):
    s = Session(vllm(MODEL))
    assert _provider(tmp_path, s).check_ready() == MODEL
    assert s.gets == [{"url": ROOT + "/v1/models", "timeout": 5}]


@pytest.mark.parametrize(
    "session,var",
    [
        (Session(get_error=requests.Timeout("t")), "QALAM_LOCAL_URL"),
        (Session(Resp(401)), "QALAM_LOCAL_URL"),
        (Session(Resp(404)), "QALAM_LOCAL_URL"),
        (Session(Resp(200, bad_json=True)), "QALAM_LOCAL_URL"),
        (Session(vllm()), "QALAM_LOCAL_MODEL"),
        (Session(vllm("a", "b")), "QALAM_LOCAL_MODEL"),
    ],
)
def test_hf_each_error_names_env_var_and_never_key(tmp_path, session, var):
    from qalam.core.exceptions import VisionUnavailableError

    provider = _provider(tmp_path, session, openrouter_api_key="sk-secret-key")
    with pytest.raises(VisionUnavailableError) as info:
        provider.check_ready()
    assert info.value.env_var == var
    assert f"{var}=" in info.value.message
    assert "sk-secret-key" not in info.value.message


def test_hf_detected_model_is_cached_for_pages(tmp_path):
    s = Session(vllm(MODEL), [_ok(" hi ")])
    provider = _provider(tmp_path, s)
    assert provider.check_ready() == MODEL
    assert provider.transcribe("P", "QUJD") == "hi"
    assert s.posts[0]["json"]["model"] == MODEL
    assert len(s.gets) == 1


def test_hf_payload_and_url(tmp_path):
    s = Session(post_resps=[_ok()])
    _provider(tmp_path, s, local_model="m1").transcribe("PROMPT", "QUJD")
    call = s.posts[0]
    assert call["url"] == "http://localhost:8080/v1/chat/completions"
    assert call["timeout"] == 600
    assert call["json"] == {
        "model": "m1",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "PROMPT"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
            ],
        }],
        "temperature": 0.0,
        "max_tokens": 4000,
        "stream": False,
    }


def test_hf_no_auth_header_even_with_openrouter_key(tmp_path):
    provider = _provider(tmp_path, Session(), local_model="m1", openrouter_api_key="sk-key")
    headers = {k.lower() for k in provider._session.headers} if hasattr(
        provider._session, "headers"
    ) else set()
    assert "authorization" not in headers and "x-title" not in headers
    settings = _hf(tmp_path, local_model="m1", openrouter_api_key="sk-key")
    real = HuggingFaceProvider(settings, resolve_vision_target(settings))
    real_headers = {k.lower() for k in real._session.headers}
    assert "authorization" not in real_headers and "x-title" not in real_headers


def test_hf_no_cost_recorded(tmp_path):
    body = {"choices": [{"message": {"content": "x"}}], "usage": {"cost": 0.5}}
    s = Session(post_resps=[Resp(payload=body)])
    metrics = OcrRunMetrics()
    _provider(tmp_path, s, local_model="m1").transcribe("P", "QUJD", metrics=metrics)
    assert "usage" not in s.posts[0]["json"]
    assert metrics.cost_reported is False and metrics.cost_total == 0.0


def test_hf_finish_reason_length_warns(tmp_path, caplog):
    body = {"choices": [{"message": {"content": "cut"}, "finish_reason": "length"}]}
    provider = _provider(tmp_path, Session(post_resps=[Resp(payload=body)]), local_model="m1")
    with caplog.at_level("WARNING"):
        assert provider.transcribe("P", "QUJD") == "cut"
    assert "huggingface: response truncated" in caplog.text
    assert "lmstudio" not in caplog.text


def test_hf_200_error_body_raises_ocrerror(tmp_path):
    body = {"error": {"message": "model crashed"}}
    provider = _provider(tmp_path, Session(post_resps=[Resp(payload=body)]), local_model="m1")
    with pytest.raises(OcrError) as info:
        provider.transcribe("P", "QUJD")
    assert "huggingface: provider error: model crashed" in str(info.value)
    assert "lmstudio" not in str(info.value)


def test_hf_422_page_error_fails_without_retry(tmp_path):
    s = Session(post_resps=[Resp(422, text="input too long"), _ok()])
    provider = _provider(tmp_path, s, local_model="m1", retry_max_attempts=3)
    with pytest.raises(OcrError) as info:
        provider.transcribe("P", "QUJD")
    assert "huggingface http://localhost:8080 (m1)" in str(info.value)
    assert "input too long" in str(info.value)
    assert len(s.posts) == 1


def test_hf_provider_flags(tmp_path):
    provider = _provider(tmp_path, Session(), local_model="m1")
    assert provider.name == "huggingface" and provider.is_cloud is False


# --- Step 16: factory, service, no cloud traffic ---------------------------------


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
    r = requests.Response()
    r.status_code = status
    r._content = (_json.dumps(payload) if payload is not None else text).encode()
    r.headers["Content-Type"] = "application/json"
    return r


class HFNet:
    """Replaces `requests.Session.request`; records calls; answers like TGI or vLLM."""

    def __init__(self, monkeypatch, *, models=(MODEL,), refuse=False):
        self.calls: list[tuple[str, str, dict]] = []
        self.models = list(models)
        self.refuse = refuse
        monkeypatch.setattr(
            requests.Session, "request",
            lambda session, method, url, **kw: self._request(method, url, kw),
        )

    @property
    def urls(self):
        return [u for _, u, _ in self.calls]

    def posts(self):
        return [(u, kw) for m, u, kw in self.calls if m == "POST"]

    def _request(self, method, url, kw):
        self.calls.append((method.upper(), url, kw))
        if self.refuse:
            raise requests.ConnectionError("connection refused")
        if url.endswith("/v1/models"):
            return _response(payload={"object": "list", "data": [{"id": m} for m in self.models]})
        if url.endswith("/v1/chat/completions"):
            return _response(payload={"choices": [{"message": {"content": "HF text"}}]})
        raise AssertionError(f"unexpected URL {url}")


def test_factory_selects_huggingface(tmp_path):
    assert isinstance(create_vision_provider(_hf(tmp_path)), HuggingFaceProvider)


def test_sc2_one_line_switch_huggingface(tmp_path):
    base = dict(
        openrouter_api_key="sk-x", local_server="huggingface", local_model="vl-model",
        local_url="http://gpu:8080",
    )
    on = _s(tmp_path, local="on", **base)
    t_on = resolve_vision_target(on)
    assert (t_on.mode, t_on.provider, t_on.root_url, t_on.model) == (
        "local", "huggingface", "http://gpu:8080", "vl-model",
    )
    assert isinstance(create_vision_provider(on), HuggingFaceProvider)
    off = _s(tmp_path, local="off", **base)
    assert resolve_vision_target(off).provider == "openrouter"


def test_hf_pdf_run_pins_detected_model(tmp_path, monkeypatch):
    net = HFNet(monkeypatch)
    service = OcrService(_hf(tmp_path, retry_base_delay=0.0))
    service.ensure_ready()
    assert "HF text" in service.transcribe_pdf(_pdf(tmp_path, 2))
    posts = net.posts()
    assert len(posts) == 2
    assert all(kw["json"]["model"] == MODEL for _, kw in posts)
    assert len([u for u in net.urls if u.endswith("/v1/models")]) == 1


def test_hf_worker_passes_recorded_model_explicitly():
    class FakeOcr:
        provider_name = "huggingface"
        model_name = "B"

        def resolve_target(self):
            return type("T", (), {"model_auto": True})()

    _, model, override = OcrWorker(FakeOcr(), None)._model_for(uuid.uuid4(), "huggingface", "B")
    assert model == "B" and override == {"model": "B"}


def test_hf_rate_limiter_is_none(tmp_path):
    settings = _hf(tmp_path, local_model="m")
    service = OcrService(settings)
    assert service._rate_limiter_for(create_vision_provider(settings)) is None


def test_hf_local_run_cost_is_none(tmp_path, monkeypatch):
    HFNet(monkeypatch)
    metrics = OcrRunMetrics()
    OcrService(_hf(tmp_path)).transcribe_pdf(_pdf(tmp_path, 1), metrics=metrics)
    assert metrics.cost_reported is False


def test_hf_model_name_after_preflight(tmp_path, monkeypatch):
    HFNet(monkeypatch)
    service = OcrService(_hf(tmp_path))
    assert service.provider_name == "huggingface" and service.model_name is None
    assert service.ensure_ready().model == MODEL
    assert service.model_name == MODEL


def test_hf_no_cloud_traffic(tmp_path, monkeypatch):
    net = HFNet(monkeypatch)
    service = OcrService(_hf(tmp_path, openrouter_api_key="k", retry_base_delay=0.0))
    service.ensure_ready()
    service.transcribe_pdf(_pdf(tmp_path, 2))
    assert net.urls and all(
        "openrouter.ai" not in u and "huggingface.co" not in u for u in net.urls
    )


def test_hf_no_cloud_traffic_when_refused(tmp_path, monkeypatch):
    net = HFNet(monkeypatch, refuse=True)
    service = OcrService(
        _hf(tmp_path, openrouter_api_key="k", retry_base_delay=0.0, retry_max_attempts=2)
    )
    with pytest.raises(LocalServerUnavailableError):
        service.ensure_ready()
    with pytest.raises(LocalServerUnavailableError):
        service.transcribe_pdf(_pdf(tmp_path, 2))
    assert net.urls and all(
        "openrouter.ai" not in u and "huggingface.co" not in u for u in net.urls
    )
    assert net.posts() == []


def test_qalam_has_no_hf_hub_import():
    import re

    root = Path(__file__).resolve().parent.parent / "qalam"
    pattern = re.compile(r"huggingface_hub|transformers|HF_TOKEN")
    offenders = [
        str(p) for p in root.rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []


# --- Step 17: upload and startup ---------------------------------------------------

from tests.test_api import (  # noqa: E402
    _DOCS,
    _real_service_client,
    _startup_lines,
    _stored_pdfs,
    _upload,
)


def test_hf_upload_records_provider_and_detected_model(monkeypatch, tmp_path, pdf_bytes):
    HFNet(monkeypatch)
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="huggingface") as (c, _):
        r = _upload(c, pdf_bytes)
        assert r.status_code == 201
        assert (r.json()["provider"], r.json()["model"]) == ("huggingface", MODEL)
        assert c.get(f"{_DOCS}/{r.json()['id']}").json()["provider"] == "huggingface"


def test_hf_upload_probes_once_per_upload(monkeypatch, tmp_path, pdf_bytes):
    net = HFNet(monkeypatch)
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="huggingface") as (c, _):
        startup = len(net.urls)
        assert _upload(c, pdf_bytes).status_code == 201
        assert len([u for u in net.urls[startup:] if u.endswith("/v1/models")]) == 1
        assert _upload(c, pdf_bytes).status_code == 201
        assert len([u for u in net.urls[startup:] if u.endswith("/v1/models")]) == 2


def test_hf_two_served_upload_503_E14(monkeypatch, tmp_path, pdf_bytes):
    HFNet(monkeypatch, models=("a", "b"))
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="huggingface") as (c, _):
        before = len(_stored_pdfs())
        r = _upload(c, pdf_bytes)
        assert r.status_code == 503
        assert r.json()["detail"]["code"] == "LOCAL_MODEL_UNAVAILABLE"
        assert "serves 2 models (a, b)" in r.json()["detail"]["message"]
        assert len(_stored_pdfs()) == before


def test_hf_refused_upload_503_E5(monkeypatch, tmp_path, pdf_bytes):
    HFNet(monkeypatch, refuse=True)
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="huggingface") as (c, _):
        r = _upload(c, pdf_bytes)
        assert r.status_code == 503
        assert r.json()["detail"]["code"] == "LOCAL_SERVER_UNAVAILABLE"
        assert c.get(_DOCS).json()["total"] == 0


def test_hf_upload_model_field_skips_detection(monkeypatch, tmp_path, pdf_bytes):
    HFNet(monkeypatch, models=("a", "b"))
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="huggingface") as (c, _):
        r = c.post(
            _DOCS, files={"file": ("b.pdf", pdf_bytes, "application/pdf")}, data={"model": "a"}
        )
        assert r.status_code == 201
        assert (r.json()["provider"], r.json()["model"]) == ("huggingface", "a")


def test_hf_startup_log_line(monkeypatch, tmp_path, caplog):
    HFNet(monkeypatch)
    lines = _startup_lines(caplog, dict(local="on", local_server="huggingface"), tmp_path)
    assert (
        "INFO",
        f"Vision backend: mode=local provider=huggingface url=http://localhost:8080 "
        f"model={MODEL} (auto-detected) decided_by=QALAM_LOCAL",
    ) in lines


def test_hf_startup_error_names_env_var(monkeypatch, tmp_path, caplog):
    net = HFNet(monkeypatch, models=("a", "b"))
    kwargs = dict(local="on", local_server="huggingface")
    errors = [m for lvl, m in _startup_lines(caplog, kwargs, tmp_path) if lvl == "ERROR"]
    assert len(errors) == 1
    assert errors[0].startswith(
        "Vision backend not ready [LOCAL_MODEL_UNAVAILABLE]: fix QALAM_LOCAL_MODEL in .env: "
    )
    net.refuse = True
    errors = [m for lvl, m in _startup_lines(caplog, kwargs, tmp_path) if lvl == "ERROR"]
    assert errors[0].startswith(
        "Vision backend not ready [LOCAL_SERVER_UNAVAILABLE]: fix QALAM_LOCAL_URL in .env: "
    )


def test_hf_app_starts_when_server_down(monkeypatch, tmp_path):
    HFNet(monkeypatch, refuse=True)
    with _real_service_client(monkeypatch, tmp_path, local="on", local_server="huggingface") as (c, _):
        assert c.get("/health").json() == {"status": "ok"}
