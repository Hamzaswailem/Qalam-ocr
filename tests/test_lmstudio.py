"""Tests for the LM Studio provider: loaded-vision-model detection and page requests."""
from __future__ import annotations

import pytest
import requests

from qalam.core.config import Settings
from qalam.core.exceptions import (
    LocalModelUnavailableError,
    LocalServerUnavailableError,
    OcrError,
    VisionUnavailableError,
)
from qalam.services.metrics import OcrRunMetrics
from qalam.services.vision.lmstudio import LMStudioProvider, detect_loaded_model
from qalam.services.vision.target import resolve_vision_target

ROOT = "http://localhost:1234"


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


def llm(key, *, loaded=True, vision=True, type_="llm"):
    entry = {
        "type": type_, "key": key,
        "loaded_instances": [{"id": key}] if loaded else [],
    }
    if type_ == "llm":
        entry["capabilities"] = {"vision": vision, "trained_for_tool_use": False}
    return entry


def listing(*models):
    return Resp(payload={"models": list(models)})


def test_detect_one_vision_loaded():
    s = Session(listing(llm("qwen-vl"), llm("other", loaded=False)))
    assert detect_loaded_model(s, ROOT, 5) == "qwen-vl"
    assert s.gets[0]["url"] == ROOT + "/api/v1/models"
    assert s.gets[0]["timeout"] == 5


def test_detect_nothing_loaded_E7():
    with pytest.raises(LocalModelUnavailableError) as info:
        detect_loaded_model(Session(listing(llm("a", loaded=False))), ROOT, 5)
    assert info.value.env_var == "QALAM_LOCAL_MODEL"
    assert "has no model loaded" in info.value.message


def test_detect_vision_plus_embedding_returns_vision():
    s = Session(listing(llm("qwen-vl"), llm("embed-x", type_="embedding")))
    assert detect_loaded_model(s, ROOT, 5) == "qwen-vl"


def test_detect_only_embedding_or_text_E10():
    s = Session(listing(llm("embed-x", type_="embedding"), llm("text-y", vision=False)))
    with pytest.raises(LocalModelUnavailableError) as info:
        detect_loaded_model(s, ROOT, 5)
    assert "no vision model loaded (loaded: embed-x, text-y;" in info.value.message


def test_detect_two_vision_E8():
    s = Session(listing(llm("b-vl"), llm("a-vl"), llm("text-y", vision=False)))
    with pytest.raises(LocalModelUnavailableError) as info:
        detect_loaded_model(s, ROOT, 5)
    assert "2 vision models loaded (a-vl, b-vl)" in info.value.message
    assert "text-y" not in info.value.message


def test_detect_duplicate_key_counts_once():
    s = Session(listing(llm("qwen-vl"), llm("qwen-vl")))
    assert detect_loaded_model(s, ROOT, 5) == "qwen-vl"


def test_detect_404_E9_names_0_4_0():
    with pytest.raises(LocalServerUnavailableError) as info:
        detect_loaded_model(Session(Resp(404)), ROOT, 5)
    assert "0.4.0" in info.value.message and info.value.env_var == "QALAM_LOCAL_URL"


@pytest.mark.parametrize("status", [401, 403])
def test_detect_401_E6(status):
    with pytest.raises(LocalServerUnavailableError) as info:
        detect_loaded_model(Session(Resp(status)), ROOT, 5)
    assert f"HTTP {status}" in info.value.message and "token" in info.value.message


def test_detect_html_body_E9():
    with pytest.raises(LocalServerUnavailableError) as info:
        detect_loaded_model(Session(Resp(200, text="<html>", bad_json=True)), ROOT, 5)
    assert "unexpected model list" in info.value.message


@pytest.mark.parametrize("resp", [Resp(500), Resp(200, payload={"data": []}), Resp(200, payload=[1])])
def test_detect_other_bad_answers_E9(resp):
    with pytest.raises(LocalServerUnavailableError) as info:
        detect_loaded_model(Session(resp), ROOT, 5)
    assert "unexpected model list" in info.value.message


def test_detect_connection_refused_E5_with_docker_hint():
    s = Session(get_error=requests.ConnectionError("refused"))
    with pytest.raises(LocalServerUnavailableError) as info:
        detect_loaded_model(s, ROOT, 5)
    assert ROOT in info.value.message
    assert "host.docker.internal:1234" in info.value.message
    assert info.value.env_var == "QALAM_LOCAL_URL"


def _provider(tmp_path, session, **kw):
    settings = Settings(
        storage_dir=tmp_path, local="on", local_server="lmstudio",
        retry_base_delay=0.0, **kw,
    )
    provider = LMStudioProvider(settings, resolve_vision_target(settings))
    provider._session = session
    return provider


def test_model_set_skips_detection_with_two_loaded(tmp_path):
    s = Session(listing(llm("a-vl"), llm("b-vl")))
    provider = _provider(tmp_path, s, local_model="chosen")
    assert provider.check_ready() == "chosen"
    assert provider.check_ready("upload-model") == "upload-model"
    assert len(s.gets) == 2  # still probes every time


def test_model_set_still_probes_404_E9(tmp_path):
    provider = _provider(tmp_path, Session(Resp(404)), local_model="chosen")
    with pytest.raises(LocalServerUnavailableError):
        provider.check_ready()


def test_check_ready_detects_and_transcribe_uses_it(tmp_path):
    s = Session(listing(llm("qwen-vl")), [Resp(payload={"choices": [{"message": {"content": " hi "}}]})])
    provider = _provider(tmp_path, s)
    assert provider.check_ready() == "qwen-vl"
    assert provider.transcribe("P", "QUJD") == "hi"
    assert s.posts[0]["json"]["model"] == "qwen-vl"
    assert len(s.gets) == 1  # cached, not detected again


def test_transcribe_detects_when_not_checked(tmp_path):
    s = Session(listing(llm("qwen-vl")), [Resp(payload={"choices": [{"message": {"content": "x"}}]})])
    provider = _provider(tmp_path, s)
    provider.transcribe("P", "QUJD")
    assert s.posts[0]["json"]["model"] == "qwen-vl"


def test_payload_and_url(tmp_path):
    """Scenario 3: LM Studio at localhost:1234 with the set model."""
    s = Session(post_resps=[Resp(payload={"choices": [{"message": {"content": "x"}}]})])
    provider = _provider(tmp_path, s, local_model="m1")
    provider.transcribe("PROMPT", "QUJD")
    call = s.posts[0]
    assert call["url"] == "http://localhost:1234/v1/chat/completions"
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


def test_no_auth_header_even_with_openrouter_key(tmp_path):
    settings = Settings(
        storage_dir=tmp_path, local="on", local_server="lmstudio",
        local_model="m1", openrouter_api_key="sk-key",
    )
    provider = LMStudioProvider(settings, resolve_vision_target(settings))
    headers = {k.lower() for k in provider._session.headers}
    assert "authorization" not in headers and "x-title" not in headers


def test_no_cost_recorded(tmp_path):
    body = {"choices": [{"message": {"content": "x"}}], "usage": {"cost": 0.5}}
    s = Session(post_resps=[Resp(payload=body)])
    provider = _provider(tmp_path, s, local_model="m1")
    metrics = OcrRunMetrics()
    provider.transcribe("P", "QUJD", metrics=metrics)
    assert "usage" not in s.posts[0]["json"]
    assert metrics.cost_reported is False and metrics.cost_total == 0.0


def test_finish_reason_length_warns(tmp_path, caplog):
    body = {"choices": [{"message": {"content": "cut"}, "finish_reason": "length"}]}
    provider = _provider(tmp_path, Session(post_resps=[Resp(payload=body)]), local_model="m1")
    with caplog.at_level("WARNING"):
        assert provider.transcribe("P", "QUJD") == "cut"
    assert "lmstudio: response truncated" in caplog.text


def test_200_error_body_raises_ocrerror(tmp_path):
    body = {"error": {"message": "model crashed"}}
    provider = _provider(tmp_path, Session(post_resps=[Resp(payload=body)]), local_model="m1")
    with pytest.raises(OcrError, match="lmstudio: provider error: model crashed"):
        provider.transcribe("P", "QUJD")


def test_provider_flags(tmp_path):
    provider = _provider(tmp_path, Session(), local_model="m1")
    assert provider.name == "lmstudio" and provider.is_cloud is False


@pytest.mark.parametrize(
    "session,var",
    [
        (Session(get_error=requests.Timeout("t")), "QALAM_LOCAL_URL"),
        (Session(Resp(401)), "QALAM_LOCAL_URL"),
        (Session(Resp(404)), "QALAM_LOCAL_URL"),
        (Session(Resp(200, bad_json=True)), "QALAM_LOCAL_URL"),
        (Session(listing()), "QALAM_LOCAL_MODEL"),
        (Session(listing(llm("t", vision=False))), "QALAM_LOCAL_MODEL"),
        (Session(listing(llm("a"), llm("b"))), "QALAM_LOCAL_MODEL"),
    ],
)
def test_each_error_names_env_var_and_never_key(tmp_path, session, var):
    provider = _provider(tmp_path, session, openrouter_api_key="sk-secret-key")
    with pytest.raises(VisionUnavailableError) as info:
        provider.check_ready()
    assert info.value.env_var == var
    assert f"{var}=" in info.value.message
    assert "sk-secret-key" not in info.value.message
