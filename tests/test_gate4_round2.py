"""Gate 4 round 2: unparsable hosts, recorded-model pinning, per-server E4 examples."""
from __future__ import annotations

import sys
import uuid

import pytest
import requests
from urllib3.exceptions import LocationParseError

import cli
from qalam.core.config import Settings
from qalam.core.exceptions import OcrError, VisionConfigError
from qalam.services.ocr_service import OcrService
from qalam.services.vision.lmstudio import LMStudioProvider, _list_models
from qalam.services.vision.ollama import OllamaProvider
from qalam.services.vision.target import resolve_vision_target
from qalam.workers.ocr_worker import OcrWorker
from tests.test_vision_mode import _pdf


def _s(tmp_path, **kw) -> Settings:
    return Settings(storage_dir=tmp_path, **kw)


class _Raising:
    def __init__(self, exc):
        self.exc = exc

    def get(self, *a, **kw):
        raise self.exc

    post = get


# --- 1. LocationParseError -------------------------------------------------------


def test_lmstudio_probe_location_parse_error_is_E4():
    with pytest.raises(VisionConfigError) as info:
        _list_models(_Raising(LocationParseError("a..b")), "http://a..b", 5)
    assert "QALAM_LOCAL_URL" in str(info.value)


def test_ollama_probe_location_parse_error_is_E4(tmp_path):
    provider = OllamaProvider(_s(tmp_path, local="on", local_server="ollama"))
    provider._session = _Raising(LocationParseError("a..b"))
    with pytest.raises(VisionConfigError) as info:
        provider.check_ready()
    assert "QALAM_LOCAL_URL" in str(info.value)


def test_real_session_unparsable_host_is_E4(tmp_path):
    provider = OllamaProvider(
        _s(tmp_path, local="on", local_server="ollama", local_url="http://a..b")
    )
    with pytest.raises(VisionConfigError):
        provider.check_ready()


def test_page_post_unparsable_host_is_ocr_error(tmp_path):
    provider = OllamaProvider(
        _s(tmp_path, local="on", local_server="ollama", local_url="http://a..b")
    )
    with pytest.raises(OcrError):
        provider.transcribe("p", "aGk=")


def test_cli_unparsable_host_exits_1_without_traceback(monkeypatch, tmp_path, capsys):
    for name in ("VISION_PROVIDER", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("QALAM_LOCAL", "on")
    monkeypatch.setenv("QALAM_LOCAL_URL", "http://a..b")
    monkeypatch.setattr(
        sys, "argv",
        ["cli.py", str(_pdf(tmp_path, 1)), "--no-dashboard", "--outdir", str(tmp_path / "o")],
    )
    with pytest.raises(SystemExit) as info:
        cli.main()
    # sys.exit("Error: ...") prints the message to stderr and exits with status 1.
    code = info.value.code
    assert isinstance(code, str) and code.startswith("Error:") and "QALAM_LOCAL_URL" in code
    assert "Traceback" not in capsys.readouterr().err


# --- 2. recorded model pinned for auto-detect targets -----------------------------


class _FakeOcr:
    provider_name = "lmstudio"

    def __init__(self, model_auto, cached):
        self.model_auto = model_auto
        self.model_name = cached

    def resolve_target(self):
        return type("T", (), {"model_auto": self.model_auto})()


def test_worker_pins_recorded_model_for_auto_detect_target():
    worker = OcrWorker(_FakeOcr(True, "B"), None)
    _, model, override = worker._model_for(uuid.uuid4(), "lmstudio", "B")
    assert model == "B" and override == {"model": "B"}


def test_worker_keeps_default_call_shape_for_fixed_model():
    worker = OcrWorker(_FakeOcr(False, "B"), None)
    _, model, override = worker._model_for(uuid.uuid4(), "lmstudio", "B")
    assert model == "B" and override == {}


# --- 3. E4 example per server ----------------------------------------------------


def _e4(tmp_path, **kw):
    s = _s(tmp_path, **kw)
    t = resolve_vision_target(s)
    if t.provider == "lmstudio":
        p = LMStudioProvider(s, t)
        p._session = _Raising(requests.exceptions.InvalidURL("bad"))
        with pytest.raises(VisionConfigError) as info:
            p.check_ready()
    else:
        p = OllamaProvider(s)
        p._session = _Raising(requests.exceptions.InvalidURL("bad"))
        with pytest.raises(VisionConfigError) as info:
            p.check_ready()
    return str(info.value)


def test_e4_example_lmstudio(tmp_path):
    msg = _e4(tmp_path, local="on", local_server="lmstudio", local_model="m")
    assert "QALAM_LOCAL_URL=http://localhost:1234" in msg and "11434" not in msg


def test_e4_example_ollama_local_url(tmp_path):
    msg = _e4(tmp_path, local="on", local_server="ollama", local_url="http://h:1")
    assert msg.endswith("e.g. QALAM_LOCAL_URL=http://localhost:11434.")


def test_e4_example_legacy_ollama_endpoint(tmp_path):
    msg = _e4(tmp_path, vision_provider="ollama")
    assert "QALAM_OLLAMA_URL=http://localhost:11434/api/generate" in msg
