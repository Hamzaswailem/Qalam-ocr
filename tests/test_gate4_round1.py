"""Gate 4 round 1 regressions: model pinning, probe errors, Docker hint, legacy BR-5."""
from __future__ import annotations

import fitz
import pytest
import requests

from qalam.core.config import Settings
from qalam.core.exceptions import LocalServerUnavailableError, VisionConfigError
from qalam.services.ocr_service import OcrService
from qalam.services.vision.lmstudio import LMStudioProvider, _list_models
from qalam.services.vision.local_errors import server_unreachable
from qalam.services.vision.ollama import OllamaProvider
from qalam.services.vision.target import resolve_vision_target


def _s(tmp_path, **kw) -> Settings:
    return Settings(storage_dir=tmp_path, **kw)


def _pdf(tmp_path, n):
    doc = fitz.open()
    for i in range(n):
        doc.new_page().insert_text((72, 72), f"Page {i + 1} content", fontsize=30)
    path = tmp_path / "g4.pdf"
    doc.save(path)
    doc.close()
    return path


# --- 1. model pinned for a whole run ---------------------------------------------


class _SwappingProvider:
    name = "lmstudio"
    is_cloud = False

    def __init__(self):
        self.detected = ["model-A", "model-B"]
        self.used: list[str | None] = []
        self.service = None

    def check_ready(self, requested_model=None):
        return requested_model or self.detected.pop(0)

    def transcribe(self, prompt, image_b64, *, metrics=None, rate_limiter=None, model=None):
        self.used.append(model)
        if len(self.used) == 1:  # a concurrent upload re-detects mid-run
            self.service.ensure_ready()
        return "text"


def test_pdf_run_pins_detected_model_against_concurrent_recheck(tmp_path):
    provider = _SwappingProvider()
    service = OcrService(
        _s(tmp_path, local="on", local_server="lmstudio", max_concurrent_requests=1),
        provider=provider,
    )
    provider.service = service
    service.transcribe_pdf(_pdf(tmp_path, 3))
    assert provider.used == ["model-A"] * 3


def test_image_run_pins_detected_model(tmp_path):
    provider = _SwappingProvider()
    service = OcrService(_s(tmp_path, local="on", local_server="lmstudio"), provider=provider)
    provider.service = service
    img = tmp_path / "p.png"
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 20, 20), False)
    pix.save(img)
    service.transcribe_image(img)
    assert provider.used == ["model-A"]


# --- 2. probes catch every RequestException --------------------------------------


class _RaisingSession:
    def __init__(self, exc):
        self.exc = exc

    def get(self, *a, **kw):
        raise self.exc


@pytest.mark.parametrize(
    "exc", [requests.TooManyRedirects("loop"), requests.exceptions.ChunkedEncodingError("cut")]
)
def test_lmstudio_probe_other_request_errors_are_E5(exc):
    with pytest.raises(LocalServerUnavailableError):
        _list_models(_RaisingSession(exc), "http://localhost:1234", 5)


@pytest.mark.parametrize(
    "exc", [requests.exceptions.InvalidURL("bad"), requests.exceptions.MissingSchema("x")]
)
def test_lmstudio_probe_invalid_url_names_variable(exc):
    with pytest.raises(VisionConfigError) as info:
        _list_models(_RaisingSession(exc), "http://a..b", 5, url_var="QALAM_LOCAL_URL")
    assert "QALAM_LOCAL_URL" in str(info.value)


def _ollama(tmp_path, exc):
    provider = OllamaProvider(_s(tmp_path, local="on", local_server="ollama"))
    provider._session = _RaisingSession(exc)
    return provider


def test_ollama_probe_other_request_errors_are_E5(tmp_path):
    with pytest.raises(LocalServerUnavailableError):
        _ollama(tmp_path, requests.TooManyRedirects("loop")).check_ready()


def test_ollama_probe_invalid_url_names_variable(tmp_path):
    with pytest.raises(VisionConfigError) as info:
        _ollama(tmp_path, requests.exceptions.InvalidURL("bad")).check_ready()
    assert "QALAM_LOCAL_URL" in str(info.value)


# --- 3. Docker hint without a port ------------------------------------------------


def test_docker_hint_without_port_has_no_trailing_colon():
    err = server_unreachable(
        "Ollama", "http://localhost", OSError("x"), url_var="QALAM_LOCAL_URL", start_hint="h"
    )
    assert "http://host.docker.internal " in str(err)
    assert "host.docker.internal:" not in str(err)


def test_docker_hint_with_port_keeps_port():
    err = server_unreachable(
        "Ollama", "http://localhost:11434", OSError("x"), url_var="U", start_hint="h"
    )
    assert "http://host.docker.internal:11434 " in str(err)


# --- 4. BR-5: legacy ollama with malformed URL still records provider/model -------


def test_legacy_ollama_bad_url_still_reports_provider_and_model(tmp_path):
    settings = _s(tmp_path, vision_provider="ollama", ollama_url="not a url", ocr_model="gemma")
    with pytest.raises(VisionConfigError):
        resolve_vision_target(settings)
    service = OcrService(settings)
    assert service.provider_name == "ollama"
    assert service.model_name == "gemma"


def test_bad_local_switch_still_reports_none(tmp_path):
    service = OcrService(_s(tmp_path, local="maybe"))
    assert service.provider_name is None
    assert service.model_name is None
