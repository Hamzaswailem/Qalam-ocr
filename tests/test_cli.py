"""Tests for the command-line interface: flags, preflight, header and exit codes."""
from __future__ import annotations

import sys

import pytest

import cli
from tests.test_vision_mode import FakeNet, _pdf


def _args(*argv):
    ap = cli.build_parser()
    return ap, ap.parse_args(["in.pdf", *argv])


def _settings(monkeypatch, *argv, env=None):
    for name in ("VISION_PROVIDER", "OPENROUTER_API_KEY", "QALAM_LOCAL"):
        monkeypatch.delenv(name, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    ap, args = _args(*argv)
    return cli.build_settings(args, ap)


def _run(monkeypatch, tmp_path, *argv, env=None, pdf=True):
    for name in ("VISION_PROVIDER", "OPENROUTER_API_KEY", "QALAM_LOCAL"):
        monkeypatch.delenv(name, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    target = _pdf(tmp_path, 1) if pdf else tmp_path / "missing.pdf"
    monkeypatch.setattr(
        sys, "argv",
        ["cli.py", str(target), "--no-dashboard", "--outdir", str(tmp_path / "out"), *argv],
    )
    cli.main()


def test_flag_mapping(monkeypatch):
    s, by = _settings(monkeypatch, "--local")
    assert (s.local, s.local_server, by) == ("on", None, "command line")
    s, by = _settings(monkeypatch, "--api")
    assert (s.local, by) == ("off", "command line")
    s, by = _settings(monkeypatch, "--local-server", "lmstudio")
    assert (s.local, s.local_server) == ("on", "lmstudio")  # implies --local
    s, _ = _settings(monkeypatch, "--provider", "ollama")
    assert (s.local, s.local_server) == ("on", "ollama")
    s, _ = _settings(monkeypatch, "--provider", "lmstudio")
    assert (s.local, s.local_server) == ("on", "lmstudio")
    s, _ = _settings(monkeypatch, "--provider", "openrouter")
    assert s.local == "off"
    s, by = _settings(monkeypatch, "--dpi", "150", "--concurrency", "2")
    assert (s.local, by, s.ocr_dpi, s.max_concurrent_requests) == (None, None, 150, 2)


@pytest.mark.parametrize(
    "argv",
    [
        ["--local", "--api"],
        ["--api", "--local-server", "ollama"],
        ["--provider", "openrouter", "--local"],
        ["--provider", "openrouter", "--local-server", "ollama"],
        ["--provider", "ollama", "--api"],
        ["--provider", "ollama", "--local-server", "lmstudio"],
    ],
)
def test_conflicting_flags_exit_2(monkeypatch, argv):
    with pytest.raises(SystemExit) as info:
        _settings(monkeypatch, *argv)
    assert info.value.code == 2


def test_api_missing_key_exit_1_no_network(monkeypatch, tmp_path, capsys):
    net = FakeNet(monkeypatch)
    with pytest.raises(SystemExit) as info:
        _run(monkeypatch, tmp_path, "--api")
    assert isinstance(info.value.code, str)  # a message: Python exits with status 1
    assert info.value.code.startswith("Error: ") and "OPENROUTER_API_KEY" in info.value.code
    assert net.urls == []


def test_legacy_openrouter_missing_key_exits_1_before_any_page(monkeypatch, tmp_path):
    net = FakeNet(monkeypatch)
    with pytest.raises(SystemExit) as info:
        _run(monkeypatch, tmp_path, env={"VISION_PROVIDER": "openrouter"})
    assert "OPENROUTER_API_KEY" in str(info.value.code)
    assert net.posts() == []


def test_provider_ollama_beats_switch_off(monkeypatch):
    s, _ = _settings(monkeypatch, "--provider", "ollama", env={"QALAM_LOCAL": "off"})
    assert s.local == "on"


def test_model_flag_targets_active_mode(monkeypatch):
    s, _ = _settings(monkeypatch, "--local", "--model", "llava:7b")
    assert s.local_model == "llava:7b" and s.openrouter_model != "llava:7b"
    s, _ = _settings(monkeypatch, "--api", "--model", "vendor/model")
    assert s.openrouter_model == "vendor/model" and s.local_model is None
    s, _ = _settings(monkeypatch, "--model", "x", env={"QALAM_LOCAL": "on"})
    assert s.local_model == "x"
    s, _ = _settings(monkeypatch, "--model", "y", env={"VISION_PROVIDER": "ollama"})
    assert s.local_model == "y"
    s, _ = _settings(monkeypatch, "--model", "z")
    assert s.openrouter_model == "z"


def test_cli_header_local_and_api(monkeypatch, tmp_path, capsys):
    net = FakeNet(monkeypatch)
    _run(monkeypatch, tmp_path, "--local")
    err = capsys.readouterr().err
    assert (
        "Mode: local (command line) | server: ollama | url: http://localhost:11434 | "
        "model: qwen2.5vl:7b | concurrency: 3"
    ) in err
    assert (tmp_path / "out" / "doc.md").exists()
    assert all("openrouter.ai" not in u for _, u in net.urls)  # local run: no cloud traffic
    _run(monkeypatch, tmp_path, env={"QALAM_LOCAL": "off", "OPENROUTER_API_KEY": "sk-cli-secret"})
    assert any("openrouter.ai" in u for _, u in net.urls)
    err = capsys.readouterr().err
    assert (
        "Mode: api (QALAM_LOCAL) | provider: openrouter | "
        "model: qwen/qwen3-vl-235b-a22b-instruct | concurrency: 3 | rate limit: 20/min"
    ) in err
    assert "sk-cli-secret" not in err


def test_decided_by_command_line(monkeypatch):
    _, by = _settings(monkeypatch, "--api")
    assert by == "command line"
    _, by = _settings(monkeypatch)
    assert by is None


def test_target_missing_exits_1_before_preflight(monkeypatch, tmp_path):
    net = FakeNet(monkeypatch)
    with pytest.raises(SystemExit) as info:
        _run(monkeypatch, tmp_path, "--local", pdf=False)
    assert "Not found" in str(info.value.code)
    assert net.urls == []


# --- Hugging Face (TGI or vLLM) ------------------------------------------------------


def test_hf_flag_mapping(monkeypatch):
    s, by = _settings(monkeypatch, "--local-server", "huggingface")
    assert (s.local, s.local_server, by) == ("on", "huggingface", "command line")
    s, by = _settings(monkeypatch, "--provider", "huggingface")
    assert (s.local, s.local_server, by) == ("on", "huggingface", "command line")


@pytest.mark.parametrize(
    "argv",
    [
        ["--provider", "huggingface", "--api"],
        ["--provider", "huggingface", "--local-server", "lmstudio"],
        ["--provider", "lmstudio", "--local-server", "huggingface"],
        ["--api", "--local-server", "huggingface"],
    ],
)
def test_hf_conflicts_exit_2(monkeypatch, argv):
    with pytest.raises(SystemExit) as info:
        _settings(monkeypatch, *argv)
    assert info.value.code == 2


def test_hf_preflight_refused_exit_1_before_any_page(monkeypatch, tmp_path):
    from tests.test_huggingface import HFNet

    net = HFNet(monkeypatch, refuse=True)
    with pytest.raises(SystemExit) as info:
        _run(monkeypatch, tmp_path, "--local-server", "huggingface")
    assert isinstance(info.value.code, str) and info.value.code.startswith("Error: ")
    assert "QALAM_LOCAL_URL" in info.value.code and "Cannot reach TGI or vLLM" in info.value.code
    assert net.posts() == []


def test_hf_model_flag_sets_local_model(monkeypatch):
    s, _ = _settings(monkeypatch, "--local-server", "huggingface", "--model", "Qwen/x")
    assert s.local_model == "Qwen/x"


def test_hf_cli_header(monkeypatch, tmp_path, capsys):
    from tests.test_huggingface import MODEL, HFNet

    net = HFNet(monkeypatch)
    _run(monkeypatch, tmp_path, "--local-server", "huggingface")
    err = capsys.readouterr().err
    assert (
        "Mode: local (command line) | server: huggingface | url: http://localhost:8080 | "
        f"model: {MODEL} (auto-detected) | concurrency: 3"
    ) in err
    assert (tmp_path / "out" / "doc.md").exists()
    assert all("openrouter.ai" not in u and "huggingface.co" not in u for u in net.urls)
