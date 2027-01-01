"""Checks that the operator-facing files (`.env.example`, compose, README) match the switch."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_VARS = ("QALAM_LOCAL", "QALAM_LOCAL_SERVER", "QALAM_LOCAL_URL", "QALAM_LOCAL_MODEL")


def test_env_example_has_switch_and_all_local_vars():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"^QALAM_LOCAL=off\s*$", text, re.M)
    for var in LOCAL_VARS:
        assert re.search(rf"^#?\s*{var}=", text, re.M), var
    # The old uncommented VISION_PROVIDER line is gone (it would override nothing, but confuse).
    assert not re.search(r"^VISION_PROVIDER=", text, re.M)


def test_compose_passes_local_vars_and_host_gateway():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for var in LOCAL_VARS:
        assert f'{var}: "${{{var}:-}}"' in text, var
    assert "VISION_PROVIDER:" in text
    assert re.search(r'^\s+- "host\.docker\.internal:host-gateway"', text, re.M)


def test_readme_documents_local_mode():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for needle in (
        "QALAM_LOCAL=on",
        "QALAM_LOCAL_SERVER=lmstudio",
        "host.docker.internal",
        "Docker 20.10",
        "0.4.0",
        "LOCAL_MODEL_UNAVAILABLE",
        "--local-server",
    ):
        assert needle in text, needle


def test_readme_both_modes_block_differs_by_one_line():
    """SC-2: the two `.env` examples in the README differ only in the QALAM_LOCAL line."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("## API or local: one switch", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```ini\n(.*?)```", section, re.S)
    assert len(blocks) == 2
    api, local = (b.strip().splitlines() for b in blocks)
    assert len(api) == len(local)
    differing = [(a, b) for a, b in zip(api, local) if a != b]
    assert differing == [("QALAM_LOCAL=off", "QALAM_LOCAL=on")]


def test_readme_keeps_arabic_curl_example():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert '{"content":"# العنوان\\n\\nنص مصحح"}' in text


def test_readme_documents_huggingface():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for needle in (
        "QALAM_LOCAL_SERVER=huggingface",
        "text-generation-inference",
        "vllm serve",
        "8080",
        "Qwen2.5-VL",
        "vision model",
        "huggingface.co",
    ):
        assert needle in text, needle


def test_env_example_mentions_huggingface():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "huggingface" in text and "8080" in text


def test_compose_comment_mentions_huggingface():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "Hugging Face" in text and "8080" in text
