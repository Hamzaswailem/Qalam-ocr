"""Unit tests for the multi-type document source handling.

Covers :mod:`qalam.services.sources` (policy mapping + plain-text→Markdown
helpers) and the generic ``OcrService.transcribe_document`` path for the
non-PDF types, exercised through a fake vision provider (fully offline).
"""
from __future__ import annotations

import pytest

from qalam.services.ocr_service import OcrService
from qalam.services.sources import (
    SourcePolicy,
    is_renderer_gated,
    policy_for,
    plain_text_to_markdown,
)


class FakeVisionProvider:
    """Minimal VisionProvider stand-in returning a fixed transcription."""

    name = "fake"
    model = "fake-model"
    is_cloud = False

    def __init__(self, reply: str = "TRANSCRIBED"):
        self._reply = reply

    def transcribe(self, prompt, image_b64, *, metrics=None, rate_limiter=None):
        return self._reply


@pytest.mark.parametrize(
    "ext,expected",
    [
        (".txt", SourcePolicy.TEXT_TO_MD),
        (".md", SourcePolicy.PASSTHROUGH_MD),
        (".markdown", SourcePolicy.PASSTHROUGH_MD),
        (".png", SourcePolicy.VLM),
        (".jpg", SourcePolicy.VLM),
        (".jpeg", SourcePolicy.VLM),
        (".tiff", SourcePolicy.VLM),
    ],
)
def test_policy_for_maps_known_extensions(ext, expected):
    assert policy_for(f"doc{ext}") is expected


def test_policy_for_unknown_and_renderer_gated():
    assert policy_for("archive.zip") is None
    assert policy_for("noext") is None
    assert is_renderer_gated("deck.pptx") is True
    assert is_renderer_gated("deck.PPTX") is True
    assert is_renderer_gated("doc.docx") is True
    assert is_renderer_gated("plain.md") is False


def test_plain_text_to_markdown_escapes_headers_and_normalizes_blanks():
    src = "# heading\n\n\ntext line"
    md = plain_text_to_markdown(src)
    assert md.startswith("\\# heading")  # leading '#' escaped, not a real header
    assert "text line" in md
    assert "\n\n\n" not in md  # 3+ blank lines collapsed
    assert md.endswith("\n")


def test_plain_text_to_markdown_normalizes_crlf():
    assert plain_text_to_markdown("a\r\nb\r\n") == "a\nb\n"


def test_transcribe_document_text_to_md(tmp_path, settings):
    txt = tmp_path / "n.txt"
    txt.write_text("Some plain text\n\n# Not a real header\n", encoding="utf-8")
    service = OcrService(settings=settings, provider=FakeVisionProvider())
    progress: list[tuple[int, int]] = []
    md = service.transcribe_document(
        txt,
        source_policy=SourcePolicy.TEXT_TO_MD,
        progress_cb=lambda d, t: progress.append((d, t)),
    )
    assert "Some plain text" in md
    assert "\\# Not a real header" in md
    assert progress[-1] == (1, 1)


def test_transcribe_document_passthrough_md(tmp_path, settings):
    md_file = tmp_path / "doc.md"
    md_file.write_text("# Real Heading\n\nbody\n", encoding="utf-8")
    service = OcrService(settings=settings, provider=FakeVisionProvider())
    out = service.transcribe_document(
        md_file, source_policy=SourcePolicy.PASSTHROUGH_MD
    )
    assert out == "# Real Heading\n\nbody\n"


def test_transcribe_document_image_vlm(tmp_path, settings):
    from PIL import Image

    img = tmp_path / "s.png"
    Image.new("RGB", (40, 40), (200, 200, 200)).save(img, format="PNG")
    service = OcrService(
        settings=settings, provider=FakeVisionProvider(reply="PAGE TEXT")
    )
    progress: list[tuple[int, int]] = []
    md = service.transcribe_document(
        img,
        source_policy=SourcePolicy.VLM,
        progress_cb=lambda d, t: progress.append((d, t)),
    )
    assert "<!-- page 1 -->" in md
    assert "PAGE TEXT" in md
    assert progress[-1] == (1, 1)
