"""Document source types and per-type transcription policies.

This is the *front-end* of the pipeline: it maps an uploaded file's type to a
:class:`SourcePolicy` describing how that type becomes Markdown, and provides
the small helpers (page-image extraction, plain-text→Markdown conversion) the
service uses for each policy.

The PDF path is deliberately **not** routed through here in any way that changes
behavior: the worker still calls ``OcrService.transcribe_pdf`` verbatim for
PDFs, so its parsing logic and results are guaranteed unchanged. This module
only covers the *new* non-PDF types.
"""
from __future__ import annotations

import enum
from pathlib import Path

from qalam.core.config import Settings, get_settings
from qalam.core.exceptions import OcrError, UnsupportedFileTypeError
from qalam.core.logging import get_logger

logger = get_logger(__name__)


@enum.unique
class SourcePolicy(enum.Enum):
    """How a document type is converted to Markdown."""

    # Render the document to page images and transcribe each with the vision
    # model (requires a renderer for office formats).
    VLM = "vlm"
    # Plain text input, converted to Markdown locally with NO vision model.
    TEXT_TO_MD = "text_to_md"
    # Input is already Markdown; take it verbatim.
    PASSTHROUGH_MD = "passthrough_md"


# Extension -> policy. Only types we can actually process today are listed; the
# renderer-gated office formats (docx/pptx -> VLM) are registered separately so
# the API can recognise them but their extractor reports the missing renderer.
SOURCE_POLICIES: dict[str, SourcePolicy] = {
    ".txt": SourcePolicy.TEXT_TO_MD,
    ".md": SourcePolicy.PASSTHROUGH_MD,
    ".markdown": SourcePolicy.PASSTHROUGH_MD,
    ".png": SourcePolicy.VLM,
    ".jpg": SourcePolicy.VLM,
    ".jpeg": SourcePolicy.VLM,
    ".tif": SourcePolicy.VLM,
    ".tiff": SourcePolicy.VLM,
    ".bmp": SourcePolicy.VLM,
    ".webp": SourcePolicy.VLM,
}

# Office formats that need a renderer (LibreOffice) for VLM. Recognised for the
# API but the extractor raises a clear, actionable error until a renderer is
# installed.
RENDERER_GATED: dict[str, SourcePolicy] = {
    ".docx": SourcePolicy.VLM,
    ".pptx": SourcePolicy.VLM,
}


def policy_for(filename: str) -> SourcePolicy | None:
    """Resolve a filename's policy, or None if the type is unsupported."""
    return SOURCE_POLICIES.get(Path(filename).suffix.lower())


def is_renderer_gated(filename: str) -> bool:
    """True if the extension is a known type but its VLM needs a renderer."""
    return Path(filename).suffix.lower() in RENDERER_GATED


def extract_page_images(image_path: Path) -> list[Path]:
    """Expand a single (possibly multi-frame) image into per-page PNG files.

    Uses the same Pillow downscale cap as the service. Each returned Path is a
    temporary PNG that the caller is responsible for cleaning up.
    """
    from PIL import Image

    settings: Settings = get_settings()
    max_side = settings.ocr_max_image_side
    if image_path.suffix.lower() in {".tif", ".tiff"}:
        try:
            img = Image.open(image_path)
        except Exception as exc:  # pragma: no cover - I/O guard
            raise OcrError(f"Could not read image {image_path.name}: {exc}") from exc
        pages: list[Path] = []
        import tempfile

        frame = 0
        while True:
            try:
                img.seek(frame)
            except EOFError:
                break
            rgb = img.convert("RGB")
            rgb.thumbnail((max_side, max_side))
            tmp = Path(tempfile.mktemp(suffix=".png", prefix=f"{image_path.stem}-{frame}-"))
            rgb.save(tmp, format="PNG")
            pages.append(tmp)
            frame += 1
        img.close()
        return pages

    # Single-page raster.
    settings_png = _image_file_to_png(image_path)
    return [settings_png]


def _image_file_to_png(image_path: Path) -> Path:
    """Downscale + convert a single image to a temp PNG (reuses the service cap)."""
    from PIL import Image

    settings: Settings = get_settings()
    max_side = settings.ocr_max_image_side
    try:
        img = Image.open(image_path)
        rgb = img.convert("RGB")
        rgb.thumbnail((max_side, max_side))
        import tempfile

        tmp = Path(tempfile.mktemp(suffix=".png", prefix=f"{image_path.stem}-"))
        rgb.save(tmp, format="PNG")
        img.close()
        return tmp
    except Exception as exc:
        raise OcrError(f"Could not read image {image_path.name}: {exc}") from exc


def plain_text_to_markdown(text: str) -> str:
    """Convert arbitrary plain text to a Markdown document (no vision model).

    Lightweight, non-lossy: escapes nothing that would be misinterpreted, but
    wraps lines into paragraphs and escapes leading '#' headers so the original
    text is preserved rather than reinterpreted as Markdown structure. Tabs are
    preserved for indented content.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    for raw in lines:
        line = raw.rstrip()
        if line.startswith("#"):
            # Escape a leading header marker so plain text isn't turned into an
            # unintended heading when it's viewed as Markdown.
            line = "\\" + line
        out.append(line)
    md = "\n".join(out)
    # Normalise 3+ consecutive blank lines into a single blank line.
    import re

    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    return md


def load_markdown_passthrough(path: Path) -> str:
    """Read a Markdown source file verbatim (PASSTHROUGH_MD policy)."""
    return path.read_text(encoding="utf-8")


def load_plain_text(path: Path) -> str:
    """Read a plain-text file as UTF-8 (TEXT_TO_MD policy source)."""
    return path.read_text(encoding="utf-8", errors="replace")
