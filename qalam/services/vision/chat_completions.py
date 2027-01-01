"""Helpers shared by providers that speak the OpenAI-compatible chat-completions API.

Used by OpenRouter (cloud) and LM Studio and Hugging Face (local). Only request building and
response decoding live here; URLs, headers, retries and cost accounting stay in
each provider. Error texts are prefixed with the provider ``label`` (e.g.
``openrouter`` or ``lmstudio`` or ``huggingface``).
"""
from __future__ import annotations

from typing import Any

from qalam.core.exceptions import OcrError
from qalam.core.logging import get_logger

logger = get_logger(__name__)


def build_messages(prompt: str, image_b64: str) -> list[dict[str, Any]]:
    """The single user message: the prompt text plus the page as a PNG data URL."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ],
        }
    ]


def decode_json(response: Any, label: str) -> Any:
    """Parse a 200 response body as JSON, turning a bad body into an :class:`OcrError`."""
    try:
        return response.json()
    except ValueError as exc:
        # A 200 with a non-JSON body (HTML gateway page, empty/truncated
        # body) would otherwise raise a bare JSONDecodeError that isn't an
        # OcrError — wrap it so callers see a meaningful, catchable error.
        snippet = (response.text or "")[:200].replace("\n", " ")
        raise OcrError(
            f"{label}: non-JSON response body (HTTP {response.status_code}): {snippet!r}"
        ) from exc


def extract_content(data: Any, label: str) -> str:
    """Pull the transcription out of a chat-completions response body.

    A server can return HTTP 200 with an ``error`` object in the body (e.g. when
    the upstream provider fails mid-request), so that case is checked explicitly
    rather than trusting the status code alone.
    """
    if not isinstance(data, dict):
        raise OcrError(f"{label}: unexpected response type: {type(data).__name__}")
    if "error" in data:
        error = data["error"] or {}
        message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
        raise OcrError(f"{label}: provider error: {message}")
    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise OcrError(f"{label}: malformed response: {exc}") from exc
    finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
    if finish_reason == "length":
        # The response was cut off at max_tokens mid-generation — otherwise
        # indistinguishable from a genuinely short/complete page.
        logger.warning(
            "%s: response truncated at max_tokens (finish_reason=length, "
            "%d chars) — page content may be incomplete",
            label, len(content or ""),
        )
    return (content or "").strip()
