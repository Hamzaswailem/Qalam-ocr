"""Shared error builder for local model servers (Ollama, LM Studio, Hugging Face)."""
from __future__ import annotations

from urllib.parse import urlsplit

import requests
from urllib3.exceptions import LocationValueError

from qalam.core.exceptions import LocalServerUnavailableError, VisionConfigError

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def server_unreachable(
    server: str, root: str, exc: Exception, *, url_var: str, start_hint: str
) -> LocalServerUnavailableError:
    """E5: the probe could not connect (refused, DNS failure or timeout)."""
    reason = str(exc).replace("\n", " ")[:150] or type(exc).__name__
    message = (
        f"Cannot reach {server} at {root} ({reason}). Start {server} ({start_hint}), "
        f"or set {url_var}=<address of the server> in .env."
    )
    parts = urlsplit(root)
    if (parts.hostname or "") in _LOCAL_HOSTS:
        port = f":{parts.port}" if parts.port else ""
        message += (
            " If Qalam runs in Docker, localhost is the container itself: use "
            f"{url_var}=http://host.docker.internal{port} "
            "(see README, Local mode)."
        )
    return LocalServerUnavailableError(message, env_var=url_var)


def probe_failed(
    server: str, root: str, exc: Exception, *, url_var: str, start_hint: str,
    example: str = "http://localhost:11434",
) -> LocalServerUnavailableError | VisionConfigError:
    """Map a failed probe request (unparsable hosts raise urllib3's LocationParseError, a ValueError) to E4 (malformed URL) or E5 (anything else)."""
    if isinstance(
        exc,
        (requests.exceptions.InvalidURL, requests.exceptions.MissingSchema,
         requests.exceptions.InvalidSchema, LocationValueError),
    ):
        return VisionConfigError(
            f"{url_var}='{root}' is not a valid URL for {server}. Use a full address, "
            f"e.g. {url_var}={example}.",
            env_var=url_var,
        )
    return server_unreachable(server, root, exc, url_var=url_var, start_hint=start_hint)
