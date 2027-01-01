"""Which vision backend to use: pure resolution of the local/API switch.

:func:`resolve_vision_target` turns :class:`~qalam.core.config.Settings` into a
:class:`VisionTarget` without any network call and without side effects. It is
the single place that knows the precedence rules:

    command line > explicit ``QALAM_LOCAL`` > ``VISION_PROVIDER`` > openrouter

Invalid settings raise :class:`~qalam.core.exceptions.VisionConfigError` whose
message names the ``.env`` variable to fix.
"""
from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from qalam.core.config import Settings, is_set
from qalam.core.exceptions import VisionConfigError

DEFAULT_OLLAMA_ROOT = "http://localhost:11434"
DEFAULT_OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
DEFAULT_LMSTUDIO_ROOT = "http://localhost:1234"
DEFAULT_HUGGINGFACE_ROOT = "http://localhost:8080"

def url_example(provider: str, url_var: str) -> str:
    """A well-formed example address for `url_var` of the `provider` server."""
    if provider == "lmstudio":
        return DEFAULT_LMSTUDIO_ROOT
    if provider == "huggingface":
        return DEFAULT_HUGGINGFACE_ROOT
    return DEFAULT_OLLAMA_ENDPOINT if url_var == "QALAM_OLLAMA_URL" else DEFAULT_OLLAMA_ROOT


LOCAL_SERVERS = ("ollama", "lmstudio", "huggingface")
COMMAND_LINE = "command line"

_ON = {"on", "true", "1"}
_OFF = {"off", "false", "0"}


@dataclass(frozen=True)
class VisionTarget:
    """The resolved backend: where pages go and with which model.

    ``model`` is ``None`` while a LM Studio or Hugging Face model still has to be detected
    (``model_auto`` is then ``True``). ``notes`` carries warnings for the
    startup log.
    """

    mode: str  # "local" | "api"
    provider: str  # "openrouter" | "ollama" | "lmstudio" | "huggingface"
    decided_by: str  # "QALAM_LOCAL" | "VISION_PROVIDER" | "command line"
    root_url: str
    endpoint: str
    model: str | None
    model_auto: bool
    url_source: str  # "QALAM_LOCAL_URL" | "QALAM_OLLAMA_URL" | "default"
    url_var: str | None  # the variable to fix when the server is unreachable
    is_cloud: bool
    notes: tuple[str, ...] = ()

    def describe(self, settings: Settings, *, style: str = "log") -> str:
        """One line for the startup log (``style="log"``) or CLI header (``"cli"``).

        Never contains the API key.
        """
        if self.model is not None:
            model = self.model + (" (auto-detected)" if self.model_auto else "")
        else:
            model = "(not detected)"
        if style == "cli":
            concurrency = settings.max_concurrent_requests
            if self.mode == "local":
                return (
                    f"Mode: local ({self.decided_by}) | server: {self.provider} | "
                    f"url: {self.root_url} | model: {model} | concurrency: {concurrency}"
                )
            return (
                f"Mode: api ({self.decided_by}) | provider: {self.provider} | "
                f"model: {model} | concurrency: {concurrency} | "
                f"rate limit: {_rate_limit(settings)}"
            )
        text = (
            f"mode={self.mode} provider={self.provider} url={self.root_url} model={model}"
        )
        if self.is_cloud:
            text += f" rate_limit={_rate_limit(settings)}"
        return f"{text} decided_by={self.decided_by}"


def _rate_limit(settings: Settings) -> str:
    rpm = settings.requests_per_minute
    return f"{rpm:g}/min" if rpm > 0 else "off"


def _bad_switch(raw: str) -> VisionConfigError:
    return VisionConfigError(
        f"QALAM_LOCAL='{raw}' is not valid. Use QALAM_LOCAL=on (local model server) "
        "or QALAM_LOCAL=off (cloud API).",
        env_var="QALAM_LOCAL",
    )


def parse_switch(raw: str) -> bool:
    """``True`` for local (on/true/1), ``False`` for API (off/false/0); else E2."""
    value = raw.strip().lower()
    if value in _ON:
        return True
    if value in _OFF:
        return False
    raise _bad_switch(raw.strip())


def _normalize_url(raw: str, *, var: str, default: str, strip_suffixes: tuple[str, ...]) -> str:
    """Trim, drop known path suffixes and check scheme + host; else E4."""
    url = raw.strip().rstrip("/")
    for suffix in strip_suffixes:
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
            break
    try:
        parts = urlsplit(url)
        valid = parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        valid = False
    if not valid:
        raise VisionConfigError(
            f"{var}='{raw.strip()}' is not a valid URL. Use a full address, "
            f"e.g. {var}={default}.",
            env_var=var,
        )
    return url


def resolve_vision_target(
    settings: Settings, *, decided_by_override: str | None = None
) -> VisionTarget:
    """Decide mode, provider, address and model from settings (pure, no network).

    Raises:
        VisionConfigError: ``QALAM_LOCAL``, ``QALAM_LOCAL_SERVER`` or a URL is invalid.
            Local settings are not validated in API mode.
    """
    if is_set(settings.local):
        local = parse_switch(settings.local)  # type: ignore[arg-type]
        decided_by = "QALAM_LOCAL"
        legacy_ollama = False
    else:
        local = settings.vision_provider == "ollama"
        decided_by = "VISION_PROVIDER"
        legacy_ollama = local
    if decided_by_override:
        decided_by = decided_by_override

    if not local:
        return VisionTarget(
            mode="api",
            provider="openrouter",
            decided_by=decided_by,
            root_url=settings.openrouter_base_url,
            endpoint=settings.openrouter_base_url.rstrip("/") + "/chat/completions",
            model=settings.openrouter_model,
            model_auto=False,
            url_source="default",
            url_var=None,
            is_cloud=True,
        )

    notes: list[str] = []
    server_raw = settings.local_server.strip() if is_set(settings.local_server) else ""
    if legacy_ollama:
        # VISION_PROVIDER=ollama selects Ollama; QALAM_LOCAL_SERVER cannot change that.
        server = "ollama"
        if server_raw and server_raw.lower() != "ollama":
            if is_set(settings.local_url):
                notes.append(
                    f"QALAM_LOCAL_URL={settings.local_url.strip()} is being used for Ollama, "  # type: ignore[union-attr]
                    "because QALAM_LOCAL is not set and VISION_PROVIDER=ollama selects "
                    f"Ollama (QALAM_LOCAL_SERVER={server_raw} is ignored). "
                    f"Add QALAM_LOCAL=on to use {server_raw}."
                )
            else:
                notes.append(
                    f"QALAM_LOCAL_SERVER={server_raw} is ignored because QALAM_LOCAL is not "
                    "set (VISION_PROVIDER=ollama selects Ollama). Add QALAM_LOCAL=on to use it."
                )
    else:
        server = server_raw.lower() or "ollama"
        if server not in LOCAL_SERVERS:
            message = (
                f"QALAM_LOCAL_SERVER='{server_raw}' is not supported. "
                "Use QALAM_LOCAL_SERVER=ollama, QALAM_LOCAL_SERVER=lmstudio "
                "or QALAM_LOCAL_SERVER=huggingface."
            )
            if server in ("tgi", "vllm", "hf"):
                message += " TGI and vLLM are both QALAM_LOCAL_SERVER=huggingface."
            raise VisionConfigError(message, env_var="QALAM_LOCAL_SERVER")

    explicit_url = is_set(settings.local_url)
    explicit_model = settings.local_model.strip() if is_set(settings.local_model) else None  # type: ignore[union-attr]
    default_var = "QALAM_OLLAMA_URL" if legacy_ollama else "QALAM_LOCAL_URL"

    if server == "ollama":
        if explicit_url:
            root = _normalize_url(
                settings.local_url,  # type: ignore[arg-type]
                var="QALAM_LOCAL_URL", default=DEFAULT_OLLAMA_ROOT,
                strip_suffixes=("/api/generate", "/api"),
            )
            endpoint = root + "/api/generate"
            url_source = "QALAM_LOCAL_URL"
        else:
            # Today's behaviour: QALAM_OLLAMA_URL is the full endpoint, used as-is.
            endpoint = settings.ollama_url
            _normalize_url(
                endpoint, var="QALAM_OLLAMA_URL", default=DEFAULT_OLLAMA_ENDPOINT,
                strip_suffixes=(),
            )
            stripped = endpoint.strip().rstrip("/")
            root = stripped[: -len("/api/generate")] if stripped.endswith("/api/generate") else stripped
            url_source = "default" if endpoint == DEFAULT_OLLAMA_ENDPOINT else "QALAM_OLLAMA_URL"
        model = explicit_model or settings.ocr_model
        model_auto = False
    else:  # lmstudio or huggingface; QALAM_OLLAMA_* never apply
        default_root = (
            DEFAULT_HUGGINGFACE_ROOT if server == "huggingface" else DEFAULT_LMSTUDIO_ROOT
        )
        if explicit_url:
            root = _normalize_url(
                settings.local_url,  # type: ignore[arg-type]
                var="QALAM_LOCAL_URL", default=default_root,
                strip_suffixes=("/v1",),
            )
            url_source = "QALAM_LOCAL_URL"
        else:
            root = default_root
            url_source = "default"
        endpoint = root + "/v1/chat/completions"
        model = explicit_model
        model_auto = explicit_model is None

    url_var = url_source if url_source != "default" else default_var
    return VisionTarget(
        mode="local",
        provider=server,
        decided_by=decided_by,
        root_url=root,
        endpoint=endpoint,
        model=model,
        model_auto=model_auto,
        url_source=url_source,
        url_var=url_var,
        is_cloud=False,
        notes=tuple(notes),
    )
