"""Business services: OCR transcription, Markdown, and document orchestration.

Services hold the application's domain logic and validation. They depend on
:class:`~qalam.core.config.Settings` and on repositories (database + file storage)
via dependency injection, never on the web framework. They raise
:class:`~qalam.core.exceptions.AppError` subclasses; the API layer maps those to
HTTP responses.

Vision inference backends (OpenRouter / Ollama) live in the
:mod:`qalam.services.vision` subpackage behind the ``VisionProvider`` interface;
per-run observability lives in :mod:`qalam.services.metrics`. Import from the
specific submodule rather than this package — nothing re-exports here.
"""
