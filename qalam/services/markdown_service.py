"""Markdown persistence service.

Owns the "Generate Markdown" step of the pipeline: it takes the raw Markdown the
:class:`~qalam.services.ocr_service.OcrService` produced for a document, applies
light normalization, and hands it to the :class:`~qalam.repositories.storage_repository.StorageRepository`
to be written to ``storage/markdown/{uuid}.md``.

Keeping this as its own seam (rather than writing the string straight from the
worker) gives a single home for any future Markdown post-processing — e.g.
front-matter, a table of contents, or per-document heading normalization —
without the worker or storage layer needing to change.
"""
from __future__ import annotations

from pathlib import Path
from uuid import UUID

from qalam.core.logging import get_logger
from qalam.repositories.storage_repository import StorageRepository

logger = get_logger(__name__)


class MarkdownService:
    """Normalizes generated Markdown and persists it to local storage.

    Constructed with a :class:`StorageRepository` (dependency-injected) so it
    owns no filesystem logic of its own — it only decides *what* the final
    Markdown document should look like, and delegates *where/how* it is written.
    """

    def __init__(self, storage: StorageRepository) -> None:
        self._storage = storage

    def persist(self, document_id: UUID | str, markdown: str) -> Path:
        """Normalize and write a document's Markdown, returning its path.

        Normalization is deliberately minimal so OCR output is preserved
        verbatim: we only guarantee exactly one trailing newline (POSIX text
        files end in ``\\n``) and strip surrounding blank lines.
        """
        logger.debug(
            "persist: document %s, raw markdown %d chars", document_id, len(markdown)
        )
        normalized = markdown.strip() + "\n"
        path = self._storage.write_markdown(document_id, normalized)
        logger.info("Persisted Markdown for document %s (%d chars)", document_id, len(normalized))
        return path
