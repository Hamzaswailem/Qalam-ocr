"""Data-access layer (repositories).

Each repository is the single place that talks to one backing store:

  * :class:`~qalam.repositories.document_repository.DocumentRepository` — the SQL
    database (document rows).
  * :class:`~qalam.repositories.storage_repository.StorageRepository` — the local
    filesystem (PDF and Markdown bytes).

Repositories are pure data access; business rules and validation live in the
service layer. Import from the specific submodule rather than this package —
nothing re-exports here.
"""
