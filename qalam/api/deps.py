"""FastAPI dependency providers.

Central place that assembles the per-request object graph (repository -> service)
from the request-scoped database session, plus accessors for the app-level
singletons (settings, storage repository, the OCR worker). Routes declare these
via ``Depends`` so they never construct their own collaborators, which keeps
business logic out of the route functions and makes everything easy to
override in tests.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from qalam.core.config import Settings, get_settings
from qalam.database.session import get_db_session
from qalam.repositories.document_repository import DocumentRepository
from qalam.repositories.storage_repository import StorageRepository
from qalam.services.document_service import DocumentService
from qalam.workers.ocr_worker import OcrWorker

SettingsDep = Annotated[Settings, Depends(get_settings)]
SessionDep = Annotated[AsyncSession, Depends(get_db_session)]


def get_storage_repository(settings: SettingsDep) -> StorageRepository:
    """Provide a storage repository bound to the current settings."""
    return StorageRepository(settings)


StorageRepoDep = Annotated[StorageRepository, Depends(get_storage_repository)]


def get_worker(request: Request) -> OcrWorker:
    """Return the singleton OCR worker created during app startup."""
    return request.app.state.ocr_worker


WorkerDep = Annotated[OcrWorker, Depends(get_worker)]


def get_document_service(
    session: SessionDep,
    storage: StorageRepoDep,
    settings: SettingsDep,
    worker: WorkerDep,
) -> DocumentService:
    """Provide a request-scoped document service.

    The worker is injected so `delete_document` can cancel an active/queued
    OCR run, and so uploads record the provider/model they will run with.
    """
    return DocumentService(DocumentRepository(session), storage, settings, worker=worker)


DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
