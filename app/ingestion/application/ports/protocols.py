from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Protocol
from uuid import UUID

from app.ingestion.application.dto_models import DocumentSource, IngestionAccepted, StoredFile
from app.ingestion.domain.models import Chunk, IngestionAttempt



class IngestionProtocol(Protocol):

    async def ingest_document(
        self,
        source: DocumentSource,
        content: AsyncIterator[bytes],
    ) -> IngestionAccepted:
        ...


class FileStorageProtocol(Protocol):
    async def store(
        self,
        attempt_id: UUID,
        source: DocumentSource,
        content: AsyncIterator[bytes],
    ) -> StoredFile:
        ...

    def open_file(
        self,
        source_path: str,
    ) -> AbstractAsyncContextManager[Path]:
        ...

    async def delete(self, source_path: str) -> None:
        ...


class IngestionPipelineProtocol(Protocol):
    async def process(
        self,
        attempt: IngestionAttempt,
    ) -> list[Chunk]:
        ...


class TaskDispatcherProtocol(Protocol):
    async def dispatch_attempt(self, attempt_id: UUID) -> None:
        ...