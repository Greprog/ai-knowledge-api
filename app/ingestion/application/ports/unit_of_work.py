from types import TracebackType
from typing import Protocol, Self

from app.ingestion.application.ports.repositories import (
    AttemptRepository,
    OutboxRepository,
    DocumentStateRepository,
    ChunkRepository,
)


class IngestionUnitOfWork(Protocol):
    attempts: AttemptRepository
    outbox: OutboxRepository
    document_states: DocumentStateRepository
    chunks: ChunkRepository


    async def __aenter__(self) -> Self:
        ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        ...

    async def commit(self) -> None:
        ...

    async def rollback(self) -> None:
        ...