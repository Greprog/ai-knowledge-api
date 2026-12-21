from types import TracebackType
from typing import Self
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.ingestion.application.ports.repositories import (
    AttemptRepository,
    DocumentStateRepository,
    OutboxRepository,
    ChunkRepository,
)
from app.ingestion.infrastructure.persistence.repositories import (
    SQLAlchemyAttemptRepository,
    SQLAlchemyDocumentStateRepository,
    SQLAlchemyOutboxRepository,
    SQLAlchemyChunkRepository
)


class SQLAlchemyIngestionUnitOfWork:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._session_factory = session_factory
        self._session: AsyncSession | None = None

    def _require_session(self) -> AsyncSession:
        if self._session is None:
            raise RuntimeError("Unit of Work is not active.")

        return self._session

    @property
    def attempts(self) -> AttemptRepository:
        return SQLAlchemyAttemptRepository(self._require_session())

    @property
    def document_states(self) -> DocumentStateRepository:
        return SQLAlchemyDocumentStateRepository(self._require_session())

    @property
    def outbox(self) -> OutboxRepository:
        return SQLAlchemyOutboxRepository(self._require_session())

    @property
    def chunks(self) -> ChunkRepository:
        return SQLAlchemyChunkRepository(self._require_session())

    async def __aenter__(self) -> Self:
        if self._session is not None:
            raise RuntimeError("Unit of Work is already active.")

        self._session = self._session_factory()

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._session is None:
            return

        try:
            if exc_type is not None:
                await self.rollback()
        finally:
            await self._session.close()
            self._session = None

    async def commit(self) -> None:
        await self._require_session().commit()

    async def rollback(self) -> None:
        await self._require_session().rollback()
