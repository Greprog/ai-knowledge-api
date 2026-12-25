from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.model_access.embeddings.protocols import EmbeddingsProtocol
from app.retrieval.application.ports.protocols import ContextRetrieverProtocol
from app.retrieval.application.use_cases.retrieve_context import (
    RetrieveContextUseCase,
)
from app.retrieval.infrastructure.persistence.repositories import (
    PgVectorChunkSearchRepository,
)


async def build_retrieve_context_use_case (
    *,
    session_factory: async_sessionmaker[AsyncSession],
    embeddings: EmbeddingsProtocol,
    verify_schema: bool = True,
) -> ContextRetrieverProtocol:
    search_repository = PgVectorChunkSearchRepository(
        session_factory=session_factory,
    )
    if verify_schema:
        await search_repository.verify_schema()

    return RetrieveContextUseCase(
        embeddings=embeddings,
        search_repository=search_repository,
    )
