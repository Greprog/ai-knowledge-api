from typing import Protocol
from uuid import UUID

from app.retrieval.application.dto_models import RetrievedChunkDTO


class ChunkSearchRepositoryProtocol(Protocol):
    async def search_similar(
        self,
        *,
        query_embedding: list[float],
        limit: int,
        min_score: float | None = None,
        document_ids: tuple[UUID, ...] | None = None,
    ) -> list[RetrievedChunkDTO]: ...
