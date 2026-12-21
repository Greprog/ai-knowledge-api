from typing import Protocol

from app.retrieval.application.dto_models import (
    RetrievalQuery,
    RetrievalResult,
)


class ContextRetrieverProtocol(Protocol):
    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult: ...
