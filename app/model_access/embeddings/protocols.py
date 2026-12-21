from typing import Protocol

from app.model_access.embeddings.models import EmbeddingModelInfo


class EmbeddingsProtocol(Protocol):

    @property
    def model_info(self) -> EmbeddingModelInfo: ...

    def count_document_tokens(self, text: str) -> int: ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]: ...