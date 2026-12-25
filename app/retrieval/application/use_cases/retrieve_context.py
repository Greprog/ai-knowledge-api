from app.model_access.embeddings.protocols import EmbeddingsProtocol
from app.retrieval.application.dto_models import (
    RetrievalQuery,
    RetrievalResult,
    RetrievedChunkDTO,
)
from app.retrieval.application.exceptions import InvalidRetrievalQueryError
from app.retrieval.application.ports.repositories import (
    ChunkSearchRepositoryProtocol,
)

class RetrieveContextUseCase:
    def __init__(
        self,
        *,
        embeddings: EmbeddingsProtocol,
        search_repository: ChunkSearchRepositoryProtocol,
    ) -> None:
        self._embeddings = embeddings
        self._search_repository = search_repository

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        normalized_query = query.query_text.strip()
        if not normalized_query:
            raise InvalidRetrievalQueryError("Query text must not be empty.")

        query_embedding = await self._embeddings.embed_query(normalized_query)

        chunks = await self._search_repository.search_similar(
            query_embedding=query_embedding,
            limit=query.top_k,
            min_score=query.min_score,
            document_ids=query.document_ids,
        )

        if not chunks:
            return RetrievalResult(
                query=normalized_query,
                chunks=(),
                formatted_context="",
            )

        formatted_context = self._format_context(chunks)

        return RetrievalResult(
            query=normalized_query,
            chunks=tuple(chunks),
            formatted_context=formatted_context,
        )

    @classmethod
    def _format_context(cls, chunks: list[RetrievedChunkDTO]) -> str:
        blocks = [
            cls._format_single_chunk(index=index, chunk=chunk)
            for index, chunk in enumerate(chunks, start=1)
        ]
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _format_single_chunk(*, index: int, chunk: RetrievedChunkDTO) -> str:
        header_parts: list[str] = [
            f"[Source {index}]",
            f"file={chunk.filename}",
        ]
        if chunk.page_numbers:
            pages = ",".join(str(page) for page in chunk.page_numbers)
            header_parts.append(f"pages={pages}")

        header = " | ".join(header_parts)
        return f"{header}\n{chunk.content}"
