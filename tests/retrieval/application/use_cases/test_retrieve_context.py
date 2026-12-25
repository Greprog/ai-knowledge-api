from uuid import UUID, uuid4

import pytest

from app.model_access.embeddings.protocols import EmbeddingModelInfo
from app.model_access.exceptions import ModelInferenceError
from app.retrieval.application.dto_models import (
    RetrievalQuery,
    RetrievalResult,
    RetrievedChunkDTO,
)
from app.retrieval.application.exceptions import (
    InvalidRetrievalQueryError,
    RetrievalStorageError,
)
from app.retrieval.application.use_cases.retrieve_context import (
    RetrieveContextUseCase,
)


class FakeEmbeddings:
    def __init__(
        self,
        *,
        query_embedding: list[float] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._query_embedding = query_embedding or [0.1, 0.2, 0.3]
        self._error = error
        self.called_queries: list[str] = []

    @property
    def model_info(self) -> EmbeddingModelInfo:
        return EmbeddingModelInfo(
            model_name="fake-model",
            model_revision="main",
            dimensions=len(self._query_embedding),
            normalize=True,
            max_input_tokens=512,
        )

    def count_document_tokens(self, text: str) -> int:
        return len(text.split())

    async def embed_query(self, text: str) -> list[float]:
        self.called_queries.append(text)
        if self._error is not None:
            raise self._error
        return list(self._query_embedding)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(self._query_embedding) for _ in texts]


class FakeChunkSearchRepository:
    def __init__(
        self,
        *,
        chunks: list[RetrievedChunkDTO] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._chunks = chunks or []
        self._error = error
        self.calls: list[dict[str, object]] = []

    async def search_similar(
        self,
        *,
        query_embedding: list[float],
        limit: int,
        min_score: float | None = None,
        document_ids: tuple[UUID, ...] | None = None,
    ) -> list[RetrievedChunkDTO]:
        self.calls.append(
            {
                "query_embedding": query_embedding,
                "limit": limit,
                "min_score": min_score,
                "document_ids": document_ids,
            }
        )
        if self._error is not None:
            raise self._error
        return list(self._chunks)


def _make_chunk(
    *,
    filename: str = "guide.pdf",
    content: str = "Section 1\n\nChunk text.",
    score: float = 0.85,
    chunk_index: int = 0,
    page_numbers: tuple[int, ...] = (1, 2),
) -> RetrievedChunkDTO:
    return RetrievedChunkDTO(
        chunk_id=uuid4(),
        document_id=uuid4(),
        attempt_id=uuid4(),
        document_version=1,
        chunk_index=chunk_index,
        filename=filename,
        content=content,
        score=score,
        section_path="Section 1",
        page_numbers=page_numbers,
        token_count=10,
    )


# ---------------------------------------------------------------------------
# A. Query validation and normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw_query", ["", "   ", "\n\t  "])
@pytest.mark.asyncio
async def test_retrieve_rejects_blank_query_without_calling_dependencies(
    raw_query: str,
) -> None:
    embeddings = FakeEmbeddings()
    repository = FakeChunkSearchRepository()
    use_case = RetrieveContextUseCase(
        embeddings=embeddings,
        search_repository=repository,
    )
    query = RetrievalQuery.model_construct(
        query_text=raw_query,
        top_k=5,
        min_score=None,
        document_ids=None,
    )

    with pytest.raises(InvalidRetrievalQueryError):
        await use_case.retrieve(query)

    assert embeddings.called_queries == []
    assert repository.calls == []


@pytest.mark.asyncio
async def test_retrieve_strips_query_and_forwards_all_search_parameters() -> None:
    expected_vector = [0.25, 0.5, 0.75]
    doc_ids = (uuid4(), uuid4())
    embeddings = FakeEmbeddings(query_embedding=expected_vector)
    repository = FakeChunkSearchRepository(chunks=[])
    use_case = RetrieveContextUseCase(
        embeddings=embeddings,
        search_repository=repository,
    )

    result = await use_case.retrieve(
        RetrievalQuery(
            query_text="  What is chunking?  ",
            top_k=7,
            min_score=0.65,
            document_ids=doc_ids,
        )
    )

    assert embeddings.called_queries == ["What is chunking?"]
    assert repository.calls == [
        {
            "query_embedding": expected_vector,
            "limit": 7,
            "min_score": 0.65,
            "document_ids": doc_ids,
        }
    ]
    assert result.query == "What is chunking?"


# ---------------------------------------------------------------------------
# B. Empty results and context formatting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retrieve_returns_empty_result_when_no_chunks_found() -> None:
    embeddings = FakeEmbeddings()
    repository = FakeChunkSearchRepository(chunks=[])
    use_case = RetrieveContextUseCase(
        embeddings=embeddings,
        search_repository=repository,
    )

    result = await use_case.retrieve(RetrievalQuery(query_text="Unknown topic"))

    assert isinstance(result, RetrievalResult)
    assert result.query == "Unknown topic"
    assert result.chunks == ()
    assert result.formatted_context == ""
    assert result.is_empty is True


@pytest.mark.asyncio
async def test_retrieve_formats_multiple_chunks_with_and_without_pages() -> None:
    chunk_with_pages = _make_chunk(
        filename="architecture.pdf",
        content="Architecture > Retrieval\n\nFirst chunk body.",
        page_numbers=(3, 4),
    )
    chunk_without_pages = _make_chunk(
        filename="readme.md",
        content="Setup\n\nSecond chunk body.",
        page_numbers=(),
    )
    embeddings = FakeEmbeddings()
    repository = FakeChunkSearchRepository(
        chunks=[chunk_with_pages, chunk_without_pages]
    )
    use_case = RetrieveContextUseCase(
        embeddings=embeddings,
        search_repository=repository,
    )

    result = await use_case.retrieve(RetrievalQuery(query_text="How does it work?"))

    assert result.is_empty is False
    assert result.chunks == (chunk_with_pages, chunk_without_pages)
    assert result.formatted_context == (
        "[Source 1] | file=architecture.pdf | pages=3,4\n"
        "Architecture > Retrieval\n\nFirst chunk body."
        "\n\n---\n\n"
        "[Source 2] | file=readme.md\n"
        "Setup\n\nSecond chunk body."
    )


# ---------------------------------------------------------------------------
# C. Error propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retrieve_propagates_embedding_error_without_calling_repository() -> None:
    original_error = ModelInferenceError("Embedding failed")
    embeddings = FakeEmbeddings(error=original_error)
    repository = FakeChunkSearchRepository()
    use_case = RetrieveContextUseCase(
        embeddings=embeddings,
        search_repository=repository,
    )

    with pytest.raises(ModelInferenceError) as exc_info:
        await use_case.retrieve(RetrievalQuery(query_text="Valid query"))

    assert exc_info.value is original_error
    assert repository.calls == []


@pytest.mark.asyncio
async def test_retrieve_propagates_storage_error() -> None:
    original_error = RetrievalStorageError("Database unavailable")
    embeddings = FakeEmbeddings()
    repository = FakeChunkSearchRepository(error=original_error)
    use_case = RetrieveContextUseCase(
        embeddings=embeddings,
        search_repository=repository,
    )

    with pytest.raises(RetrievalStorageError) as exc_info:
        await use_case.retrieve(RetrievalQuery(query_text="Valid query"))

    assert exc_info.value is original_error
