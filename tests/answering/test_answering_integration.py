from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import UUID, uuid4

import httpx2
import pytest
import pytest_asyncio
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.answering.application.dto_models import AnswerRequest
from app.answering.application.use_cases.answer_question import (
    _NO_CONTEXT_ANSWER,
)
from app.answering.infrastructure.dependencies import (
    build_answer_question_use_case,
)
from app.core.config import settings
from app.core.database import create_database_engine, create_session_factory
from app.ingestion.domain.enums import (
    IngestionAttemptStatus,
    IngestionDocumentStatus,
)
from app.ingestion.infrastructure.persistence.orm_models import (
    Chunk,
    IngestionAttempt,
    IngestionDocumentState,
)
from app.model_access.embeddings.providers.sentence_transformers import (
    SentenceTransformersEmbeddingsAdapter,
)
from app.model_access.generation.models import GenerationParameters
from app.model_access.generation.providers.ollama import (
    OllamaGenerationAdapter,
)
from app.retrieval.infrastructure.dependencies import (
    build_retrieve_context_use_case,
)


@dataclass(frozen=True)
class _SeededKnowledgeBase:
    document_id: UUID
    attempt_id: UUID
    chunk_id: UUID


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_database_engine()
    factory = create_session_factory(engine)
    try:
        yield factory
    finally:
        await engine.dispose()


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def embeddings_adapter() -> SentenceTransformersEmbeddingsAdapter:
    adapter = SentenceTransformersEmbeddingsAdapter(settings.embeddings)
    await adapter.initialize()
    return adapter


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def seeded_kb(
    session_factory: async_sessionmaker[AsyncSession],
    embeddings_adapter: SentenceTransformersEmbeddingsAdapter,
) -> AsyncIterator[_SeededKnowledgeBase]:
    ids = _SeededKnowledgeBase(
        document_id=uuid4(),
        attempt_id=uuid4(),
        chunk_id=uuid4(),
    )

    chunk_text = (
        "Project Zephyr uses PostgreSQL 16 with the pgvector extension "
        "and a 384-dimensional BGE embedding model for semantic search."
    )
    vectors = await embeddings_adapter.embed_documents([chunk_text])

    async with session_factory() as session:
        async with session.begin():
            session.add(
                IngestionAttempt(
                    attempt_id=ids.attempt_id,
                    document_id=ids.document_id,
                    document_version=1,
                    status=IngestionAttemptStatus.SUCCEEDED,
                    filename="zephyr_architecture.pdf",
                    content_type="application/pdf",
                    file_size=2048,
                    source_path="s3://test/zephyr_architecture.pdf",
                )
            )
            await session.flush()

            session.add(
                IngestionDocumentState(
                    document_id=ids.document_id,
                    status=IngestionDocumentStatus.INDEXED,
                    active_attempt_id=ids.attempt_id,
                    latest_version=1,
                )
            )

            session.add(
                Chunk(
                    chunk_id=ids.chunk_id,
                    document_id=ids.document_id,
                    attempt_id=ids.attempt_id,
                    chunk_index=0,
                    content=chunk_text,
                    embedding=vectors[0],
                    metadata_={
                        "section_path": "Architecture > Storage",
                        "page_numbers": [4, 5],
                        "token_count": embeddings_adapter.count_document_tokens(
                            chunk_text
                        ),
                    },
                )
            )

    try:
        yield ids
    finally:
        async with session_factory() as session:
            async with session.begin():
                await session.execute(
                    delete(Chunk).where(Chunk.document_id == ids.document_id)
                )
                await session.execute(
                    delete(IngestionDocumentState).where(
                        IngestionDocumentState.document_id == ids.document_id
                    )
                )
                await session.execute(
                    delete(IngestionAttempt).where(
                        IngestionAttempt.document_id == ids.document_id
                    )
                )


# ---------------------------------------------------------------------------
# A. End-to-end grounded answering and multi-turn history
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_end_to_end_grounded_answering_with_conversation_history(
    session_factory: async_sessionmaker[AsyncSession],
    embeddings_adapter: SentenceTransformersEmbeddingsAdapter,
    seeded_kb: _SeededKnowledgeBase,
) -> None:
    retriever = await build_retrieve_context_use_case(
        session_factory=session_factory,
        embeddings=embeddings_adapter,
    )

    async with httpx2.AsyncClient(
        base_url=settings.ollama_base_url,
        timeout=settings.ollama_timeout_seconds,
    ) as client:
        generator = OllamaGenerationAdapter(
            client=client,
            model=settings.ollama_model,
            default_parameters=GenerationParameters(temperature=0.0),
        )
        answering = build_answer_question_use_case(
            retriever=retriever,
            generator=generator,
        )

        session_id = f"integration-session-{uuid4()}"

        first_response = await answering.answer(
            AnswerRequest(
                question="What database and embedding dimension does Project Zephyr use?",
                session_id=session_id,
                document_ids=(seeded_kb.document_id,),
            )
        )

        assert first_response.is_grounded is True
        assert first_response.model_name == settings.ollama_model
        assert len(first_response.sources) == 1
        assert first_response.sources[0].chunk_id == seeded_kb.chunk_id
        assert first_response.formatted_sources == (
            "* [Source 1] zephyr_architecture.pdf (pages 4, 5)"
        )
        assert "16" in first_response.answer or "384" in first_response.answer

        follow_up_response = await answering.answer(
            AnswerRequest(
                question="Which extension is enabled on that database?",
                session_id=session_id,
                document_ids=(seeded_kb.document_id,),
            )
        )

        assert follow_up_response.is_grounded is True
        assert "pgvector" in follow_up_response.answer.lower()


# ---------------------------------------------------------------------------
# B. Empty context guard on real database
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_end_to_end_returns_fallback_when_no_chunks_match_filter(
    session_factory: async_sessionmaker[AsyncSession],
    embeddings_adapter: SentenceTransformersEmbeddingsAdapter,
    seeded_kb: _SeededKnowledgeBase,
) -> None:
    retriever = await build_retrieve_context_use_case(
        session_factory=session_factory,
        embeddings=embeddings_adapter,
    )

    async with httpx2.AsyncClient(
        base_url=settings.ollama_base_url,
        timeout=settings.ollama_timeout_seconds,
    ) as client:
        generator = OllamaGenerationAdapter(
            client=client,
            model=settings.ollama_model,
        )
        answering = build_answer_question_use_case(
            retriever=retriever,
            generator=generator,
        )

        response = await answering.answer(
            AnswerRequest(
                question="What database does Project Zephyr use?",
                document_ids=(uuid4(),),
            )
        )

        assert response.is_grounded is False
        assert response.answer == _NO_CONTEXT_ANSWER
        assert response.sources == ()
        assert response.formatted_sources == ""
        assert response.model_name is None
