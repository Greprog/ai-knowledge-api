from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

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
from app.retrieval.infrastructure.persistence.repositories import (
    PgVectorChunkSearchRepository,
)

_DIMENSIONS = 384


def _basis_vector(axis: int, weight: float = 1.0) -> list[float]:
    vec = [0.0] * _DIMENSIONS
    vec[axis] = weight
    return vec


@dataclass(frozen=True)
class _SeededIds:
    indexed_doc_id: UUID
    unindexed_doc_id: UUID
    superseded_attempt_id: UUID
    active_attempt_id: UUID
    unindexed_attempt_id: UUID
    old_chunk_id: UUID
    close_chunk_id: UUID
    far_chunk_id: UUID
    unindexed_chunk_id: UUID


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_database_engine()
    factory = create_session_factory(engine)
    try:
        yield factory
    finally:
        await engine.dispose()


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def seeded_ids(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[_SeededIds]:
    ids = _SeededIds(
        indexed_doc_id=uuid4(),
        unindexed_doc_id=uuid4(),
        superseded_attempt_id=uuid4(),
        active_attempt_id=uuid4(),
        unindexed_attempt_id=uuid4(),
        old_chunk_id=uuid4(),
        close_chunk_id=uuid4(),
        far_chunk_id=uuid4(),
        unindexed_chunk_id=uuid4(),
    )

    close_vec = [0.0] * _DIMENSIONS
    close_vec[0] = 0.8
    close_vec[1] = 0.6

    far_vec = [0.0] * _DIMENSIONS
    far_vec[0] = 0.6
    far_vec[1] = 0.8

    async with session_factory() as session:
        async with session.begin():
            session.add_all(
                [
                    IngestionAttempt(
                        attempt_id=ids.superseded_attempt_id,
                        document_id=ids.indexed_doc_id,
                        document_version=1,
                        status=IngestionAttemptStatus.SUCCEEDED,
                        filename="guide_v1.pdf",
                        content_type="application/pdf",
                        file_size=1024,
                        source_path="s3://test/guide_v1.pdf",
                    ),
                    IngestionAttempt(
                        attempt_id=ids.active_attempt_id,
                        document_id=ids.indexed_doc_id,
                        document_version=2,
                        status=IngestionAttemptStatus.SUCCEEDED,
                        filename="guide_v2.pdf",
                        content_type="application/pdf",
                        file_size=2048,
                        source_path="s3://test/guide_v2.pdf",
                    ),
                    IngestionAttempt(
                        attempt_id=ids.unindexed_attempt_id,
                        document_id=ids.unindexed_doc_id,
                        document_version=1,
                        status=IngestionAttemptStatus.FAILED,
                        filename="draft.pdf",
                        content_type="application/pdf",
                        file_size=512,
                        source_path="s3://test/draft.pdf",
                    ),
                ]
            )
            await session.flush()

            session.add_all(
                [
                    IngestionDocumentState(
                        document_id=ids.indexed_doc_id,
                        status=IngestionDocumentStatus.INDEXED,
                        active_attempt_id=ids.active_attempt_id,
                        latest_version=2,
                    ),
                    IngestionDocumentState(
                        document_id=ids.unindexed_doc_id,
                        status=IngestionDocumentStatus.NOT_INDEXED,
                        active_attempt_id=None,
                        latest_version=1,
                    ),
                ]
            )

            session.add_all(
                [
                    Chunk(
                        chunk_id=ids.old_chunk_id,
                        document_id=ids.indexed_doc_id,
                        attempt_id=ids.superseded_attempt_id,
                        chunk_index=0,
                        content="Old superseded chunk.",
                        embedding=_basis_vector(0),
                        metadata_={
                            "section_path": "Old",
                            "page_numbers": [1, 2],
                            "token_count": 5,
                        },
                    ),
                    Chunk(
                        chunk_id=ids.close_chunk_id,
                        document_id=ids.indexed_doc_id,
                        attempt_id=ids.active_attempt_id,
                        chunk_index=0,
                        content="Active close chunk.",
                        embedding=close_vec,
                        metadata_={
                            "section_path": "Intro",
                            "page_numbers": [1, 2],
                            "token_count": 12,
                        },
                    ),
                    Chunk(
                        chunk_id=ids.far_chunk_id,
                        document_id=ids.indexed_doc_id,
                        attempt_id=ids.active_attempt_id,
                        chunk_index=1,
                        content="Active far chunk.",
                        embedding=far_vec,
                        metadata_={
                            "section_path": "Details",
                            "token_count": 15,
                        },
                    ),
                    Chunk(
                        chunk_id=ids.unindexed_chunk_id,
                        document_id=ids.unindexed_doc_id,
                        attempt_id=ids.unindexed_attempt_id,
                        chunk_index=0,
                        content="Unindexed document chunk.",
                        embedding=_basis_vector(0),
                        metadata_={},
                    ),
                ]
            )

    try:
        yield ids
    finally:
        doc_ids = (ids.indexed_doc_id, ids.unindexed_doc_id)
        async with session_factory() as session:
            async with session.begin():
                await session.execute(
                    delete(Chunk).where(Chunk.document_id.in_(doc_ids))
                )
                await session.execute(
                    delete(IngestionDocumentState).where(
                        IngestionDocumentState.document_id.in_(doc_ids)
                    )
                )
                await session.execute(
                    delete(IngestionAttempt).where(
                        IngestionAttempt.document_id.in_(doc_ids)
                    )
                )


@pytest.mark.asyncio
async def test_verify_schema_succeeds_on_real_database(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    repository = PgVectorChunkSearchRepository(session_factory=session_factory)
    await repository.verify_schema()


@pytest.mark.asyncio
async def test_search_similar_filters_inactive_attempts_and_orders_by_similarity(
    session_factory: async_sessionmaker[AsyncSession],
    seeded_ids: _SeededIds,
) -> None:
    repository = PgVectorChunkSearchRepository(session_factory=session_factory)

    results = await repository.search_similar(
        query_embedding=_basis_vector(0),
        limit=10,
        document_ids=(seeded_ids.indexed_doc_id, seeded_ids.unindexed_doc_id),
    )

    assert [chunk.chunk_id for chunk in results] == [
        seeded_ids.close_chunk_id,
        seeded_ids.far_chunk_id,
    ]
    assert results[0].filename == "guide_v2.pdf"
    assert results[0].document_version == 2
    assert results[0].score == pytest.approx(0.8, abs=1e-5)
    assert results[0].section_path == "Intro"
    assert results[0].page_numbers == (1, 2)
    assert results[0].token_count == 12

    assert results[1].score == pytest.approx(0.6, abs=1e-5)
    assert results[1].section_path == "Details"
    assert results[1].page_numbers == ()
    assert results[1].token_count == 15


@pytest.mark.asyncio
async def test_search_similar_respects_min_score_and_limit(
    session_factory: async_sessionmaker[AsyncSession],
    seeded_ids: _SeededIds,
) -> None:
    repository = PgVectorChunkSearchRepository(session_factory=session_factory)

    filtered = await repository.search_similar(
        query_embedding=_basis_vector(0),
        limit=10,
        min_score=0.7,
        document_ids=(seeded_ids.indexed_doc_id,),
    )
    assert [chunk.chunk_id for chunk in filtered] == [seeded_ids.close_chunk_id]

    limited = await repository.search_similar(
        query_embedding=_basis_vector(0),
        limit=1,
        document_ids=(seeded_ids.indexed_doc_id,),
    )
    assert [chunk.chunk_id for chunk in limited] == [seeded_ids.close_chunk_id]
