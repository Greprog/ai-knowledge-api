from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError

from app.retrieval.application.dto_models import RetrievedChunkDTO
from app.retrieval.application.exceptions import RetrievalStorageError
from app.retrieval.infrastructure.persistence.repositories import (
    PgVectorChunkSearchRepository,
)


def _make_fake_session_factory(
    *,
    rows: list[SimpleNamespace] | None = None,
    execute_error: Exception | None = None,
) -> tuple[MagicMock, AsyncMock]:
    session = AsyncMock()

    if execute_error is not None:
        session.execute.side_effect = execute_error
    else:
        result = MagicMock()
        result.all.return_value = rows or []
        session.execute.return_value = result

    context_manager = AsyncMock()
    context_manager.__aenter__.return_value = session
    context_manager.__aexit__.return_value = None

    session_factory = MagicMock(return_value=context_manager)
    return session_factory, session


def _make_db_row(
    *,
    distance: float = 0.2,
    metadata_: dict[str, object] | None = None,
    chunk_index: int = 3,
    document_version: int = 2,
    filename: str = "architecture.pdf",
    content: str = "Section 1\n\nSome content.",
) -> SimpleNamespace:
    return SimpleNamespace(
        chunk_id=uuid4(),
        document_id=uuid4(),
        attempt_id=uuid4(),
        chunk_index=chunk_index,
        content=content,
        metadata_=metadata_,
        document_version=document_version,
        filename=filename,
        distance=distance,
    )


# ---------------------------------------------------------------------------
# A. Early exit and session lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_similar_returns_empty_list_without_db_call_when_document_ids_empty() -> None:
    session_factory, _ = _make_fake_session_factory()
    repository = PgVectorChunkSearchRepository(session_factory=session_factory)

    result = await repository.search_similar(
        query_embedding=[0.1, 0.2, 0.3],
        limit=5,
        document_ids=(),
    )

    assert result == []
    session_factory.assert_not_called()


@pytest.mark.asyncio
async def test_search_similar_maps_rows_to_retrieved_chunk_dtos() -> None:
    row = _make_db_row(
        distance=0.15,
        metadata_={
            "section_path": "  1. Overview > 1.1 Architecture  ",
            "page_numbers":[2, 3],
            "token_count": 128,
        },
    )
    session_factory, session = _make_fake_session_factory(rows=[row])
    repository = PgVectorChunkSearchRepository(session_factory=session_factory)

    result = await repository.search_similar(
        query_embedding=[0.1, 0.2, 0.3],
        limit=5,
    )

    session_factory.assert_called_once()
    session.execute.assert_awaited_once()
    assert len(result) == 1

    dto = result[0]
    assert isinstance(dto, RetrievedChunkDTO)
    assert dto.chunk_id == row.chunk_id
    assert dto.document_id == row.document_id
    assert dto.attempt_id == row.attempt_id
    assert dto.document_version == row.document_version
    assert dto.chunk_index == row.chunk_index
    assert dto.filename == row.filename
    assert dto.content == row.content
    assert dto.score == pytest.approx(0.85)
    assert dto.section_path == "1. Overview > 1.1 Architecture"
    assert dto.page_numbers == (2, 3)
    assert dto.token_count == 128


# ---------------------------------------------------------------------------
# B. Metadata handling and score clamping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_metadata", "expected_section", "expected_pages", "expected_tokens"),
    [
        (None, None, (), None),
        ({}, None, (), None),
        ({"section_path": "   "}, None, (), None),
        ({"section_path": 123, "page_numbers": "invalid", "token_count": "10"}, None, (), None),
        ({"page_numbers": [1, "bad", 4]}, None, (1, 4), None),
    ],
)
def test_map_row_to_dto_handles_missing_or_malformed_metadata(
    raw_metadata: dict[str, object] | None,
    expected_section: str | None,
    expected_pages: tuple[int, ...],
    expected_tokens: int | None,
) -> None:
    row = _make_db_row(metadata_=raw_metadata)

    dto = PgVectorChunkSearchRepository._map_row_to_dto(row)

    assert dto.section_path == expected_section
    assert dto.page_numbers == expected_pages
    assert dto.token_count == expected_tokens


@pytest.mark.parametrize(
    ("distance", "expected_score"),
    [
        (-1e-6, 1.0),
        (0.0, 1.0),
        (0.25, 0.75),
        (1.0, 0.0),
        (1.65, 0.0),
    ],
)
def test_map_row_to_dto_clamps_score_to_unit_interval(
    distance: float,
    expected_score: float,
) -> None:
    row = _make_db_row(distance=distance)

    dto = PgVectorChunkSearchRepository._map_row_to_dto(row)

    assert dto.score == pytest.approx(expected_score)


# ---------------------------------------------------------------------------
# C. SQL query compilation
# ---------------------------------------------------------------------------


def test_build_query_includes_expected_joins_filters_and_ordering() -> None:
    doc_id = uuid4()
    stmt = PgVectorChunkSearchRepository._build_query(
        query_embedding=[0.1, 0.2, 0.3],
        limit=10,
        min_score=0.7,
        document_ids=(doc_id,),
    )
    compiled = str(stmt.compile(dialect=postgresql.dialect()))

    assert "JOIN ingestion_document_state" in compiled
    assert "JOIN ingestion_attempts" in compiled
    assert "ingestion_document_state.status =" in compiled
    assert "chunks.document_id IN" in compiled
    assert "<=>" in compiled
    assert "ORDER BY distance ASC" in compiled
    assert "LIMIT" in compiled


# ---------------------------------------------------------------------------
# D. Error wrapping and schema inspection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_similar_wraps_sqlalchemy_error_in_retrieval_storage_error() -> None:
    db_error = OperationalError("SELECT 1", {}, Exception("connection lost"))
    session_factory, _ = _make_fake_session_factory(execute_error=db_error)
    repository = PgVectorChunkSearchRepository(session_factory=session_factory)

    with pytest.raises(RetrievalStorageError) as exc_info:
        await repository.search_similar(
            query_embedding=[0.1, 0.2, 0.3],
            limit=5,
        )

    assert exc_info.value.__cause__ is db_error


@pytest.mark.asyncio
async def test_verify_schema_wraps_sqlalchemy_error_in_retrieval_storage_error() -> None:
    db_error = OperationalError("INSPECT", {}, Exception("db down"))
    session_factory, session = _make_fake_session_factory()
    session.connection.side_effect = db_error
    repository = PgVectorChunkSearchRepository(session_factory=session_factory)

    with pytest.raises(RetrievalStorageError) as exc_info:
        await repository.verify_schema()

    assert exc_info.value.__cause__ is db_error


def test_inspect_required_tables_raises_when_table_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_inspector = MagicMock()
    fake_inspector.get_table_names.return_value = ["ingestion_document_state", "ingestion_attempts"]
    monkeypatch.setattr(
        "app.retrieval.infrastructure.persistence.repositories.inspect",
        MagicMock(return_value=fake_inspector),
    )

    with pytest.raises(RetrievalStorageError, match="chunks"):
        PgVectorChunkSearchRepository._inspect_required_tables(MagicMock())


def test_inspect_required_tables_raises_when_column_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_inspector = MagicMock()
    fake_inspector.get_table_names.return_value = [
        "chunks",
        "ingestion_document_state",
        "ingestion_attempts",
    ]

    def _get_columns(table_name: str) -> list[dict[str, str]]:
        if table_name == "chunks":
            return [{"name": "chunk_id"}]
        if table_name == "ingestion_document_state":
            return [
                {"name": "document_id"},
                {"name": "status"},
                {"name": "active_attempt_id"},
            ]
        return [
            {"name": "attempt_id"},
            {"name": "document_version"},
            {"name": "filename"},
        ]

    fake_inspector.get_columns.side_effect = _get_columns
    monkeypatch.setattr(
        "app.retrieval.infrastructure.persistence.repositories.inspect",
        MagicMock(return_value=fake_inspector),
    )

    with pytest.raises(RetrievalStorageError, match=r"chunks\.document_id"):
        PgVectorChunkSearchRepository._inspect_required_tables(MagicMock())
