from typing import Any
from uuid import UUID

from sqlalchemy import Select, inspect, select
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.retrieval.application.dto_models import RetrievedChunkDTO
from app.retrieval.application.exceptions import RetrievalStorageError
from app.retrieval.infrastructure.persistence.tables import (
    chunks,
    ingestion_attempts,
    ingestion_document_state,
)

_INDEXED_STATUS = "INDEXED"

_REQUIRED_TABLES = (
    chunks,
    ingestion_document_state,
    ingestion_attempts,
)


class PgVectorChunkSearchRepository:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._session_factory = session_factory

    async def search_similar(
        self,
        *,
        query_embedding: list[float],
        limit: int,
        min_score: float | None = None,
        document_ids: tuple[UUID, ...] | None = None,
    ) -> list[RetrievedChunkDTO]:
        if document_ids is not None and len(document_ids) == 0:
            return []

        stmt = self._build_query(
            query_embedding=query_embedding,
            limit=limit,
            min_score=min_score,
            document_ids=document_ids,
        )

        try:
            async with self._session_factory() as session:
                result = await session.execute(stmt)
                rows = result.all()
        except SQLAlchemyError as exc:
            raise RetrievalStorageError(
                "Failed to execute vector similarity search."
            ) from exc

        return [self._map_row_to_dto(row) for row in rows]

    @staticmethod
    def _build_query(
        *,
        query_embedding: list[float],
        limit: int,
        min_score: float | None,
        document_ids: tuple[UUID, ...] | None,
    ) -> Select[Any]:
        distance_expr = chunks.c.embedding.cosine_distance(
            query_embedding
        ).label("distance")

        stmt = (
            select(
                chunks.c.chunk_id,
                chunks.c.document_id,
                chunks.c.attempt_id,
                chunks.c.chunk_index,
                chunks.c.content,
                chunks.c.metadata.label("metadata_"),
                ingestion_attempts.c.document_version,
                ingestion_attempts.c.filename,
                distance_expr,
            )
            .join(
                ingestion_document_state,
                (
                    chunks.c.document_id
                    == ingestion_document_state.c.document_id
                )
                & (
                    chunks.c.attempt_id
                    == ingestion_document_state.c.active_attempt_id
                ),
            )
            .join(
                ingestion_attempts,
                chunks.c.attempt_id == ingestion_attempts.c.attempt_id,
            )
            .where(ingestion_document_state.c.status == _INDEXED_STATUS)
        )

        if document_ids is not None:
            stmt = stmt.where(chunks.c.document_id.in_(document_ids))

        if min_score is not None:
            max_distance = 1.0 - min_score
            stmt = stmt.where(distance_expr <= max_distance)

        return stmt.order_by(distance_expr.asc()).limit(limit)

    @staticmethod
    def _map_row_to_dto(row: Any) -> RetrievedChunkDTO:
        metadata: dict[str, Any] = row.metadata_ or {}

        raw_section = metadata.get("section_path")
        section_path = (
            raw_section.strip()
            if isinstance(raw_section, str) and raw_section.strip()
            else None
        )

        raw_pages = metadata.get("page_numbers")
        page_numbers: tuple[int, ...] = (
            tuple(int(p) for p in raw_pages if isinstance(p, int))
            if isinstance(raw_pages, list)
            else ()
        )

        raw_tokens = metadata.get("token_count")
        token_count = raw_tokens if isinstance(raw_tokens, int) else None

        score = max(0.0, min(1.0, 1.0 - float(row.distance)))

        return RetrievedChunkDTO(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            attempt_id=row.attempt_id,
            document_version=row.document_version,
            chunk_index=row.chunk_index,
            filename=row.filename,
            content=row.content,
            score=score,
            section_path=section_path,
            page_numbers=page_numbers,
            token_count=token_count,
        )

    async def verify_schema(self) -> None:
        try:
            async with self._session_factory() as session:
                conn = await session.connection()
                await conn.run_sync(self._inspect_required_tables)
        except RetrievalStorageError:
            raise
        except SQLAlchemyError as exc:
            raise RetrievalStorageError(
                "Failed to verify database schema for retrieval."
            ) from exc

    @staticmethod
    def _inspect_required_tables(sync_conn: Connection) -> None:
        inspector = inspect(sync_conn)
        existing_tables = set(inspector.get_table_names())

        for required_table in _REQUIRED_TABLES:
            if required_table.name not in existing_tables:
                raise RetrievalStorageError(
                    f"Required table '{required_table.name}' is missing in database."
                )

            actual_columns = {
                col["name"]: col
                for col in inspector.get_columns(required_table.name)
            }
            for expected_col in required_table.columns:
                if expected_col.name not in actual_columns:
                    raise RetrievalStorageError(
                        f"Required column '{required_table.name}.{expected_col.name}' "
                        f"is missing in database."
                    )
