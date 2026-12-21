from uuid import UUID
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import and_, delete, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from datetime import datetime

from app.ingestion.domain.enums import (
    IngestionAttemptStatus,
    IngestionDocumentStatus,
)
from app.ingestion.domain.models import (
    IngestionAttempt,
    IngestionDocumentState,
    Chunk,
)
from app.ingestion.application.dto_models import OutboxEvent
from app.ingestion.infrastructure.persistence.orm_models import (
    IngestionAttempt as IngestionAttemptORM,
    IngestionDocumentState as IngestionDocumentStateORM,
    OutboxEvent as OutboxEventORM,
    Chunk as ChunkORM,
)


class SQLAlchemyAttemptRepository:
    """SQLAlchemy implementation of AttemptRepository port."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    @staticmethod
    def _to_domain(
        orm_attempt: IngestionAttemptORM,
    ) -> IngestionAttempt:
        return IngestionAttempt(
            attempt_id=orm_attempt.attempt_id,
            document_id=orm_attempt.document_id,
            document_version=orm_attempt.document_version,
            filename=orm_attempt.filename,
            content_type=orm_attempt.content_type,
            file_size=orm_attempt.file_size,
            source_path=orm_attempt.source_path,
            status=orm_attempt.status,
            created_at=orm_attempt.created_at,
            started_at=orm_attempt.started_at,
            finished_at=orm_attempt.finished_at,
            error_code=orm_attempt.error_code,
            error_message=orm_attempt.error_message,
            lease_token=orm_attempt.lease_token,
            lease_expires_at=orm_attempt.lease_expires_at,
            recovery_count=orm_attempt.recovery_count,
        )

    async def add(self, attempt: IngestionAttempt) -> None:
        orm_attempt = IngestionAttemptORM(
            attempt_id=attempt.attempt_id,
            document_id=attempt.document_id,
            document_version=attempt.document_version,
            filename=attempt.filename,
            content_type=attempt.content_type,
            file_size=attempt.file_size,
            source_path=attempt.source_path,
            status=attempt.status,
            created_at=attempt.created_at,
            started_at=attempt.started_at,
            finished_at=attempt.finished_at,
            error_code=attempt.error_code,
            error_message=attempt.error_message,
            lease_token=attempt.lease_token,
            lease_expires_at=attempt.lease_expires_at,
            recovery_count=attempt.recovery_count,
        )
        self._session.add(orm_attempt)

    async def claim(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        now: datetime,
        lease_expires_at: datetime,
    ) -> IngestionAttempt | None:
        stmt = (
            update(IngestionAttemptORM)
            .where(
                IngestionAttemptORM.attempt_id == attempt_id,
                or_(
                    IngestionAttemptORM.status
                    == IngestionAttemptStatus.PENDING,
                    and_(
                        IngestionAttemptORM.status
                        == IngestionAttemptStatus.PROCESSING,
                        or_(
                            IngestionAttemptORM.lease_expires_at.is_(None),
                            IngestionAttemptORM.lease_expires_at <= now,
                        ),
                    ),
                ),
            )
            .values(
                status=IngestionAttemptStatus.PROCESSING,
                lease_token=lease_token,
                lease_expires_at=lease_expires_at,
                started_at=func.coalesce(
                    IngestionAttemptORM.started_at,
                    now,
                ),
            )
            .returning(IngestionAttemptORM)
            .execution_options(
                synchronize_session=False,
                populate_existing=True,
            )
        )

        result = await self._session.execute(stmt)
        orm_attempt = result.scalar_one_or_none()

        if orm_attempt is None:
            return None

        return self._to_domain(orm_attempt)

    async def renew_lease(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        now: datetime,
        lease_expires_at: datetime,
    ) -> bool:
        stmt = (
            update(IngestionAttemptORM)
            .where(
                IngestionAttemptORM.attempt_id == attempt_id,
                IngestionAttemptORM.status
                == IngestionAttemptStatus.PROCESSING,
                IngestionAttemptORM.lease_token == lease_token,
                IngestionAttemptORM.lease_expires_at > now,
                IngestionAttemptORM.lease_expires_at < lease_expires_at,
            )
            .values(
                lease_expires_at=lease_expires_at,
            )
            .execution_options(synchronize_session=False)
        )

        result = await self._session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    async def mark_succeeded(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        now: datetime,
    ) -> bool:
        stmt = (
            update(IngestionAttemptORM)
            .where(
                IngestionAttemptORM.attempt_id == attempt_id,
                IngestionAttemptORM.status
                == IngestionAttemptStatus.PROCESSING,
                IngestionAttemptORM.lease_token == lease_token,
                IngestionAttemptORM.lease_expires_at > now,
            )
            .values(
                status=IngestionAttemptStatus.SUCCEEDED,
                finished_at=now,
                lease_token=None,
                lease_expires_at=None,
                error_code=None,
                error_message=None,
            )
            .execution_options(synchronize_session=False)
        )

        result = await self._session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    async def mark_failed(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        now: datetime,
        error_code: str,
        error_message: str,
    ) -> bool:
        stmt = (
            update(IngestionAttemptORM)
            .where(
                IngestionAttemptORM.attempt_id == attempt_id,
                IngestionAttemptORM.status
                == IngestionAttemptStatus.PROCESSING,
                IngestionAttemptORM.lease_token == lease_token,
                IngestionAttemptORM.lease_expires_at > now,
            )
            .values(
                status=IngestionAttemptStatus.FAILED,
                finished_at=now,
                lease_token=None,
                lease_expires_at=None,
                error_code=error_code,
                error_message=error_message,
            )
            .execution_options(synchronize_session=False)
        )

        result = await self._session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    async def mark_superseded(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        now: datetime,
    ) -> bool:
        stmt = (
            update(IngestionAttemptORM)
            .where(
                IngestionAttemptORM.attempt_id == attempt_id,
                IngestionAttemptORM.status
                == IngestionAttemptStatus.PROCESSING,
                IngestionAttemptORM.lease_token == lease_token,
                IngestionAttemptORM.lease_expires_at > now,
            )
            .values(
                status=IngestionAttemptStatus.SUPERSEDED,
                finished_at=now,
                lease_token=None,
                lease_expires_at=None,
                error_code=None,
                error_message=None,
            )
            .execution_options(synchronize_session=False)
        )

        result = await self._session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    async def get_by_id(
        self,
        attempt_id: UUID,
    ) -> IngestionAttempt | None:
        orm_attempt = await self._session.get(
            IngestionAttemptORM,
            attempt_id,
        )

        if orm_attempt is None:
            return None

        return self._to_domain(orm_attempt)

    async def get_latest_by_document_id(
        self,
        document_id: UUID,
    ) -> IngestionAttempt | None:
        stmt = (
            select(IngestionAttemptORM)
            .where(
                IngestionAttemptORM.document_id == document_id,
            )
            .order_by(
                IngestionAttemptORM.document_version.desc(),
            )
            .limit(1)
        )

        result = await self._session.execute(stmt)
        orm_attempt = result.scalar_one_or_none()

        if orm_attempt is None:
            return None

        return self._to_domain(orm_attempt)

    async def claim_stale_batch(
        self,
        *,
        stale_before: datetime,
        limit: int,
    ) -> list[IngestionAttempt]:
        if limit <= 0:
            raise ValueError("limit must be positive.")

        select_stmt = (
            select(IngestionAttemptORM.attempt_id)
            .where(
                IngestionAttemptORM.status == IngestionAttemptStatus.PROCESSING,
                IngestionAttemptORM.lease_expires_at.is_not(None),
                IngestionAttemptORM.lease_expires_at <= stale_before,
            )
            .order_by(IngestionAttemptORM.lease_expires_at.asc())
            .limit(limit)
            .with_for_update(skip_locked=True)
        )

        id_result = await self._session.execute(select_stmt)
        stale_ids = list(id_result.scalars().all())
        if not stale_ids:
            return []

        update_stmt = (
            update(IngestionAttemptORM)
            .where(
                IngestionAttemptORM.attempt_id.in_(stale_ids),
                IngestionAttemptORM.status == IngestionAttemptStatus.PROCESSING,
                IngestionAttemptORM.lease_expires_at.is_not(None),
                IngestionAttemptORM.lease_expires_at <= stale_before,
            )
            .values(
                status=IngestionAttemptStatus.PENDING,
                lease_token=None,
                lease_expires_at=None,
                recovery_count=IngestionAttemptORM.recovery_count + 1,
            )
            .returning(IngestionAttemptORM)
            .execution_options(
                synchronize_session=False,
                populate_existing=True,
            )
        )

        update_result = await self._session.execute(update_stmt)
        orm_attempts = list(update_result.scalars().all())
        orm_attempts.sort(key=lambda item: item.created_at)

        return [self._to_domain(orm_attempt) for orm_attempt in orm_attempts]

    async def mark_pending_failed(
        self,
        *,
        attempt_id: UUID,
        now: datetime,
        error_code: str,
        error_message: str,
    ) -> bool:
        stmt = (
            update(IngestionAttemptORM)
            .where(
                IngestionAttemptORM.attempt_id == attempt_id,
                IngestionAttemptORM.status == IngestionAttemptStatus.PENDING,
            )
            .values(
                status=IngestionAttemptStatus.FAILED,
                finished_at=now,
                lease_token=None,
                lease_expires_at=None,
                error_code=error_code,
                error_message=error_message,
            )
            .execution_options(synchronize_session=False)
        )

        result = await self._session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

class SQLAlchemyDocumentStateRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def ensure_exists(self, document_id: UUID) -> None:
        stmt = (
            pg_insert(IngestionDocumentStateORM)
            .values(
                document_id=document_id,
                status=IngestionDocumentStatus.NOT_INDEXED,
                active_attempt_id=None,
                latest_version=0,
            )
            .on_conflict_do_nothing(
                index_elements=[IngestionDocumentStateORM.document_id],
            )
        )
        await self._session.execute(stmt)

    async def get_by_document_id(
        self,
        document_id: UUID,
        *,
        for_update: bool = False,
    ) -> IngestionDocumentState | None:
        if for_update:
            stmt = (
                select(IngestionDocumentStateORM)
                .where(
                    IngestionDocumentStateORM.document_id == document_id,
                )
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            result = await self._session.execute(stmt)
            orm_state = result.scalar_one_or_none()
        else:
            orm_state = await self._session.get(
                IngestionDocumentStateORM,
                document_id,
            )

        if orm_state is None:
            return None

        return IngestionDocumentState(
            document_id=orm_state.document_id,
            status=orm_state.status,
            active_attempt_id=orm_state.active_attempt_id,
            latest_version=orm_state.latest_version,
        )

    async def save(self, state: IngestionDocumentState) -> None:
        orm_state = await self._session.get(
            IngestionDocumentStateORM,
            state.document_id,
        )

        if orm_state is None:
            orm_state = IngestionDocumentStateORM(
                document_id=state.document_id,
                status=state.status,
                active_attempt_id=state.active_attempt_id,
                latest_version=state.latest_version,
            )
            self._session.add(orm_state)
        else:
            orm_state.status = state.status
            orm_state.active_attempt_id = state.active_attempt_id
            orm_state.latest_version = state.latest_version


class SQLAlchemyOutboxRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, event: OutboxEvent) -> None:
        serialized_payload = event.model_dump(
            mode="json",
            include={"payload"},
        )["payload"]

        orm_event = OutboxEventORM(
            event_id=event.event_id,
            event_type=event.event_type,
            payload=serialized_payload,
            created_at=event.created_at,
        )

        self._session.add(orm_event)

    async def claim_batch(
        self,
        *,
        lock_token: UUID,
        now: datetime,
        locked_until: datetime,
        limit: int,
    ) -> list[OutboxEvent]:
        if limit <= 0:
            raise ValueError("limit must be positive.")

        select_stmt = (
            select(OutboxEventORM.event_id)
            .where(
                OutboxEventORM.published_at.is_(None),
                OutboxEventORM.discarded_at.is_(None),
                or_(
                    OutboxEventORM.locked_until.is_(None),
                    OutboxEventORM.locked_until <= now,
                ),
            )
            .order_by(OutboxEventORM.created_at.asc())
            .limit(limit)
            .with_for_update(skip_locked=True)
        )

        id_result = await self._session.execute(select_stmt)
        claimed_ids = list(id_result.scalars().all())
        if not claimed_ids:
            return []

        update_stmt = (
            update(OutboxEventORM)
            .where(OutboxEventORM.event_id.in_(claimed_ids))
            .values(
                lock_token=lock_token,
                locked_until=locked_until,
            )
            .returning(OutboxEventORM)
            .execution_options(populate_existing=True)
        )

        update_result = await self._session.execute(update_stmt)
        orm_events = list(update_result.scalars().all())
        orm_events.sort(key=lambda item: item.created_at)

        return [self._to_dto(orm_event) for orm_event in orm_events]

    async def mark_published(
        self,
        *,
        event_id: UUID,
        lock_token: UUID,
        now: datetime,
    ) -> bool:
        stmt = (
            update(OutboxEventORM)
            .where(
                OutboxEventORM.event_id == event_id,
                OutboxEventORM.published_at.is_(None),
                OutboxEventORM.discarded_at.is_(None),
                OutboxEventORM.lock_token == lock_token,
            )
            .values(
                published_at=now,
                lock_token=None,
                locked_until=None,
                last_error=None,
            )
        )
        result = await self._session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    async def record_failure(
        self,
        *,
        event_id: UUID,
        lock_token: UUID,
        error_message: str,
    ) -> bool:
        stmt = (
            update(OutboxEventORM)
            .where(
                OutboxEventORM.event_id == event_id,
                OutboxEventORM.published_at.is_(None),
                OutboxEventORM.discarded_at.is_(None),
                OutboxEventORM.lock_token == lock_token,
            )
            .values(
                attempts=OutboxEventORM.attempts + 1,
                last_error=error_message[:2000],
            )
        )
        result = await self._session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    async def mark_discarded(
        self,
        *,
        event_id: UUID,
        lock_token: UUID,
        now: datetime,
        error_message: str,
    ) -> bool:
        stmt = (
            update(OutboxEventORM)
            .where(
                OutboxEventORM.event_id == event_id,
                OutboxEventORM.published_at.is_(None),
                OutboxEventORM.discarded_at.is_(None),
                OutboxEventORM.lock_token == lock_token,
            )
            .values(
                discarded_at=now,
                last_error=error_message[:2000],
                lock_token=None,
                locked_until=None,
            )
        )
        result = await self._session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    @staticmethod
    def _to_dto(orm_event: OutboxEventORM) -> OutboxEvent:
        return OutboxEvent(
            event_id=orm_event.event_id,
            event_type=orm_event.event_type,
            payload=orm_event.payload,
            created_at=orm_event.created_at,
        )


class SQLAlchemyChunkRepository:
    """SQLAlchemy implementation of ChunkRepository port."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add_many(self, chunks: list[Chunk]) -> None:
        orm_chunks = [
            ChunkORM(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                attempt_id=chunk.attempt_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                embedding=chunk.embedding,
                metadata_=chunk.metadata,
            )
            for chunk in chunks
        ]

        self._session.add_all(orm_chunks)

    async def delete_by_attempt_id(
        self,
        attempt_id: UUID,
    ) -> None:
        stmt = delete(ChunkORM).where(
            ChunkORM.attempt_id == attempt_id,
        )

        await self._session.execute(stmt)

    async def delete_stale_for_document(
        self,
        document_id: UUID,
        active_attempt_id: UUID,
    ) -> None:
        stmt = delete(ChunkORM).where(
            ChunkORM.document_id == document_id,
            ChunkORM.attempt_id != active_attempt_id,
        )

        await self._session.execute(stmt)