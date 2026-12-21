from typing import Protocol
from uuid import UUID
from datetime import datetime

from app.ingestion.application.dto_models import OutboxEvent
from app.ingestion.domain.models import (
    IngestionAttempt,
    IngestionDocumentState,
    Chunk,
)


class AttemptRepository(Protocol):
    async def add(self, attempt: IngestionAttempt) -> None:
        ...

    async def get_by_id(
        self,
        attempt_id: UUID,
    ) -> IngestionAttempt | None:
        ...

    async def get_latest_by_document_id(
        self,
        document_id: UUID,
    ) -> IngestionAttempt | None:
        ...

    async def claim(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        now: datetime,
        lease_expires_at: datetime,
    ) -> IngestionAttempt | None:
        ...

    async def renew_lease(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        now: datetime,
        lease_expires_at: datetime,
    ) -> bool:
        ...

    async def mark_succeeded(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        now: datetime,
    ) -> bool:
        ...

    async def mark_failed(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        now: datetime,
        error_code: str,
        error_message: str,
    ) -> bool:
        ...

    async def mark_superseded(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        now: datetime,
    ) -> bool:
        ...

    async def claim_stale_batch(
        self,
        *,
        stale_before: datetime,
        limit: int,
    ) -> list[IngestionAttempt]:
        ...

    async def mark_pending_failed(
        self,
        *,
        attempt_id: UUID,
        now: datetime,
        error_code: str,
        error_message: str,
    ) -> bool:
        ...


class DocumentStateRepository(Protocol):
    async def ensure_exists(self, document_id: UUID) -> None:
        ...

    async def get_by_document_id(
        self,
        document_id: UUID,
        *,
        for_update: bool = False,
    ) -> IngestionDocumentState | None:
        ...

    async def save(self, state: IngestionDocumentState) -> None:
        ...


class OutboxRepository(Protocol):
    async def add(self, event: OutboxEvent) -> None:
        ...

    async def claim_batch(
        self,
        *,
        lock_token: UUID,
        now: datetime,
        locked_until: datetime,
        limit: int,
    ) -> list[OutboxEvent]:
        ...

    async def mark_published(
        self,
        *,
        event_id: UUID,
        lock_token: UUID,
        now: datetime,
    ) -> bool:
        ...

    async def record_failure(
        self,
        *,
        event_id: UUID,
        lock_token: UUID,
        error_message: str,
    ) -> bool:
        ...

    async def mark_discarded(
        self,
        *,
        event_id: UUID,
        lock_token: UUID,
        now: datetime,
        error_message: str,
    ) -> bool:
        ...


class ChunkRepository(Protocol):
    async def add_many(self, chunks: list[Chunk]) -> None:
        ...

    async def delete_by_attempt_id(
        self,
        attempt_id: UUID,
    ) -> None:
        ...

    async def delete_stale_for_document(
        self,
        document_id: UUID,
        active_attempt_id: UUID,
    ) -> None:
        ...