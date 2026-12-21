import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from app.ingestion.application.dto_models import OutboxEvent
from app.ingestion.application.ports.protocols import TaskDispatcherProtocol
from app.ingestion.application.ports.unit_of_work import IngestionUnitOfWork

logger = logging.getLogger(__name__)

INGESTION_REQUESTED_EVENT_TYPE = "ingestion.requested"


@dataclass(frozen=True)
class OutboxPublishBatchResult:
    claimed: int = 0
    published: int = 0
    discarded: int = 0
    failed: int = 0
    lease_lost: int = 0
    had_broker_error: bool = False


class _InvalidOutboxEventError(Exception):
    """Raised when an outbox event has an unsupported type or malformed payload."""


class PublishOutboxUseCase:
    def __init__(
        self,
        uow_factory: Callable[[], IngestionUnitOfWork],
        dispatcher: TaskDispatcherProtocol,
        batch_size: int = 20,
        lease_ttl_seconds: int = 30,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be positive.")

        self._uow_factory = uow_factory
        self._dispatcher = dispatcher
        self._batch_size = batch_size
        self._lease_ttl = timedelta(seconds=lease_ttl_seconds)

    async def execute(self) -> OutboxPublishBatchResult:
        lock_token = uuid4()

        # Phase 1: Claim a batch of unpublished events in a short DB transaction.
        events = await self._claim_batch(lock_token)
        if not events:
            return OutboxPublishBatchResult()

        published = 0
        discarded = 0
        failed = 0
        lease_lost = 0
        had_broker_error = False

        # Phase 2 & 3: Validate, dispatch outside DB transaction, and persist outcome per event.
        for event in events:
            try:
                attempt_id = self._extract_attempt_id(event)
            except _InvalidOutboxEventError as exc:
                logger.error(
                    "Discarding invalid outbox event %s (type=%s): %s",
                    event.event_id,
                    event.event_type,
                    exc,
                )
                was_updated = await self._mark_discarded(
                    event_id=event.event_id,
                    lock_token=lock_token,
                    error_message=str(exc),
                )
                if was_updated:
                    discarded += 1
                else:
                    lease_lost += 1
                    logger.warning(
                        "Lost lock while discarding outbox event %s.",
                        event.event_id,
                    )
                continue

            try:
                await self._dispatcher.dispatch_attempt(attempt_id)
            except Exception as exc:
                logger.exception(
                    "Failed to dispatch outbox event %s for attempt %s; "
                    "stopping current batch until lease expires.",
                    event.event_id,
                    attempt_id,
                )
                was_updated = await self._record_failure(
                    event_id=event.event_id,
                    lock_token=lock_token,
                    error_message=f"{type(exc).__name__}: {exc}",
                )
                if was_updated:
                    failed += 1
                else:
                    lease_lost += 1
                    logger.warning(
                        "Lost lock while recording failure for outbox event %s.",
                        event.event_id,
                    )
                had_broker_error = True
                break

            was_updated = await self._mark_published(
                event_id=event.event_id,
                lock_token=lock_token,
            )
            if was_updated:
                published += 1
            else:
                lease_lost += 1
                logger.warning(
                    "Lost lock before marking outbox event %s as published; "
                    "duplicate delivery may occur.",
                    event.event_id,
                )

        return OutboxPublishBatchResult(
            claimed=len(events),
            published=published,
            discarded=discarded,
            failed=failed,
            lease_lost=lease_lost,
            had_broker_error=had_broker_error,
        )

    async def _claim_batch(self, lock_token: UUID) -> list[OutboxEvent]:
        now = datetime.now(UTC)
        locked_until = now + self._lease_ttl

        async with self._uow_factory() as uow:
            events = await uow.outbox.claim_batch(
                lock_token=lock_token,
                now=now,
                locked_until=locked_until,
                limit=self._batch_size,
            )
            await uow.commit()
            return events

    @staticmethod
    def _extract_attempt_id(event: OutboxEvent) -> UUID:
        if event.event_type != INGESTION_REQUESTED_EVENT_TYPE:
            raise _InvalidOutboxEventError(
                f"Unsupported outbox event_type: '{event.event_type}'."
            )

        if not isinstance(event.payload, dict):
            raise _InvalidOutboxEventError(
                "Outbox event payload must be a dictionary."
            )

        raw_attempt_id = event.payload.get("attempt_id")
        if not isinstance(raw_attempt_id, str) or not raw_attempt_id.strip():
            raise _InvalidOutboxEventError(
                "Missing or non-string 'attempt_id' in outbox event payload."
            )

        try:
            return UUID(raw_attempt_id)
        except ValueError as exc:
            raise _InvalidOutboxEventError(
                f"Invalid UUID in 'attempt_id': '{raw_attempt_id}'."
            ) from exc

    async def _mark_published(
        self,
        *,
        event_id: UUID,
        lock_token: UUID,
    ) -> bool:
        now = datetime.now(UTC)
        async with self._uow_factory() as uow:
            marked = await uow.outbox.mark_published(
                event_id=event_id,
                lock_token=lock_token,
                now=now,
            )
            if not marked:
                await uow.rollback()
                return False
            await uow.commit()
            return True

    async def _record_failure(
        self,
        *,
        event_id: UUID,
        lock_token: UUID,
        error_message: str,
    ) -> bool:
        async with self._uow_factory() as uow:
            recorded = await uow.outbox.record_failure(
                event_id=event_id,
                lock_token=lock_token,
                error_message=error_message,
            )
            if not recorded:
                await uow.rollback()
                return False
            await uow.commit()
            return True

    async def _mark_discarded(
        self,
        *,
        event_id: UUID,
        lock_token: UUID,
        error_message: str,
    ) -> bool:
        now = datetime.now(UTC)
        async with self._uow_factory() as uow:
            discarded = await uow.outbox.mark_discarded(
                event_id=event_id,
                lock_token=lock_token,
                now=now,
                error_message=error_message,
            )
            if not discarded:
                await uow.rollback()
                return False
            await uow.commit()
            return True
