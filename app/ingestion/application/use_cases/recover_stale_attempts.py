import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from app.ingestion.application.dto_models import OutboxEvent
from app.ingestion.application.ports.unit_of_work import IngestionUnitOfWork

logger = logging.getLogger(__name__)

INGESTION_REQUESTED_EVENT_TYPE = "ingestion.requested"


@dataclass(frozen=True)
class StaleAttemptRecoveryResult:
    claimed: int = 0
    requeued: int = 0
    failed: int = 0


class RecoverStaleAttemptsUseCase:
    def __init__(
        self,
        uow_factory: Callable[[], IngestionUnitOfWork],
        batch_size: int = 20,
        max_recoveries: int = 3,
        stale_grace_seconds: int = 15,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if max_recoveries < 0:
            raise ValueError("max_recoveries cannot be negative.")
        if stale_grace_seconds < 0:
            raise ValueError("stale_grace_seconds cannot be negative.")

        self._uow_factory = uow_factory
        self._batch_size = batch_size
        self._max_recoveries = max_recoveries
        self._stale_grace = timedelta(seconds=stale_grace_seconds)

    async def execute(self) -> StaleAttemptRecoveryResult:
        now = datetime.now(UTC)
        stale_before = now - self._stale_grace

        requeued = 0
        failed = 0

        async with self._uow_factory() as uow:
            stale_attempts = await uow.attempts.claim_stale_batch(
                stale_before=stale_before,
                limit=self._batch_size,
            )
            if not stale_attempts:
                return StaleAttemptRecoveryResult()

            for attempt in stale_attempts:
                if attempt.recovery_count <= self._max_recoveries:
                    event = OutboxEvent(
                        event_id=uuid4(),
                        event_type=INGESTION_REQUESTED_EVENT_TYPE,
                        payload={
                            "attempt_id": str(attempt.attempt_id),
                        },
                        created_at=now,
                    )
                    await uow.outbox.add(event)
                    requeued += 1
                    logger.warning(
                        "Requeued stale attempt %s (recovery %s/%s).",
                        attempt.attempt_id,
                        attempt.recovery_count,
                        self._max_recoveries,
                    )
                else:
                    marked = await uow.attempts.mark_pending_failed(
                        attempt_id=attempt.attempt_id,
                        now=now,
                        error_code="AttemptLeaseExpiredError",
                        error_message=(
                            f"Attempt lease expired and exceeded maximum recovery "
                            f"attempts ({self._max_recoveries})."
                        ),
                    )
                    if marked:
                        failed += 1
                        logger.error(
                            "Marked stale attempt %s as FAILED after %s recoveries.",
                            attempt.attempt_id,
                            self._max_recoveries,
                        )

            await uow.commit()

        return StaleAttemptRecoveryResult(
            claimed=len(stale_attempts),
            requeued=requeued,
            failed=failed,
        )
