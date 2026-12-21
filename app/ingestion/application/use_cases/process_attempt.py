import asyncio
import contextlib
import logging
import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from app.ingestion.application.exceptions import (
    EmptyDocumentContentError,
    InvalidPipelineOutputError,
    PermanentIngestionError,
    AttemptLeaseLostError,
)
from app.ingestion.application.ports.protocols import IngestionPipelineProtocol
from app.ingestion.application.ports.unit_of_work import IngestionUnitOfWork
from app.ingestion.domain.enums import IngestionDocumentStatus
from app.ingestion.domain.models import Chunk, IngestionAttempt

logger = logging.getLogger(__name__)


class ProcessAttemptUseCase:
    def __init__(
        self,
        uow_factory: Callable[[], IngestionUnitOfWork],
        pipeline: IngestionPipelineProtocol,
        expected_embedding_dimension: int,
        lease_ttl_seconds: int = 60,
        heartbeat_interval_seconds: int = 20,
    ) -> None:
        if expected_embedding_dimension <= 0:
            raise ValueError(
                "expected_embedding_dimension must be positive."
            )
        if lease_ttl_seconds <= 0 or heartbeat_interval_seconds <= 0:
            raise ValueError(
                "lease_ttl_seconds and heartbeat_interval_seconds must be positive."
            )
        if heartbeat_interval_seconds >= lease_ttl_seconds:
            raise ValueError(
                "heartbeat_interval_seconds must be less than lease_ttl_seconds."
            )

        self._uow_factory = uow_factory
        self._pipeline = pipeline
        self._expected_embedding_dimension = expected_embedding_dimension
        self._lease_ttl = timedelta(seconds=lease_ttl_seconds)
        self._heartbeat_interval = float(heartbeat_interval_seconds)

    async def execute(self, attempt_id: UUID) -> None:
        lease_token = uuid4()

        # 1. Transaction 1: atomically claim the attempt and acquire a lease.
        claimed = await self._claim_attempt(attempt_id, lease_token)
        if claimed is None:
            logger.info(
                "Attempt %s could not be claimed (already processing or finished).",
                attempt_id,
            )
            return

        attempt, initial_lease_expires_at = claimed
        # 2. Run the processing pipeline outside any DB transaction with lease renewal.
        try:
            chunks = await self._run_pipeline_with_heartbeat(
                attempt=attempt,
                lease_token=lease_token,
                initial_lease_expires_at=initial_lease_expires_at,
            )
        except AttemptLeaseLostError as exc:
            logger.warning(
                "%s Aborting without state update.", 
                exc,
            )
            raise
        except PermanentIngestionError as exc:
            await self._fail_attempt(
                attempt_id=attempt_id,
                lease_token=lease_token,
                error_code=type(exc).__name__,
                error_message=str(exc),
            )
            return

        # 3. Validate pipeline output before opening the publication transaction.
        try:
            self._validate_chunks(attempt, chunks)
        except PermanentIngestionError as exc:
            await self._fail_attempt(
                attempt_id=attempt_id,
                lease_token=lease_token,
                error_code=type(exc).__name__,
                error_message=str(exc),
            )
            return

        # 4. Transaction 2: serialize document publication and switch active index.
        try:
            await self._publish_result(
                attempt=attempt,
                lease_token=lease_token,
                chunks=chunks,
            )
        except AttemptLeaseLostError as exc:
            logger.warning(
                "%s Aborting without state update.",
                exc,
            )
            return

    async def _claim_attempt(
        self,
        attempt_id: UUID,
        lease_token: UUID,
    ) -> tuple[IngestionAttempt, datetime] | None:
        now = datetime.now(UTC)
        lease_expires_at = now + self._lease_ttl

        async with self._uow_factory() as uow:
            attempt = await uow.attempts.claim(
                attempt_id=attempt_id,
                lease_token=lease_token,
                now=now,
                lease_expires_at=lease_expires_at,
            )
            await uow.commit()
            if attempt is None:
                return None
            return attempt, lease_expires_at

    async def _run_pipeline_with_heartbeat(
        self,
        attempt: IngestionAttempt,
        lease_token: UUID,
        initial_lease_expires_at: datetime,
    ) -> list[Chunk]:
        lease_lost_event = asyncio.Event()
        pipeline_task = asyncio.create_task(self._pipeline.process(attempt))
        heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(
                attempt_id=attempt.attempt_id,
                lease_token=lease_token,
                initial_lease_expires_at=initial_lease_expires_at,
                lease_lost_event=lease_lost_event,
                pipeline_task=pipeline_task,
            )
        )

        try:
            return await pipeline_task
        except asyncio.CancelledError:
            if not pipeline_task.done():
                pipeline_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pipeline_task

            if lease_lost_event.is_set():
                raise AttemptLeaseLostError(
                    f"Lease lost while processing attempt {attempt.attempt_id}."
                ) from None
            raise
        finally:
            heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat_task

    async def _heartbeat_loop(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        initial_lease_expires_at: datetime,
        lease_lost_event: asyncio.Event,
        pipeline_task: asyncio.Task[list[Chunk]],
    ) -> None:
        known_expires_at = initial_lease_expires_at
        sleep_seconds = self._heartbeat_interval

        while not pipeline_task.done():
            await asyncio.sleep(sleep_seconds)

            if pipeline_task.done():
                return

            now = datetime.now(UTC)
            remaining = (known_expires_at - now).total_seconds()
            if remaining <= 0:
                lease_lost_event.set()
                pipeline_task.cancel()
                return

            new_lease_expires_at = now + self._lease_ttl

            try:
                async with self._uow_factory() as uow:
                    renewed = await uow.attempts.renew_lease(
                        attempt_id=attempt_id,
                        lease_token=lease_token,
                        now=now,
                        lease_expires_at=new_lease_expires_at,
                    )
                    await uow.commit()
            except Exception:
                logger.exception(
                    "Failed to renew lease for attempt %s; will retry before expiry.",
                    attempt_id,
                )
                sleep_seconds = max(0.5, min(self._heartbeat_interval, remaining / 2))
                continue

            if not renewed:
                lease_lost_event.set()
                pipeline_task.cancel()
                return

            known_expires_at = new_lease_expires_at
            sleep_seconds = self._heartbeat_interval

    def _validate_chunks(
        self,
        attempt: IngestionAttempt,
        chunks: list[Chunk],
    ) -> None:
        if not chunks:
            raise EmptyDocumentContentError(
                "Pipeline produced no chunks for the document."
            )

        seen_indices: set[int] = set()

        for chunk in chunks:
            if (
                chunk.document_id != attempt.document_id
                or chunk.attempt_id != attempt.attempt_id
            ):
                raise InvalidPipelineOutputError(
                    "Pipeline returned chunks belonging to another document or attempt."
                )
            if chunk.chunk_index < 0 or chunk.chunk_index in seen_indices:
                raise InvalidPipelineOutputError(
                    f"Invalid or duplicate chunk_index: {chunk.chunk_index}."
                )
            seen_indices.add(chunk.chunk_index)

            if len(chunk.embedding) != self._expected_embedding_dimension:
                raise InvalidPipelineOutputError(
                    f"Chunk {chunk.chunk_index} embedding dimension "
                    f"{len(chunk.embedding)} does not match expected "
                    f"{self._expected_embedding_dimension}."
                )
            if not all(math.isfinite(val) for val in chunk.embedding):
                raise InvalidPipelineOutputError(
                    f"Chunk {chunk.chunk_index} embedding contains non-finite values."
                )

    async def _publish_result(
        self,
        attempt: IngestionAttempt,
        lease_token: UUID,
        chunks: list[Chunk],
    ) -> None:
        now = datetime.now(UTC)

        async with self._uow_factory() as uow:
            # 1. Serialize publication per document via row-level lock.
            state = await uow.document_states.get_by_document_id(
                attempt.document_id,
                for_update=True,
            )
            if state is None:
                raise RuntimeError(
                    f"Document state row missing for document {attempt.document_id}."
                )

            if state.active_attempt_id is None:
                if state.status == IngestionDocumentStatus.INDEXED:
                    raise RuntimeError(
                        f"Document {attempt.document_id} is INDEXED "
                        "but has no active attempt."
                    )
            elif state.status != IngestionDocumentStatus.INDEXED:
                raise RuntimeError(
                    f"Document {attempt.document_id} has an active attempt "
                    f"but status is {state.status}."
                )

            # 2. Check whether a newer version is already published (Variant 2).
            is_superseded = False
            if state.active_attempt_id is not None:
                active_attempt = await uow.attempts.get_by_id(
                    state.active_attempt_id
                )
                if active_attempt is None:
                    raise RuntimeError(
                        f"Active attempt {state.active_attempt_id} missing for document "
                        f"{attempt.document_id}."
                    )
                if active_attempt.document_id != attempt.document_id:
                    raise RuntimeError(
                        f"Active attempt {state.active_attempt_id} belongs to document "
                        f"{active_attempt.document_id}, expected {attempt.document_id}."
                    )
                if active_attempt.document_version > attempt.document_version:
                    is_superseded = True

            if is_superseded:
                marked = await uow.attempts.mark_superseded(
                    attempt_id=attempt.attempt_id,
                    lease_token=lease_token,
                    now=now,
                )
                if not marked:
                    await uow.rollback()
                    raise AttemptLeaseLostError(
                     f"Lease expired before marking attempt {attempt.attempt_id} as superseded."
                    )

                logger.info(
                    "Attempt %s (v%s) superseded by published attempt %s; skipping index update.",
                    attempt.attempt_id,
                    attempt.document_version,
                    state.active_attempt_id,
                )
                await uow.commit()
                return

            # 3. Verify lease ownership and mark the attempt as SUCCEEDED.
            marked = await uow.attempts.mark_succeeded(
                attempt_id=attempt.attempt_id,
                lease_token=lease_token,
                now=now,
            )
            if not marked:
                logger.warning(
                    "Lease expired before publishing attempt %s; rolling back.",
                    attempt.attempt_id,
                )
                await uow.rollback()
                raise AttemptLeaseLostError(
                 f"Lease expired before publishing attempt {attempt.attempt_id}."
                )

            # 4. Persist chunks, switch active attempt, and remove stale chunks.
            await uow.chunks.add_many(chunks)

            state.status = IngestionDocumentStatus.INDEXED
            state.active_attempt_id = attempt.attempt_id
            await uow.document_states.save(state)

            await uow.chunks.delete_stale_for_document(
                document_id=attempt.document_id,
                active_attempt_id=attempt.attempt_id,
            )
            await uow.commit()

    async def _fail_attempt(
        self,
        attempt_id: UUID,
        lease_token: UUID,
        error_code: str,
        error_message: str,
    ) -> None:
        now = datetime.now(UTC)

        async with self._uow_factory() as uow:
            marked = await uow.attempts.mark_failed(
                attempt_id=attempt_id,
                lease_token=lease_token,
                now=now,
                error_code=error_code,
                error_message=error_message[:2000],
            )
            if not marked:
                await uow.rollback()
                return
            await uow.commit()
