import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from uuid import uuid4

from app.ingestion.application.dto_models import (
    DocumentSource,
    IngestionAccepted,
    OutboxEvent,
)
from app.ingestion.application.ports.protocols import (
    FileStorageProtocol,
)
from app.ingestion.application.ports.unit_of_work import (
    IngestionUnitOfWork,
)
from app.ingestion.domain.enums import (
    IngestionAttemptStatus,
    IngestionDocumentStatus,
)
from app.ingestion.domain.models import (
    IngestionAttempt,
    IngestionDocumentState,
)


logger = logging.getLogger(__name__)


class IngestDocumentUseCase:
    def __init__(
        self,
        file_storage: FileStorageProtocol,
        uow: IngestionUnitOfWork,
    ) -> None:
        self._file_storage = file_storage
        self._uow = uow

    async def ingest_document(
        self,
        source: DocumentSource,
        content: AsyncIterator[bytes],
    ) -> IngestionAccepted:
        attempt_id = uuid4()

        stored_file = await self._file_storage.store(
            attempt_id=attempt_id,
            source=source,
            content=content,
        )

        # Once commit starts, its outcome may be uncertain if the
        # database connection fails. In that case, keep the file.
        commit_started = False

        try:
            async with self._uow as uow:
                now = datetime.now(UTC)

                await uow.document_states.ensure_exists(source.document_id)
                state = await uow.document_states.get_by_document_id(
                    source.document_id,
                    for_update=True,
                )
                if state is None:
                    raise RuntimeError(
                        f"Document state row missing for document {source.document_id}."
                    )

                state.latest_version += 1
                await uow.document_states.save(state)

                attempt = IngestionAttempt(
                    attempt_id=attempt_id,
                    document_id=source.document_id,
                    document_version=state.latest_version,
                    filename=source.filename,
                    content_type=source.content_type,
                    file_size=stored_file.actual_size,
                    source_path=stored_file.source_path,
                    status=IngestionAttemptStatus.PENDING,
                    created_at=now,
                )

                event = OutboxEvent(
                    event_id=uuid4(),
                    event_type="ingestion.requested",
                    payload={
                        "attempt_id": str(attempt_id),
                    },
                    created_at=now,
                )

                await uow.attempts.add(attempt)
                await uow.outbox.add(event)

                commit_started = True
                await uow.commit()

        except BaseException:
            if not commit_started:
                try:
                    await self._file_storage.delete(
                        stored_file.source_path
                    )
                except Exception:
                    logger.exception(
                        "Failed to clean up stored file after "
                        "ingestion transaction failure. "
                        "Attempt ID: %s",
                        attempt_id,
                    )

            raise

        return IngestionAccepted(
            document_id=source.document_id,
            attempt_id=attempt_id,
            status=IngestionAttemptStatus.PENDING,
        )
