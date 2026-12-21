import logging
from uuid import UUID

from app.core.celery_app import celery_app
from app.core.worker_runtime import run_async
from app.ingestion.infrastructure.celery.constants import PROCESS_ATTEMPT_TASK_NAME
from app.ingestion.infrastructure.celery.dependencies import (
    build_process_attempt_use_case,
)

logger = logging.getLogger(__name__)


async def _run_process_attempt(attempt_id: UUID) -> None:
    use_case = await build_process_attempt_use_case()
    await use_case.execute(attempt_id)


@celery_app.task(
    name=PROCESS_ATTEMPT_TASK_NAME,
    bind=False,
)
def process_attempt_task(attempt_id: str) -> None:
    attempt_uuid = UUID(attempt_id)
    run_async(_run_process_attempt(attempt_uuid))