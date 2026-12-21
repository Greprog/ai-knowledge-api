import asyncio
from uuid import UUID

from app.core.celery_app import celery_app
from app.ingestion.infrastructure.celery.constants import PROCESS_ATTEMPT_TASK_NAME


class CeleryTaskDispatcher:
    def __init__(self, task_name: str = PROCESS_ATTEMPT_TASK_NAME) -> None:
        self._task_name = task_name

    async def dispatch_attempt(self, attempt_id: UUID) -> None:
        await asyncio.to_thread(
            celery_app.send_task,
            self._task_name,
            args=[str(attempt_id)],
        )
