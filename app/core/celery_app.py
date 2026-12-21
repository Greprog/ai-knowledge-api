from celery import Celery

from app.core.config import settings

celery_app = Celery(
    "ai_knowledge_api",
    broker=settings.redis_url,
    include=[
        "app.ingestion.infrastructure.celery.tasks",
    ],
)

celery_app.conf.update(
    task_ignore_result=True,
    task_serializer="json",
    accept_content=["json"],
    enable_utc=True,
    timezone="UTC",
    broker_connection_retry_on_startup=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
)