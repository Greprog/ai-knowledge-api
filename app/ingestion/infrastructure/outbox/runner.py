import asyncio
import logging
import signal
import sys
import time
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.database import create_database_engine, create_session_factory
from app.ingestion.application.use_cases.publish_outbox import PublishOutboxUseCase
from app.ingestion.application.use_cases.recover_stale_attempts import (
    RecoverStaleAttemptsUseCase,
)
from app.ingestion.infrastructure.celery.dispatcher import CeleryTaskDispatcher
from app.ingestion.infrastructure.persistence.unit_of_work import (
    SQLAlchemyIngestionUnitOfWork,
)

logger = logging.getLogger(__name__)


class OutboxPublisherRunner:
    def __init__(
        self,
        poll_interval_seconds: float = 0.5,
        recovery_interval_seconds: float = 15.0,
        error_sleep_seconds: float = 2.0,
        batch_size: int = 20,
        lease_ttl_seconds: int = 30,
    ) -> None:
        if (
            poll_interval_seconds <= 0
            or recovery_interval_seconds <= 0
            or error_sleep_seconds <= 0
        ):
            raise ValueError("Sleep intervals must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be positive.")

        self._poll_interval = poll_interval_seconds
        self._recovery_interval = recovery_interval_seconds
        self._error_sleep = error_sleep_seconds
        self._batch_size = batch_size
        self._lease_ttl_seconds = lease_ttl_seconds
        self._stop_event: asyncio.Event | None = None

    def request_shutdown(self) -> None:
        if self._stop_event is not None and not self._stop_event.is_set():
            logger.info("Shutdown signal received for Outbox Publisher.")
            self._stop_event.set()

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self.request_shutdown)
            except NotImplementedError:
                signal.signal(sig, lambda *_: self.request_shutdown())

    async def _sleep_or_stop(self, seconds: float) -> None:
        if self._stop_event is None:
            return
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
        except TimeoutError:
            pass

    async def run(self) -> None:
        self._stop_event = asyncio.Event()
        self._install_signal_handlers()

        engine: AsyncEngine | None = None

        try:
            engine = create_database_engine()
            session_factory = create_session_factory(engine)
            dispatcher = CeleryTaskDispatcher()

            def _uow_factory() -> SQLAlchemyIngestionUnitOfWork:
                return SQLAlchemyIngestionUnitOfWork(
                    session_factory=session_factory
                )

            publish_use_case = PublishOutboxUseCase(
                uow_factory=_uow_factory,
                dispatcher=dispatcher,
                batch_size=self._batch_size,
                lease_ttl_seconds=self._lease_ttl_seconds,
            )
            recover_use_case = RecoverStaleAttemptsUseCase(
                uow_factory=_uow_factory,
                batch_size=self._batch_size,
            )

            next_recovery_at = 0.0
            logger.info("Outbox Publisher started.")

            while not self._stop_event.is_set():
                now_monotonic = time.monotonic()
                if now_monotonic >= next_recovery_at:
                    try:
                        await recover_use_case.execute()
                    except Exception:
                        logger.exception(
                            "Unexpected error during stale attempts recovery."
                        )
                    next_recovery_at = time.monotonic() + self._recovery_interval

                try:
                    result = await publish_use_case.execute()
                except Exception:
                    logger.exception(
                        "Unexpected error during Outbox publish cycle; "
                        "retrying after delay."
                    )
                    await self._sleep_or_stop(self._error_sleep)
                    continue

                if result.had_broker_error or result.claimed == 0:
                    await self._sleep_or_stop(self._poll_interval)
        finally:
            if engine is not None:
                logger.info("Shutting down Outbox Publisher; disposing DB engine.")
                await engine.dispose()
            self._stop_event = None
            logger.info("Outbox Publisher stopped.")


def main(**kwargs: Any) -> None:
    logging.basicConfig(level=logging.INFO)
    runner = OutboxPublisherRunner(**kwargs)
    loop_factory = (
        asyncio.SelectorEventLoop if sys.platform == "win32" else None
    )
    asyncio.run(runner.run(), loop_factory=loop_factory)


if __name__ == "__main__":
    main()
