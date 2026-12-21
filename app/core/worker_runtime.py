import sys
import asyncio
import logging
import os
from collections.abc import Coroutine
from typing import Any, TypeVar
from sqlalchemy import text

from celery.signals import (
    worker_process_init,
    worker_process_shutdown,
    worker_shutdown,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
)
from app.core.database import (
    create_database_engine,
    create_session_factory,
)

from app.core.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T")

_worker_loop: asyncio.AbstractEventLoop | None = None
_worker_pid: int | None = None

_worker_engine: AsyncEngine | None = None
_worker_session_factory: async_sessionmaker[AsyncSession] | None = None
_worker_db_pid: int | None = None


def _create_worker_loop() -> asyncio.AbstractEventLoop:
    global _worker_loop, _worker_pid

    if (
        _worker_loop is not None
        and _worker_pid == os.getpid()
        and not _worker_loop.is_closed()
    ):
        return _worker_loop

    _worker_loop = (
        asyncio.SelectorEventLoop()
        if sys.platform == "win32"
        else asyncio.new_event_loop()
    )
    asyncio.set_event_loop(_worker_loop)
    _worker_pid = os.getpid()

    return _worker_loop


def _get_worker_loop() -> asyncio.AbstractEventLoop:
    if (
        _worker_loop is None
        or _worker_pid != os.getpid()
        or _worker_loop.is_closed()
    ):
        return _create_worker_loop()

    return _worker_loop


def _create_worker_db() -> None:
    global _worker_engine
    global _worker_session_factory
    global _worker_db_pid

    current_pid = os.getpid()

    if (
        _worker_engine is not None
        and _worker_session_factory is not None
        and _worker_db_pid == current_pid
    ):
        return

    # An Engine inherited from another process must not be reused.
    # Create a new Engine in the current Worker process.
    _worker_engine = create_database_engine()

    _worker_session_factory = create_session_factory(
        _worker_engine
    )

    _worker_db_pid = current_pid


def get_worker_session_factory() -> async_sessionmaker[AsyncSession]:
    _get_worker_loop()

    if (
        _worker_session_factory is None
        or _worker_db_pid != os.getpid()
    ):
        _create_worker_db()

    if _worker_session_factory is None:
        raise RuntimeError(
            "Worker SQLAlchemy session factory is not initialized."
        )

    return _worker_session_factory


def run_async(coro: Coroutine[Any, Any, T]) -> T:
    loop = _get_worker_loop()

    if loop.is_running():
        coro.close()
        raise RuntimeError(
            "Cannot run coroutine: worker event loop is already running."
        )

    return loop.run_until_complete(coro)


def _log_shutdown_error(step: str) -> None:
    logger.exception(
        "Error during Worker Runtime shutdown step: %s",
        step,
    )


def shutdown_worker_runtime(**kwargs: Any) -> None:
    global _worker_loop
    global _worker_pid
    global _worker_engine
    global _worker_session_factory
    global _worker_db_pid

    current_pid = os.getpid()

    # Do not touch resources inherited from another process.
    if (
        _worker_pid != current_pid
        and _worker_db_pid != current_pid
    ):
        return

    loop = _worker_loop
    engine = (
        _worker_engine
        if _worker_db_pid == current_pid
        else None
    )

    try:
        if loop is not None and not loop.is_closed():
            if loop.is_running():
                raise RuntimeError(
                    "Cannot shut down Worker Runtime while "
                    "its event loop is running."
                )

            # 1. Cancel unfinished tasks and wait for cancellation.
            try:
                pending_tasks = asyncio.all_tasks(loop)

                for task in pending_tasks:
                    task.cancel()

                if pending_tasks:
                    loop.run_until_complete(
                        asyncio.gather(
                            *pending_tasks,
                            return_exceptions=True,
                        )
                    )
            except Exception:
                _log_shutdown_error("cancel pending tasks")

            # 2. Close asynchronous generators.
            try:
                loop.run_until_complete(
                    loop.shutdown_asyncgens()
                )
            except Exception:
                _log_shutdown_error("shutdown async generators")

            # 3. Dispose SQLAlchemy Engine while the loop is alive.
            if engine is not None:
                try:
                    loop.run_until_complete(engine.dispose())
                except Exception:
                    _log_shutdown_error("dispose SQLAlchemy Engine")

            # 4. Shut down the default executor.
            try:
                loop.run_until_complete(
                    loop.shutdown_default_executor()
                )
            except Exception:
                _log_shutdown_error("shutdown default executor")

    finally:
        # 5. Close the event loop only after resource cleanup.
        if loop is not None and not loop.is_closed():
            loop.close()

        if _worker_pid == current_pid:
            _worker_loop = None
            _worker_pid = None
            asyncio.set_event_loop(None)

        if _worker_db_pid == current_pid:
            _worker_engine = None
            _worker_session_factory = None
            _worker_db_pid = None

async def _warmup_worker_models() -> None:
    from app.ingestion.infrastructure.celery.dependencies import (
        get_worker_document_parser,
        get_worker_embeddings,
    )

    session_factory = get_worker_session_factory()
    async with session_factory() as session:
        await session.execute(text("SELECT 1"))    

    await get_worker_embeddings()
    await get_worker_document_parser()


@worker_process_init.connect
def initialize_worker_runtime(**kwargs: Any) -> None:
    _create_worker_loop()
    _create_worker_db()
    run_async(_warmup_worker_models())


@worker_process_shutdown.connect
def shutdown_worker_process(**kwargs: Any) -> None:
    shutdown_worker_runtime(**kwargs)


@worker_shutdown.connect
def shutdown_worker(**kwargs: Any) -> None:
    shutdown_worker_runtime(**kwargs)
