import argparse
import asyncio
import os
import signal
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.config import settings
from app.core.database import create_database_engine, create_session_factory
from app.ingestion.application.dto_models import DocumentSource
from app.ingestion.application.ports.unit_of_work import IngestionUnitOfWork
from app.ingestion.application.use_cases.ingest_document import (
    IngestDocumentUseCase,
)
from app.ingestion.domain.enums import IngestionAttemptStatus
from app.ingestion.infrastructure.celery.dependencies import (
    build_process_attempt_use_case,
)
from app.ingestion.infrastructure.persistence.unit_of_work import (
    SQLAlchemyIngestionUnitOfWork,
)
from app.ingestion.infrastructure.storage.local_storage import LocalFileStorage

_OUTBOX_RUNNER_MODULE = "app.ingestion.infrastructure.outbox.runner"

_EXTENSION_TO_MIME: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": (
        "application/"
        "vnd.openxmlformats-officedocument.wordprocessingml.document"
    ),
    ".html": "text/html",
    ".htm": "text/html",
    ".txt": "text/plain",
}

_TERMINAL_STATUSES: frozenset[IngestionAttemptStatus] = frozenset(
    {
        IngestionAttemptStatus.SUCCEEDED,
        IngestionAttemptStatus.FAILED,
        IngestionAttemptStatus.SUPERSEDED,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end document ingestion via Outbox Relay + Celery."
    )
    parser.add_argument(
        "file_path",
        type=Path,
        help="Path to the local document (.pdf, .docx, .html, .txt).",
    )
    parser.add_argument(
        "--document-id",
        type=UUID,
        default=None,
        help="Existing document UUID to create a new version (optional).",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Run ProcessAttemptUseCase directly in-process instead of Celery.",
    )
    parser.add_argument(
        "--with-outbox",
        action="store_true",
        help="Start an embedded OutboxPublisherRunner subprocess (for local runs without Docker).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Max seconds to wait for Celery worker completion (default: 300).",
    )
    return parser.parse_args()


def _start_outbox_runner() -> subprocess.Popen[bytes]:
    creationflags = (
        subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    )
    return subprocess.Popen(
        [sys.executable, "-m", _OUTBOX_RUNNER_MODULE],
        creationflags=creationflags,
    )


def _stop_outbox_runner(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return

    try:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.terminate()
        proc.wait(timeout=5.0)
    except Exception:
        proc.kill()
        proc.wait(timeout=2.0)


async def _iter_file_chunks(
    file_path: Path,
    chunk_size: int = 65_536,
) -> AsyncIterator[bytes]:
    with file_path.open("rb") as file_obj:
        while True:
            data = await asyncio.to_thread(file_obj.read, chunk_size)
            if not data:
                break
            yield data


async def _wait_for_completion(
    *,
    attempt_id: UUID,
    uow_factory: Callable[[], IngestionUnitOfWork],
    timeout_seconds: float,
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_seconds

    while True:
        async with uow_factory() as uow:
            attempt = await uow.attempts.get_by_id(attempt_id)

        if attempt is None:
            raise RuntimeError(f"Attempt {attempt_id} disappeared from database.")

        if attempt.status in _TERMINAL_STATUSES:
            return

        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"Timed out after {timeout_seconds:.0f}s waiting for attempt "
                f"{attempt_id} (last status: {attempt.status.value})."
            )

        await asyncio.sleep(1.0)


async def _print_report(
    *,
    attempt_id: UUID,
    document_id: UUID,
    uow_factory: Callable[[], IngestionUnitOfWork],
    engine: AsyncEngine,
) -> None:
    async with uow_factory() as uow:
        attempt = await uow.attempts.get_by_id(attempt_id)
        state = await uow.document_states.get_by_document_id(document_id)

    if attempt is None:
        print(f"Attempt {attempt_id} not found.")
        return

    print("\n=== Ingestion Result ===")
    print(f"Document ID   : {attempt.document_id}")
    print(f"Attempt ID    : {attempt.attempt_id}")
    print(f"Version       : {attempt.document_version}")
    print(
        f"File          : {attempt.filename} "
        f"({attempt.content_type}, {attempt.file_size} bytes)"
    )
    print(f"Attempt Status: {attempt.status.value}")
    if state is not None:
        print(
            f"Doc State     : {state.status.value} "
            f"(active_attempt_id={state.active_attempt_id}, "
            f"latest_version={state.latest_version})"
        )

    if attempt.started_at and attempt.finished_at:
        duration = (attempt.finished_at - attempt.started_at).total_seconds()
        print(f"Duration      : {duration:.2f}s")

    if attempt.status == IngestionAttemptStatus.FAILED:
        print(f"Error Code    : {attempt.error_code}")
        print(f"Error Message : {attempt.error_message}")
        return

    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT chunk_index, content, metadata "
                    "FROM chunks "
                    "WHERE attempt_id = :attempt_id "
                    "ORDER BY chunk_index ASC"
                ),
                {"attempt_id": attempt_id},
            )
        ).fetchall()

    print(f"Total Chunks  : {len(rows)}")
    for row in rows[:3]:
        meta = row.metadata or {}
        preview = row.content.replace("\n", " ")[:120]
        print(
            f"  [#{row.chunk_index}] tokens={meta.get('token_count')} "
            f"section='{meta.get('section_path', '')}' "
            f"pages={meta.get('page_numbers', [])} -> {preview}..."
        )


async def _run_cli(args: argparse.Namespace) -> None:
    resolved_file = args.file_path.resolve()
    if not resolved_file.is_file():
        raise FileNotFoundError(f"Input file not found: {resolved_file}")

    suffix = resolved_file.suffix.lower()
    content_type = _EXTENSION_TO_MIME.get(suffix)
    if content_type is None:
        raise ValueError(
            f"Unsupported extension '{suffix}'. "
            f"Supported: {', '.join(sorted(_EXTENSION_TO_MIME))}."
        )

    document_id = args.document_id or uuid4()
    engine = create_database_engine()
    session_factory = create_session_factory(engine)

    def uow_factory() -> IngestionUnitOfWork:
        return SQLAlchemyIngestionUnitOfWork(session_factory=session_factory)

    file_storage = LocalFileStorage(
        storage_dir=Path(settings.storage.local_dir),
        max_file_size=settings.storage.max_file_size_bytes,
    )
    ingest_use_case = IngestDocumentUseCase(
        file_storage=file_storage,
        uow=uow_factory(),
    )

    outbox_proc: subprocess.Popen[bytes] | None = None

    try:
        if args.with_outbox and not args.direct:
            outbox_proc = _start_outbox_runner()

        source = DocumentSource(
            document_id=document_id,
            filename=resolved_file.name,
            content_type=content_type,
            file_size=resolved_file.stat().st_size,
        )
        accepted = await ingest_use_case.ingest_document(
            source=source,
            content=_iter_file_chunks(resolved_file),
        )
        print(
            f"Accepted: document_id={accepted.document_id}, "
            f"attempt_id={accepted.attempt_id}"
        )

        if args.direct:
            print("Running pipeline directly in-process...")
            process_use_case = await build_process_attempt_use_case()
            await process_use_case.execute(accepted.attempt_id)
        else:
            print("Waiting for Outbox Relay + Celery worker to finish...")
            await _wait_for_completion(
                attempt_id=accepted.attempt_id,
                uow_factory=uow_factory,
                timeout_seconds=args.timeout,
            )

        await _print_report(
            attempt_id=accepted.attempt_id,
            document_id=accepted.document_id,
            uow_factory=uow_factory,
            engine=engine,
        )
    finally:
        if outbox_proc is not None:
            _stop_outbox_runner(outbox_proc)
        await engine.dispose()


def main() -> None:
    args = parse_args()
    loop_factory = (
        asyncio.SelectorEventLoop if sys.platform == "win32" else None
    )
    asyncio.run(_run_cli(args), loop_factory=loop_factory)


if __name__ == "__main__":
    main()
