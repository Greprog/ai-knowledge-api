import asyncio
from uuid import UUID

from sqlalchemy import bindparam, text

from app.ingestion.domain.enums import IngestionAttemptStatus


# Имена таблицы и колонок соответствуют IngestionAttempt.
# expanding=True позволяет передать список UUID в IN.
ATTEMPT_STATUS_QUERY = text(
    """
    SELECT attempt_id, status, filename, error_code, error_message
    FROM ingestion_attempts
    WHERE attempt_id IN :attempt_ids
    """
).bindparams(
    bindparam("attempt_ids", expanding=True)
)


async def read_attempt_statuses(
    *,
    session_factory,
    attempt_ids: list[UUID],
) -> dict[UUID, dict]:
    """Читает статусы всех переданных попыток одним SELECT."""

    if not attempt_ids:
        return {}

    async with session_factory() as session:
        result = await session.execute(
            ATTEMPT_STATUS_QUERY,
            {"attempt_ids": attempt_ids},
        )
        rows = result.mappings().all()

    return {
        row["attempt_id"]: {
            "status": row["status"],
            "filename": row["filename"],
            "error_code": row["error_code"],
            "error_message": row["error_message"],
        }
        for row in rows
    }


async def wait_for_completions(
    *,
    session_factory,
    attempts: dict[UUID, str],
    timeout_seconds: float = 300.0,
    poll_interval_seconds: float = 1.0,
) -> None:
    """Ожидает завершения всех переданных попыток индексации."""

    terminal_statuses = {
        IngestionAttemptStatus.SUCCEEDED.value,
        IngestionAttemptStatus.FAILED.value,
        IngestionAttemptStatus.SUPERSEDED.value,
    }

    pending_ids = set(attempts)
    completed: dict[UUID, dict] = {}

    deadline = (
        asyncio.get_running_loop().time() + timeout_seconds
    )

    print(f"\nWaiting for {len(pending_ids)} Celery task(s)...")

    while pending_ids:
        statuses = await read_attempt_statuses(
            session_factory=session_factory,
            attempt_ids=list(pending_ids),
        )

        # Принятая попытка должна существовать в БД.
        missing_ids = pending_ids - statuses.keys()

        if missing_ids:
            missing = ", ".join(
                str(item)
                for item in sorted(missing_ids, key=str)
            )
            raise RuntimeError(
                "Accepted ingestion attempt(s) not found "
                f"in database: {missing}"
            )

        for attempt_id, info in statuses.items():
            status = info["status"]

            if hasattr(status, "value"):
                status = status.value

            if status in terminal_statuses:
                info["status"] = status
                completed[attempt_id] = info
                pending_ids.remove(attempt_id)

        if not pending_ids:
            break

        remaining = (
            deadline - asyncio.get_running_loop().time()
        )

        if remaining <= 0:
            print(
                "\n[Timeout] Some ingestion tasks "
                "are still running:"
            )

            for attempt_id in sorted(pending_ids, key=str):
                print(
                    f"  {attempts[attempt_id]} "
                    f"| attempt_id={attempt_id}"
                )

            return

        await asyncio.sleep(
            min(poll_interval_seconds, remaining)
        )

    print("\n=== Ingestion results ===")

    for attempt_id, filename in attempts.items():
        info = completed[attempt_id]
        status = info["status"]

        print(
            f"[{status}] {filename} "
            f"| attempt_id={attempt_id}"
        )

        if status == IngestionAttemptStatus.FAILED.value:
            print(
                f"    Error: {info['error_code']} "
                f"— {info['error_message']}"
            )