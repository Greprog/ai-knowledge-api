import asyncio
from pathlib import Path
from uuid import UUID, uuid4
from collections.abc import Callable

from app.ingestion.application.dto_models import DocumentSource
from app.ingestion.application.use_cases.ingest_document import (
    IngestDocumentUseCase,
)

from scripts.cli.helpers import (
    DOCUMENTS_DIR,
    SUPPORTED_TYPES,
    iter_file_chunks,
    resolve_document_path,
)
from scripts.cli.polling import wait_for_completions


async def submit_documents(
    *,
    file_paths: list[Path],
    ingest_use_case_factory: Callable[[], IngestDocumentUseCase],
    session_factory,
) -> None:
    accepted_attempts: dict[UUID, str] = {}

    for file_path in file_paths:
        try:
            content_type = SUPPORTED_TYPES.get(
                file_path.suffix.lower()
            )

            if content_type is None:
                raise ValueError(
                    f"Unsupported extension: {file_path.suffix}"
                )

            source = DocumentSource(
                document_id=uuid4(),
                filename=file_path.name,
                content_type=content_type,
                file_size=file_path.stat().st_size,
            )

            ingest_use_case = ingest_use_case_factory()
            accepted = await ingest_use_case.ingest_document(
                source=source,
                content=iter_file_chunks(file_path),
            )

            accepted_attempts[accepted.attempt_id] = file_path.name

            print(
                f"[Accepted] {file_path.name} | "
                f"document_id={accepted.document_id} | "
                f"attempt_id={accepted.attempt_id}"
            )

        except Exception as exc:
            print(f"[Submit error] {file_path}: {exc}")

    if not accepted_attempts:
        print("No documents were accepted for indexing.")
        return

    await wait_for_completions(
        session_factory=session_factory,
        attempts=accepted_attempts,
    )


async def run_ingest_mode(
    *,
    ingest_use_case_factory: Callable[[], IngestDocumentUseCase],
    session_factory,
) -> None:
    pending_files: list[Path] = []

    print("\n[Ingest] Add document paths one at a time.")
    print(f"Files can be selected by name from: {DOCUMENTS_DIR}")
    print("Commands:")
    print("  /list   - show files in the documents directory")
    print("  /all    - add all supported files from the documents directory")
    print("  /queue  - show files currently queued")
    print("  /clear  - clear the current queue")
    print("  /submit - submit queued files and wait for their results")
    print("  /back   - return to the main menu\n")

    while True:
        raw = await asyncio.to_thread(
            input,
            "File or command > ",
        )
        value = raw.strip()

        if not value:
            continue

        if value == "/back":
            if pending_files:
                print(
                    f"Queue discarded: {len(pending_files)} file(s) "
                    "were not submitted."
                )

            return

        if value == "/list":
            if DOCUMENTS_DIR.is_dir():
                files = sorted(
                    path.name
                    for path in DOCUMENTS_DIR.iterdir()
                    if path.is_file()
                )

                print(
                    "Available files:",
                    ", ".join(files) if files else "(empty)",
                )
            else:
                print(f"Directory not found: {DOCUMENTS_DIR}")

            continue

        if value == "/all":
            if not DOCUMENTS_DIR.is_dir():
                print(f"Directory not found: {DOCUMENTS_DIR}")
                continue
            added = 0
            for path in sorted(DOCUMENTS_DIR.iterdir()):
                if (
                    path.is_file()
                    and path.suffix.lower() in SUPPORTED_TYPES
                    and path.resolve() not in pending_files
                ):
                    pending_files.append(path.resolve())
                    added += 1
            print(f"Added {added} file(s) (total queued: {len(pending_files)})")
            continue

        if value == "/queue":
            if not pending_files:
                print("Queue is empty.")
            else:
                print("Queued files:")

                for index, file_path in enumerate(
                    pending_files,
                    start=1,
                ):
                    print(f"  {index}. {file_path}")

            continue

        if value == "/clear":
            count = len(pending_files)
            pending_files.clear()

            print(f"Removed {count} file(s) from the queue.")
            continue

        if value == "/submit":
            if not pending_files:
                print("Queue is empty.")
                continue

            batch = pending_files.copy()
            pending_files.clear()

            await submit_documents(
                file_paths=batch,
                ingest_use_case_factory=ingest_use_case_factory,
                session_factory=session_factory,
            )

            continue

        try:
            file_path = resolve_document_path(value)

            if file_path.suffix.lower() not in SUPPORTED_TYPES:
                raise ValueError(
                    f"Unsupported extension: {file_path.suffix}"
                )

            pending_files.append(file_path)

            print(
                f"Queued: {file_path.name} "
                f"(total queued: {len(pending_files)})"
            )

        except Exception as exc:
            print(f"[Error] {exc}")