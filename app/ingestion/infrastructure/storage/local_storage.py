import asyncio
import contextlib
import os
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from pathlib import Path
from typing import BinaryIO, TypeVar
from uuid import UUID

from app.ingestion.application.dto_models import (
    DocumentSource,
    StoredFile,
)
from app.ingestion.application.exceptions import (
    EmptyFileError,
    FileSizeMismatchError,
    FileTooLargeError,
    StorageSecurityError,
)


T = TypeVar("T")


async def _run_blocking(
    func: Callable[..., T],
    *args: object,
    **kwargs: object,
) -> T:
    """Wait for the thread operation to finish even if this task is cancelled."""
    task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))

    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await task
        raise


class LocalFileStorage:
    _MIME_EXTENSIONS = {
        "application/pdf": ".pdf",
        (
            "application/"
            "vnd.openxmlformats-officedocument.wordprocessingml.document"
        ): ".docx",
        "text/html": ".html",
        "text/plain": ".txt",
    }

    def __init__(
        self,
        storage_dir: Path,
        max_file_size: int = 50 * 1024 * 1024,
    ) -> None:
        if max_file_size <= 0:
            raise ValueError("max_file_size must be greater than zero.")

        self._storage_dir = storage_dir
        self._max_file_size = max_file_size

    async def store(
        self,
        attempt_id: UUID,
        source: DocumentSource,
        content: AsyncIterator[bytes],
    ) -> StoredFile:
        declared_mime = (
            source.content_type.split(";", maxsplit=1)[0].strip().lower()
        )
        extension = self._MIME_EXTENSIONS.get(declared_mime, ".bin")
        filename = f"{attempt_id}{extension}"

        await _run_blocking(
            self._storage_dir.mkdir,
            parents=True,
            exist_ok=True,
        )

        part_path = self._storage_dir / f"{filename}.part"
        final_path = self._storage_dir / filename

        actual_size = 0
        file_handle: BinaryIO | None = None
        file_published = False
        io_lock = threading.Lock()

        def open_part() -> None:
            nonlocal file_handle

            with io_lock:
                file_handle = part_path.open("wb")

        def write_chunk(data: bytes) -> None:
            with io_lock:
                if file_handle is None or file_handle.closed:
                    raise RuntimeError("File is not open for writing.")

                file_handle.write(data)

        def close_file() -> None:
            nonlocal file_handle

            with io_lock:
                if file_handle is None:
                    return

                handle = file_handle
                file_handle = None
                handle.close()

        def close_file_safely() -> None:
            try:
                close_file()
            except Exception:
                pass

        def publish_file() -> None:
            nonlocal file_published

            with io_lock:
                os.replace(part_path, final_path)
                file_published = True

        try:
            await _run_blocking(open_part)

            async for chunk in content:
                if not isinstance(chunk, bytes):
                    raise TypeError("Content stream must yield bytes.")

                if not chunk:
                    continue

                actual_size += len(chunk)

                if actual_size > self._max_file_size:
                    raise FileTooLargeError(
                        f"File exceeds maximum size of "
                        f"{self._max_file_size} bytes."
                    )

                await _run_blocking(write_chunk, chunk)

            await _run_blocking(close_file)

            if actual_size == 0:
                raise EmptyFileError("Uploaded file is empty.")

            if actual_size != source.file_size:
                raise FileSizeMismatchError(
                    f"File size mismatch: expected {source.file_size}, "
                    f"received {actual_size} bytes."
                )

            await _run_blocking(publish_file)

            return StoredFile(
                source_path=str(final_path),
                actual_size=actual_size,
            )

        except BaseException:
            await _run_blocking(close_file_safely)

            with io_lock:
                published = file_published

            cleanup_path = final_path if published else part_path

            with contextlib.suppress(Exception):
                await self._remove_if_exists(cleanup_path)

            raise

    @contextlib.asynccontextmanager
    async def open_file(self, source_path: str) -> AsyncGenerator[Path]:
        resolved_path = await self._resolve_safe_path(source_path)

        exists = await _run_blocking(resolved_path.is_file)
        if not exists:
            raise FileNotFoundError(
                f"Stored document file not found: {source_path}"
            )

        yield resolved_path

    async def delete(self, source_path: str) -> None:
        resolved_path = await self._resolve_safe_path(source_path)
        await self._remove_if_exists(resolved_path)

    async def _resolve_safe_path(self, source_path: str) -> Path:
        path = Path(source_path)

        try:
            resolved_path = await _run_blocking(path.resolve)
            resolved_root = await _run_blocking(self._storage_dir.resolve)
        except (OSError, RuntimeError) as exc:
            raise StorageSecurityError(
                "Failed to resolve file path safely."
            ) from exc

        if (
            resolved_path == resolved_root
            or resolved_path.parent != resolved_root
        ):
            raise StorageSecurityError(
                "Target path must be a direct file inside the storage directory."
            )

        return resolved_path

    async def _remove_if_exists(self, path: Path) -> None:
        def remove() -> None:
            try:
                path.unlink()
            except FileNotFoundError:
                pass

        await _run_blocking(remove)
