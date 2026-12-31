import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


DOCUMENTS_DIR = Path("/app/documents")
CHAT_LOGS_DIR = Path("data/chat_logs")

SUPPORTED_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": (
        "application/vnd.openxmlformats-officedocument"
        ".wordprocessingml.document"
    ),
    ".html": "text/html",
    ".htm": "text/html",
    ".txt": "text/plain",
}


def resolve_document_path(raw_path: str) -> Path:
    candidate = Path(raw_path.strip().strip('"').strip("'"))

    if candidate.is_file():
        return candidate.resolve()

    in_docs = DOCUMENTS_DIR / candidate
    if in_docs.is_file():
        return in_docs.resolve()

    raise FileNotFoundError(f"File not found: {raw_path}")


def create_transcript_file(session_id: str) -> Path:
    CHAT_LOGS_DIR.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = CHAT_LOGS_DIR / f"chat_{stamp}_{session_id[:8]}.md"

    path.write_text(
        f"# Chat Session `{session_id}`\n\n",
        encoding="utf-8",
    )
    return path


def append_transcript(
    path: Path,
    question: str,
    answer: str,
    sources: str,
) -> None:
    block = f"## User\n{question}\n\n## Assistant\n{answer}\n"

    if sources:
        block += f"\n**Sources:**\n{sources}\n"

    block += "\n---\n\n"

    with path.open("a", encoding="utf-8") as file_obj:
        file_obj.write(block)


async def iter_file_chunks(
    file_path: Path,
    chunk_size: int = 65_536,
) -> AsyncIterator[bytes]:
    with file_path.open("rb") as file_obj:
        while True:
            data = await asyncio.to_thread(file_obj.read, chunk_size)

            if not data:
                break

            yield data