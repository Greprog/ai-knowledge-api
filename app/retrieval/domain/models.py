from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: UUID
    document_id: UUID
    attempt_id: UUID
    document_version: int
    chunk_index: int
    filename: str
    content: str
    score: float
    section_path: str | None = None
    page_numbers: tuple[int, ...] = ()
    token_count: int | None = None