from typing import Any
from dataclasses import dataclass, field
from datetime import         datetime
from uuid import UUID, uuid4

from app.ingestion.domain.enums import (
    IngestionAttemptStatus,
    IngestionDocumentStatus,
)


@dataclass
class IngestionAttempt:
    attempt_id: UUID
    document_id: UUID
    document_version: int
    filename: str
    content_type: str
    file_size: int
    source_path: str
    status: IngestionAttemptStatus
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    lease_token: UUID | None = None
    lease_expires_at: datetime | None = None
    error_code: str | None = None
    error_message: str | None = None
    recovery_count: int = 0

@dataclass
class IngestionDocumentState:
    document_id: UUID
    status: IngestionDocumentStatus
    active_attempt_id: UUID | None = None
    latest_version: int = 0

@dataclass(frozen=True)
class Chunk:
    document_id: UUID
    attempt_id: UUID
    chunk_index: int
    content: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_id: UUID = field(default_factory=uuid4)