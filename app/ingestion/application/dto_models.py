from uuid import UUID
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, AwareDatetime, field_validator
from app.ingestion.domain.enums import IngestionAttemptStatus


class DocumentSource(BaseModel):
    document_id: UUID
    filename: str = Field(min_length=1)
    content_type: str = Field(min_length=1)
    file_size: int = Field(ge=0)

    @field_validator("content_type")
    @classmethod
    def normalize_content_type(cls, value: str) -> str:
        return value.split(";", maxsplit=1)[0].strip().lower()

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )


class IngestionAccepted(BaseModel):
    document_id: UUID
    attempt_id: UUID
    status: IngestionAttemptStatus = IngestionAttemptStatus.PENDING

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )


class OutboxEvent(BaseModel):
    event_id: UUID
    event_type: str = Field(min_length=1)
    payload: Any
    created_at: AwareDatetime

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

class StoredFile(BaseModel):
    source_path: str = Field(min_length=1)
    actual_size: int = Field(ge=0)

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )