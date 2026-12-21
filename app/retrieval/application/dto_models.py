from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RetrievalQuery(BaseModel):
    query_text: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    document_ids: tuple[UUID, ...] | None = None

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    @field_validator("query_text")
    @classmethod
    def validate_query_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Query text must not be empty.")
        return normalized


class RetrievedChunkDTO(BaseModel):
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

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )


class RetrievalResult(BaseModel):
    query: str
    chunks: tuple[RetrievedChunkDTO, ...]
    formatted_context: str

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    @property
    def is_empty(self) -> bool:
        return len(self.chunks) == 0
