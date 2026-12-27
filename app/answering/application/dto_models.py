from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.retrieval.application.dto_models import RetrievedChunkDTO


class ChatRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class ChatTurn(BaseModel):
    role: ChatRole
    content: str

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Chat turn content must not be empty.")
        return normalized


class AnswerRequest(BaseModel):
    question: str
    session_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    # Reserved for future role-based access control (RBAC) and agent-scoped retrieval.
    document_ids: tuple[UUID, ...] | None = None
    # Reserved for future multi-agent orchestration (role-specific instructions).
    system_prompt_override: str | None = None

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Question must not be empty.")
        return normalized

    @field_validator("session_id", "system_prompt_override")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None


class AnswerResponse(BaseModel):
    answer: str
    sources: tuple[RetrievedChunkDTO, ...] = ()
    formatted_sources: str = ""
    is_grounded: bool
    model_name: str | None = None

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )
