from enum import Enum
from pydantic import BaseModel, field_validator, Field


class GenerationRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class GenerationMessage(BaseModel):
    role: GenerationRole
    content: str

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Message content must not be empty")

        return value


class GenerationParameters(BaseModel):
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
    )
    max_tokens: int | None = Field(
        default=None,
        gt=0,
    )
    context_window: int | None = Field(
        default=None,
        gt=0,
    )
    top_p: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
    )
    stop: list[str] | None = None


class GenerationRequest(BaseModel):
    messages: list[GenerationMessage] = Field(min_length=1)
    parameters: GenerationParameters | None = None


class GenerationUsage(BaseModel):
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)


class GenerationResult(BaseModel):
    content: str
    model: str | None = None
    usage: GenerationUsage | None = None
    finish_reason: str | None = None