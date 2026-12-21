from pydantic import BaseModel, ConfigDict, Field


class EmbeddingModelInfo(BaseModel):
    model_name: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    dimensions: int = Field(gt=0)
    normalize: bool
    max_input_tokens: int = Field(gt=0)

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )