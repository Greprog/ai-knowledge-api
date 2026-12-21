from typing import Annotated
from pydantic import (
    BaseModel,
    ConfigDict,
    StringConstraints,
    field_validator,
)


ShortString = Annotated[
    str,
    StringConstraints(min_length=3, max_length=50),
]

class DocumentCreate(BaseModel):
    title: ShortString
    description: str | None = None
    author_id: int | None = None

class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: ShortString
    description: str | None = None

class DocumentUpdate(BaseModel):
    title: ShortString | None = None
    description: str | None = None
    author_id: int | None = None

    @field_validator("title")
    @classmethod
    def title_cannot_be_null(
        cls,
        value: ShortString | None,
    ) -> ShortString:
        if value is None:
            raise ValueError("title cannot be null")
        return value
