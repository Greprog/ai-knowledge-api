import pytest
from pydantic import ValidationError

from app.model_access.generation.models import (
    GenerationMessage,
    GenerationRole,
)


@pytest.mark.parametrize(
    "role",
    [
        GenerationRole.SYSTEM,
        GenerationRole.USER,
        GenerationRole.ASSISTANT,
    ],
)
def test_generation_message_accepts_valid_roles(role):
    message = GenerationMessage(
        role=role,
        content="Hello!",
    )

    assert message.role == role
    assert message.content == "Hello!"


def test_generation_message_accepts_string_role():
    message = GenerationMessage(
        role="user",
        content="Hello!",
    )

    assert message.role == GenerationRole.USER


def test_generation_message_rejects_invalid_role():
    with pytest.raises(ValidationError):
        GenerationMessage(
            role="tool",
            content="Hello!",
        )


@pytest.mark.parametrize("content", ["", "   ", "\t\n"])
def test_generation_message_rejects_empty_content(content):
    with pytest.raises(ValidationError):
        GenerationMessage(
            role=GenerationRole.USER,
            content=content,
        )


def test_generation_message_strips_content():
    message = GenerationMessage(
        role=GenerationRole.USER,
        content="  Hello!  ",
    )

    assert message.content == "Hello!"