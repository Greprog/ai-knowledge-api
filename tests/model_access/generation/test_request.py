import pytest
from pydantic import ValidationError

from app.model_access.generation.models import (
    GenerationMessage,
    GenerationParameters,
    GenerationRequest,
    GenerationRole,
)


def test_generation_request_accepts_one_message():
    request = GenerationRequest(
        messages=[
            GenerationMessage(
                role=GenerationRole.USER,
                content="Hello",
            )
        ]
    )

    assert len(request.messages) == 1
    assert request.parameters is None


def test_generation_request_accepts_multiple_messages():
    request = GenerationRequest(
        messages=[
            GenerationMessage(role="system", content="Be helpful"),
            GenerationMessage(role="user", content="Hello"),
            GenerationMessage(role="assistant", content="Hi"),
        ]
    )

    assert len(request.messages) == 3


def test_generation_request_accepts_parameters():
    parameters = GenerationParameters(temperature=0.7, max_tokens=100)

    request = GenerationRequest(
        messages=[
            GenerationMessage(role="user", content="Hello"),
        ],
        parameters=parameters,
    )

    assert request.parameters == parameters


def test_generation_request_rejects_empty_messages():
    with pytest.raises(ValidationError):
        GenerationRequest(messages=[])


def test_generation_request_rejects_missing_messages():
    with pytest.raises(ValidationError):
        GenerationRequest()