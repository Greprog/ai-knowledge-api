import pytest
from pydantic import ValidationError

from app.model_access.generation.models import (
    GenerationResult,
    GenerationUsage,
)


def test_generation_usage_accepts_token_counts():
    usage = GenerationUsage(
        prompt_tokens=100,
        completion_tokens=50,
    )

    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 50


def test_generation_usage_accepts_missing_counts():
    usage = GenerationUsage()

    assert usage.prompt_tokens is None
    assert usage.completion_tokens is None


@pytest.mark.parametrize("field", ["prompt_tokens", "completion_tokens"])
def test_generation_usage_rejects_negative_counts(field):
    with pytest.raises(ValidationError):
        GenerationUsage(**{field: -1})


def test_generation_result_accepts_content_only():
    result = GenerationResult(content="Hello!")

    assert result.content == "Hello!"
    assert result.model is None
    assert result.usage is None
    assert result.finish_reason is None


def test_generation_result_accepts_all_fields():
    result = GenerationResult(
        content="Hello!",
        model="qwen3.5:4b",
        usage=GenerationUsage(
            prompt_tokens=10,
            completion_tokens=5,
        ),
        finish_reason="stop",
    )

    assert result.content == "Hello!"
    assert result.model == "qwen3.5:4b"
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 5
    assert result.finish_reason == "stop"


def test_generation_result_requires_content():
    with pytest.raises(ValidationError):
        GenerationResult()