
import pytest
from pydantic import ValidationError

from app.model_access.embeddings.models import EmbeddingModelInfo


@pytest.fixture
def valid_model_info_data() -> dict:
    return {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "model_revision": "main",
        "dimensions": 384,
        "normalize": True,
        "max_input_tokens": 512,
    }


# A. Successful model creation


def test_embedding_model_info_creates_valid_instance(
    valid_model_info_data: dict,
) -> None:
    model_info = EmbeddingModelInfo(**valid_model_info_data)

    assert model_info.model_name == valid_model_info_data["model_name"]
    assert model_info.model_revision == valid_model_info_data["model_revision"]
    assert model_info.dimensions == valid_model_info_data["dimensions"]
    assert model_info.normalize is valid_model_info_data["normalize"]
    assert model_info.max_input_tokens == valid_model_info_data["max_input_tokens"]


def test_embedding_model_info_accepts_false_normalize(
    valid_model_info_data: dict,
) -> None:
    valid_model_info_data["normalize"] = False

    model_info = EmbeddingModelInfo(**valid_model_info_data)

    assert model_info.normalize is False


# B. String field validation


@pytest.mark.parametrize(
    "field",
    ["model_name", "model_revision"],
)
@pytest.mark.parametrize(
    "value",
    ["",],
)
def test_embedding_model_info_rejects_empty_strings(
    valid_model_info_data: dict,
    field: str,
    value: str,
) -> None:
    valid_model_info_data[field] = value

    with pytest.raises(ValidationError):
        EmbeddingModelInfo(**valid_model_info_data)


@pytest.mark.parametrize(
    "field",
    ["model_name", "model_revision"],
)
def test_embedding_model_info_rejects_missing_required_string_fields(
    valid_model_info_data: dict,
    field: str,
) -> None:
    valid_model_info_data.pop(field)

    with pytest.raises(ValidationError):
        EmbeddingModelInfo(**valid_model_info_data)


# C. Numeric field validation


@pytest.mark.parametrize(
    "value",
    [0, -1],
)
def test_embedding_model_info_rejects_non_positive_dimensions(
    valid_model_info_data: dict,
    value: int,
) -> None:
    valid_model_info_data["dimensions"] = value

    with pytest.raises(ValidationError):
        EmbeddingModelInfo(**valid_model_info_data)


@pytest.mark.parametrize(
    "value",
    [0, -1],
)
def test_embedding_model_info_rejects_non_positive_max_input_tokens(
    valid_model_info_data: dict,
    value: int,
) -> None:
    valid_model_info_data["max_input_tokens"] = value

    with pytest.raises(ValidationError):
        EmbeddingModelInfo(**valid_model_info_data)


# D. Required field validation


@pytest.mark.parametrize(
    "field",
    [
        "model_name",
        "model_revision",
        "dimensions",
        "normalize",
        "max_input_tokens",
    ],
)
def test_embedding_model_info_rejects_missing_required_fields(
    valid_model_info_data: dict,
    field: str,
) -> None:
    valid_model_info_data.pop(field)

    with pytest.raises(ValidationError):
        EmbeddingModelInfo(**valid_model_info_data)


# E. Model configuration


def test_embedding_model_info_is_immutable(
    valid_model_info_data: dict,
) -> None:
    model_info = EmbeddingModelInfo(**valid_model_info_data)

    with pytest.raises(ValidationError):
        model_info.dimensions = 768


def test_embedding_model_info_rejects_extra_fields(
    valid_model_info_data: dict,
) -> None:
    valid_model_info_data["unexpected_field"] = "unexpected"

    with pytest.raises(ValidationError):
        EmbeddingModelInfo(**valid_model_info_data)
