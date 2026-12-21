import pytest
from pydantic import ValidationError
from app.model_access.generation.models import GenerationParameters


def test_generation_parameters_can_be_empty():
    parameters = GenerationParameters()

    assert parameters.temperature is None
    assert parameters.max_tokens is None
    assert parameters.top_p is None
    assert parameters.stop is None


@pytest.mark.parametrize("temperature", [0.0, 0.7, 2.0])
def test_temperature_accepts_valid_values(temperature):
    parameters = GenerationParameters(temperature=temperature)

    assert parameters.temperature == temperature


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_temperature_rejects_invalid_values(temperature):
    with pytest.raises(ValidationError):
        GenerationParameters(temperature=temperature)


@pytest.mark.parametrize("max_tokens", [1, 100, 1000])
def test_max_tokens_accepts_positive_values(max_tokens):
    parameters = GenerationParameters(max_tokens=max_tokens)

    assert parameters.max_tokens == max_tokens


@pytest.mark.parametrize("max_tokens", [0, -1])
def test_max_tokens_rejects_invalid_values(max_tokens):
    with pytest.raises(ValidationError):
        GenerationParameters(max_tokens=max_tokens)


@pytest.mark.parametrize("top_p", [0.01, 0.5, 1.0])
def test_top_p_accepts_valid_values(top_p):
    parameters = GenerationParameters(top_p=top_p)

    assert parameters.top_p == top_p


@pytest.mark.parametrize("top_p", [0.0, -0.1, 1.1])
def test_top_p_rejects_invalid_values(top_p):
    with pytest.raises(ValidationError):
        GenerationParameters(top_p=top_p)


def test_stop_accepts_list_of_strings():
    parameters = GenerationParameters(stop=["END", "STOP"])

    assert parameters.stop == ["END", "STOP"]


def test_stop_accepts_empty_list():
    parameters = GenerationParameters(stop=[])

    assert parameters.stop == []


def test_stop_rejects_non_string_items():
    with pytest.raises(ValidationError):
        GenerationParameters(stop=["END", 123])
