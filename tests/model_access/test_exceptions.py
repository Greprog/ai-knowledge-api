from app.model_access.exceptions import (
    ModelAccessError,
    ModelProviderError,
    ModelProviderUnavailableError,
    ModelResponseError,
)


def test_all_model_access_errors_inherit_from_base():
    assert issubclass(ModelProviderUnavailableError, ModelAccessError)
    assert issubclass(ModelProviderError, ModelAccessError)
    assert issubclass(ModelResponseError, ModelAccessError)


def test_model_access_error_can_catch_all_subtypes():
    errors = [
        ModelProviderUnavailableError("Unavailable"),
        ModelProviderError("Provider error"),
        ModelResponseError("Invalid response"),
    ]

    for error in errors:
        try:
            raise error
        except ModelAccessError:
            pass
        else:
            raise AssertionError("ModelAccessError did not catch its subtype")