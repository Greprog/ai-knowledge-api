class ModelAccessError(Exception):
    """Base exception for Model Access errors."""


class ModelProviderUnavailableError(ModelAccessError):
    """Raised when a model provider is unavailable."""


class ModelProviderError(ModelAccessError):
    """Raised when a model provider returns an error."""


class ModelResponseError(ModelAccessError):
    """Raised when a provider response is invalid or cannot be processed."""


class ModelInitializationError(ModelAccessError):
    """Raised when a model cannot be initialized."""


class ModelInputError(ModelAccessError):
    """Raised when model input is invalid or cannot be processed."""


class ModelInferenceError(ModelAccessError):
    """Raised when model inference fails or produces an invalid result."""