class RetrievalError(Exception):
    """Base exception for retrieval application errors."""


class InvalidRetrievalQueryError(RetrievalError):
    """Raised when a retrieval query or its parameters are invalid."""


class RetrievalStorageError(RetrievalError):
    """Raised when the vector store fails to execute a search query."""