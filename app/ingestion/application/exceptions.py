class IngestionError(Exception):
    """Base exception for the ingestion module."""


class PermanentIngestionError(IngestionError):
    """An error that cannot be resolved by retrying the same attempt."""


class TransientIngestionError(IngestionError):
    """A temporary error that may be resolved by retrying."""


# File validation and storage
class UnsupportedMediaTypeError(PermanentIngestionError):
    """File format is not supported or detected MIME type does not match the declared one."""


class FileTooLargeError(PermanentIngestionError):
    """Uploaded file size exceeds the maximum allowed limit."""


class EmptyFileError(PermanentIngestionError):
    """Uploaded file is empty (0 bytes)."""


class FileSizeMismatchError(PermanentIngestionError):
    """Actual file size does not match the size declared in DocumentSource."""


class StorageSecurityError(PermanentIngestionError):
    """Attempted to access or delete a file outside the allowed storage directory."""


# Parsing and pipeline output
class CorruptedDocumentError(PermanentIngestionError):
    """Document file is damaged or cannot be parsed."""


class EmptyDocumentContentError(PermanentIngestionError):
    """No extractable text content found in the document."""


class InvalidPipelineOutputError(PermanentIngestionError):
    """Pipeline returned chunks that do not match the target document or attempt."""


class AttemptLeaseLostError(TransientIngestionError):
    """Worker lost ownership of the attempt lease before completion."""