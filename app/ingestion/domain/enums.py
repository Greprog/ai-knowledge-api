from enum import StrEnum


class IngestionAttemptStatus(StrEnum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    SUPERSEDED = "SUPERSEDED"


class IngestionDocumentStatus(StrEnum):
    NOT_INDEXED = "NOT_INDEXED"
    INDEXED = "INDEXED"