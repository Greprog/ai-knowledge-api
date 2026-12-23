from pgvector.sqlalchemy import Vector
from sqlalchemy import Integer, String, Text, column, table
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

chunks = table(
    "chunks",
    column("chunk_id", PG_UUID(as_uuid=True)),
    column("document_id", PG_UUID(as_uuid=True)),
    column("attempt_id", PG_UUID(as_uuid=True)),
    column("chunk_index", Integer),
    column("content", Text),
    column("embedding", Vector(384)),
    column("metadata", JSONB),
)

ingestion_document_state = table(
    "ingestion_document_state",
    column("document_id", PG_UUID(as_uuid=True)),
    column("status", String),
    column("active_attempt_id", PG_UUID(as_uuid=True)),
)

ingestion_attempts = table(
    "ingestion_attempts",
    column("attempt_id", PG_UUID(as_uuid=True)),
    column("document_version", Integer),
    column("filename", Text),
)
