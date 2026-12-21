from itertools import batched
from typing import Any

from app.ingestion.application.exceptions import EmptyDocumentContentError
from app.ingestion.application.ports.protocols import (
    FileStorageProtocol,
    IngestionPipelineProtocol,
)
from app.ingestion.domain.models import Chunk, IngestionAttempt
from app.ingestion.infrastructure.pipeline.chunk_builder import ChunkBuilder
from app.ingestion.infrastructure.pipeline.contracts import (
    DocumentParserProtocol,
    FileTypeDetectorProtocol,
    TextNormalizerProtocol,
)
from app.ingestion.infrastructure.pipeline.document_models import ChunkDraft
from app.model_access.embeddings.protocols import EmbeddingsProtocol


class IngestionPipeline(IngestionPipelineProtocol):
    """Orchestrate document type detection, parsing, normalization, chunking, and embedding."""

    def __init__(
        self,
        *,
        file_storage: FileStorageProtocol,
        file_type_detector: FileTypeDetectorProtocol,
        document_parser: DocumentParserProtocol,
        text_normalizer: TextNormalizerProtocol,
        chunk_builder: ChunkBuilder,
        embeddings: EmbeddingsProtocol,
        embedding_batch_size: int = 32,
    ) -> None:
        if embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be greater than zero.")

        self._file_storage = file_storage
        self._file_type_detector = file_type_detector
        self._document_parser = document_parser
        self._text_normalizer = text_normalizer
        self._chunk_builder = chunk_builder
        self._embeddings = embeddings
        self._embedding_batch_size = embedding_batch_size

    async def process(self, attempt: IngestionAttempt) -> list[Chunk]:
        async with self._file_storage.open_file(attempt.source_path) as file_path:
            detected_format = await self._file_type_detector.detect(
                file_path=file_path,
                declared_content_type=attempt.content_type,
                filename=attempt.filename,
            )

            parsed_document = await self._document_parser.parse(
                file_path=file_path,
                document_format=detected_format,
                filename=attempt.filename,
            )

        normalized_document = self._text_normalizer.normalize(parsed_document)
        chunk_drafts = self._chunk_builder.build(normalized_document)

        if not chunk_drafts:
            raise EmptyDocumentContentError(
                "No chunks were generated from the document."
            )

        embeddings = await self._embed_drafts(chunk_drafts)
        return self._assemble_domain_chunks(
            attempt=attempt,
            drafts=chunk_drafts,
            embeddings=embeddings,
        )

    async def _embed_drafts(
        self,
        drafts: list[ChunkDraft],
    ) -> list[list[float]]:
        vectors: list[list[float]] = []

        for batch in batched(drafts, self._embedding_batch_size):
            batch_texts = [draft.content for draft in batch]
            batch_vectors = await self._embeddings.embed_documents(batch_texts)
            vectors.extend(batch_vectors)

        return vectors

    def _assemble_domain_chunks(
        self,
        *,
        attempt: IngestionAttempt,
        drafts: list[ChunkDraft],
        embeddings: list[list[float]],
    ) -> list[Chunk]:
        model_info = self._embeddings.model_info
        chunks: list[Chunk] = []

        for draft, embedding in zip(drafts, embeddings, strict=True):
            metadata: dict[str, Any] = dict(draft.metadata)
            metadata["embedding_model"] = model_info.model_name
            if model_info.model_revision:
                metadata["embedding_revision"] = model_info.model_revision

            chunks.append(
                Chunk(
                    document_id=attempt.document_id,
                    attempt_id=attempt.attempt_id,
                    chunk_index=draft.chunk_index,
                    content=draft.content,
                    embedding=embedding,
                    metadata=metadata,
                )
            )

        return chunks
