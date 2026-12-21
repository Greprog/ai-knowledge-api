import asyncio
import os
from collections.abc import Callable
from pathlib import Path

from app.core.config import settings
from app.core.worker_runtime import get_worker_session_factory
from app.ingestion.application.ports.protocols import (
    FileStorageProtocol,
    IngestionPipelineProtocol,
)
from app.ingestion.application.ports.unit_of_work import IngestionUnitOfWork
from app.ingestion.application.use_cases.process_attempt import (
    ProcessAttemptUseCase,
)
from app.ingestion.infrastructure.persistence.unit_of_work import (
    SQLAlchemyIngestionUnitOfWork,
)
from app.ingestion.infrastructure.pipeline.chunk_builder import ChunkBuilder
from app.ingestion.infrastructure.pipeline.detector import FileTypeDetector
from app.ingestion.infrastructure.pipeline.docling_adapter import DoclingAdapter
from app.ingestion.infrastructure.pipeline.document_models import (
    ChunkingConfig,
)
from app.ingestion.infrastructure.pipeline.ingestion_pipeline import (
    IngestionPipeline,
)
from app.ingestion.infrastructure.pipeline.normalizer import TextNormalizer
from app.ingestion.infrastructure.pipeline.contracts import (
    DocumentParserProtocol,
)
from app.ingestion.infrastructure.storage.local_storage import LocalFileStorage
from app.model_access.embeddings.protocols import EmbeddingsProtocol
from app.model_access.embeddings.providers.sentence_transformers import (
    SentenceTransformersEmbeddingsAdapter,
)

_worker_embeddings: EmbeddingsProtocol | None = None
_worker_embeddings_pid: int | None = None
_worker_embeddings_lock: asyncio.Lock | None = None
_worker_embeddings_lock_pid: int | None = None

_worker_document_parser: DocumentParserProtocol | None = None
_worker_document_parser_pid: int | None = None
_worker_document_parser_lock: asyncio.Lock | None = None
_worker_document_parser_lock_pid: int | None = None


def _get_worker_embeddings_lock() -> asyncio.Lock:
    global _worker_embeddings_lock, _worker_embeddings_lock_pid

    current_pid = os.getpid()
    if (
        _worker_embeddings_lock is None
        or _worker_embeddings_lock_pid != current_pid
    ):
        _worker_embeddings_lock = asyncio.Lock()
        _worker_embeddings_lock_pid = current_pid

    return _worker_embeddings_lock

async def get_worker_embeddings() -> EmbeddingsProtocol:
    global _worker_embeddings, _worker_embeddings_pid

    current_pid = os.getpid()
    if (
        _worker_embeddings is not None
        and _worker_embeddings_pid == current_pid
    ):
        return _worker_embeddings

    async with _get_worker_embeddings_lock():
        if (
            _worker_embeddings is not None
            and _worker_embeddings_pid == current_pid
        ):
            return _worker_embeddings

        adapter = SentenceTransformersEmbeddingsAdapter(settings.embeddings)
        await adapter.initialize()
        _worker_embeddings = adapter
        _worker_embeddings_pid = current_pid

    return _worker_embeddings

def _get_worker_document_parser_lock() -> asyncio.Lock:
    global _worker_document_parser_lock, _worker_document_parser_lock_pid

    current_pid = os.getpid()
    if (
        _worker_document_parser_lock is None
        or _worker_document_parser_lock_pid != current_pid
    ):
        _worker_document_parser_lock = asyncio.Lock()
        _worker_document_parser_lock_pid = current_pid

    return _worker_document_parser_lock


async def get_worker_document_parser() -> DocumentParserProtocol:
    global _worker_document_parser, _worker_document_parser_pid

    current_pid = os.getpid()
    if (
        _worker_document_parser is not None
        and _worker_document_parser_pid == current_pid
    ):
        return _worker_document_parser

    async with _get_worker_document_parser_lock():
        if (
            _worker_document_parser is not None
            and _worker_document_parser_pid == current_pid
        ):
            return _worker_document_parser

        adapter = DoclingAdapter()
        await adapter.initialize()
        _worker_document_parser = adapter
        _worker_document_parser_pid = current_pid

    return _worker_document_parser

def create_worker_file_storage() -> FileStorageProtocol:
    return LocalFileStorage(
        storage_dir=Path(settings.storage.local_dir),
        max_file_size=settings.storage.max_file_size_bytes,
    )

def create_worker_uow_factory() -> Callable[[], IngestionUnitOfWork]:
    session_factory = get_worker_session_factory()

    def _uow_factory() -> IngestionUnitOfWork:
        return SQLAlchemyIngestionUnitOfWork(session_factory=session_factory)

    return _uow_factory


async def build_worker_ingestion_pipeline(
    embeddings: EmbeddingsProtocol,
) -> IngestionPipelineProtocol:
    chunk_builder = ChunkBuilder(
        embeddings=embeddings,
        config=ChunkingConfig(),
    )

    return IngestionPipeline(
        file_storage=create_worker_file_storage(),
        file_type_detector=FileTypeDetector(),
        document_parser= await get_worker_document_parser(),
        text_normalizer=TextNormalizer(),
        chunk_builder=chunk_builder,
        embeddings=embeddings,
    )

async def build_process_attempt_use_case(
    embeddings: EmbeddingsProtocol | None = None,
    pipeline: IngestionPipelineProtocol | None = None,
) -> ProcessAttemptUseCase:
    resolved_embeddings = (
        embeddings
        if embeddings is not None
        else await get_worker_embeddings()
    )
    resolved_pipeline = (
        pipeline
        if pipeline is not None
        else await build_worker_ingestion_pipeline(resolved_embeddings)
    )
    expected_dimension = resolved_embeddings.model_info.dimensions

    return ProcessAttemptUseCase(
        uow_factory=create_worker_uow_factory(),
        pipeline=resolved_pipeline,
        expected_embedding_dimension=expected_dimension,
    )
