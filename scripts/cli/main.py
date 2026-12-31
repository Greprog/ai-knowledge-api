import asyncio
import sys
from pathlib import Path

import httpx2
import torch

from app.answering.infrastructure.dependencies import (
    build_answer_question_use_case,
)
from app.core.config import settings
from app.core.database import (
    create_database_engine,
    create_session_factory,
)
from app.ingestion.application.use_cases.ingest_document import (
    IngestDocumentUseCase,
)
from app.ingestion.infrastructure.persistence.unit_of_work import (
    SQLAlchemyIngestionUnitOfWork,
)
from app.ingestion.infrastructure.storage.local_storage import (
    LocalFileStorage,
)
from app.model_access.embeddings.providers.sentence_transformers import (
    SentenceTransformersEmbeddingsAdapter,
)
from app.model_access.generation.models import GenerationParameters
from app.model_access.generation.providers.ollama import (
    OllamaGenerationAdapter,
)
from app.retrieval.infrastructure.dependencies import (
    build_retrieve_context_use_case,
)

from scripts.cli.chat import run_chat_mode
from scripts.cli.ingestion import run_ingest_mode


async def _run_cli() -> None:
    engine = None

    embeddings = SentenceTransformersEmbeddingsAdapter(
        settings.embeddings
    )

    try:
        engine = create_database_engine()
        session_factory = create_session_factory(engine)

        print("Initializing embedding model...")
        await embeddings.initialize()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

            allocated = (
                torch.cuda.memory_allocated() / 1024**2
            )
            reserved = (
                torch.cuda.memory_reserved() / 1024**2
            )

            print(
                f"GPU memory allocated: {allocated:.2f} MiB"
            )
            print(
                f"GPU memory reserved: {reserved:.2f} MiB"
            )

        retriever = await build_retrieve_context_use_case(
            session_factory=session_factory,
            embeddings=embeddings,
        )

        file_storage=LocalFileStorage(
            storage_dir=Path(settings.storage.local_dir),
            max_file_size=settings.storage.max_file_size_bytes,
        )

        def create_ingest_use_case() -> IngestDocumentUseCase:
            return IngestDocumentUseCase(
                file_storage=file_storage,
                uow=SQLAlchemyIngestionUnitOfWork(
                    session_factory=session_factory,
                ),
            )

        async with httpx2.AsyncClient(
            base_url=settings.ollama_base_url,
            timeout=settings.ollama_timeout_seconds,
        ) as client:
            generator = OllamaGenerationAdapter(
                client=client,
                model=settings.ollama_model,
                default_parameters=GenerationParameters(
                    temperature=0.1,
                    context_window=32768,
                    max_tokens=8192,
                ),
            )

            answering = build_answer_question_use_case(
                retriever=retriever,
                generator=generator,
            )

            while True:
                print("\n=== AI Knowledge CLI ===")
                print("[1] Chat")
                print("[2] Ingest documents")
                print("[0] Exit")

                choice = (
                    await asyncio.to_thread(input, "Select > ")
                ).strip()

                if choice == "1":
                    await run_chat_mode(answering)

                elif choice == "2":
                    await run_ingest_mode(
                        ingest_use_case_factory=create_ingest_use_case,
                        session_factory=session_factory,
                    )

                elif choice == "0":
                    return

    finally:
        if engine is not None:
            await engine.dispose()


def main() -> None:
    loop_factory = (
        asyncio.SelectorEventLoop
        if sys.platform == "win32"
        else None
    )

    try:
        asyncio.run(
            _run_cli(),
            loop_factory=loop_factory,
        )
    except KeyboardInterrupt:
        print("\nExited.")


if __name__ == "__main__":
    main()