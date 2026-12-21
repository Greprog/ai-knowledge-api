import httpx2

from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import FastAPI, HTTPException, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import SessionLocal

from app.repositories.document_repository import DocumentRepository
from app.services.document_service import DocumentService

from app.api_schemas.document import (
    DocumentCreate,
    DocumentResponse,
    DocumentUpdate,
)
from app.api_schemas.chat import ChatRequest, ChatResponse

from app.model_access.exceptions import (
    ModelProviderError,
    ModelProviderUnavailableError,
    ModelResponseError,
)
from app.model_access.generation.models import (
    GenerationMessage,
    GenerationRequest,
    GenerationRole,
)
from app.model_access.generation.protocols import GenerationProtocol
from app.model_access.generation.providers.ollama import (
    OllamaGenerationAdapter,
)
from app.model_access.embeddings.providers.sentence_transformers import (
    SentenceTransformersEmbeddingsAdapter,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    async with httpx2.AsyncClient(
        base_url=settings.ollama_base_url,
        timeout=settings.ollama_timeout_seconds,
    ) as client:
        app.state.generation_adapter = OllamaGenerationAdapter(
            client=client,
            model=settings.ollama_model,
        )

        embeddings_adapter = SentenceTransformersEmbeddingsAdapter(
            settings.embeddings
        )
        await embeddings_adapter.initialize()
        app.state.embeddings_adapter = embeddings_adapter

        yield


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with SessionLocal() as session:
        yield session


def get_document_service(
    session: Annotated[AsyncSession, Depends(get_session)],
) -> DocumentService:
    repository = DocumentRepository(session)
    return DocumentService(repository)


def get_generation_adapter(request: Request) -> GenerationProtocol:
    return request.app.state.generation_adapter


app = FastAPI(lifespan=lifespan)


@app.get("/documents/{doc_id}", response_model=DocumentResponse)
async def get_document(
    doc_id: str,
    service: Annotated[DocumentService, Depends(get_document_service)],
):
    document = await service.get_document(doc_id)

    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    return document


@app.get("/documents", response_model=list[DocumentResponse])
async def list_documents(
    service: Annotated[DocumentService, Depends(get_document_service)],
    limit: int | None = None,
):
    if limit is not None and limit < 1:
        raise HTTPException(
            status_code=422,
            detail="Limit must be greater than 0",
        )

    return await service.list_documents(limit)


@app.post(
    "/documents/",
    response_model=DocumentResponse,
    status_code=201,
)
async def create_document(
    document: DocumentCreate,
    service: Annotated[DocumentService, Depends(get_document_service)],
):
    return await service.create_document(document.model_dump())


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    adapter: Annotated[
        GenerationProtocol,
        Depends(get_generation_adapter),
    ],
):
    generation_request = GenerationRequest(
        messages=[
            GenerationMessage(
                role=GenerationRole.USER,
                content=request.message,
            )
        ]
    )

    try:
        result = await adapter.generate(generation_request)

    except ModelProviderUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except (ModelProviderError, ModelResponseError) as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    return ChatResponse(content=result.content)


@app.patch("/documents/{doc_id}", response_model=DocumentResponse)
async def update_document(
    doc_id: str,
    update: DocumentUpdate,
    service: Annotated[DocumentService, Depends(get_document_service)],
):
    update_data = update.model_dump(exclude_unset=True)

    if not update_data:
        raise HTTPException(
            status_code=422,
            detail="At least one field must be provided",
        )

    document = await service.update_document(doc_id, update_data)

    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    return document


@app.delete("/documents/{doc_id}", status_code=204)
async def delete_document(
    doc_id: str,
    service: Annotated[DocumentService, Depends(get_document_service)],
):
    deleted = await service.delete_document(doc_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )