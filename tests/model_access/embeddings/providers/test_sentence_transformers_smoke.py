
import numpy as np
import pytest
import pytest_asyncio

from app.core.config import settings
from app.model_access.embeddings.providers.sentence_transformers import (
    SentenceTransformersEmbeddingsAdapter,
)


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def embeddings_adapter() -> SentenceTransformersEmbeddingsAdapter:
    adapter = SentenceTransformersEmbeddingsAdapter(
        settings=settings.embeddings,
    )

    await adapter.initialize()

    return adapter


# A. Model initialization


@pytest.mark.asyncio
async def test_sentence_transformers_initialization(
    embeddings_adapter: SentenceTransformersEmbeddingsAdapter,
) -> None:
    model_info = embeddings_adapter.model_info

    assert model_info.model_name == settings.embeddings.model_name
    assert model_info.dimensions > 0
    assert model_info.max_input_tokens > 0
    assert model_info.normalize == settings.embeddings.normalize


# B. Query embeddings


@pytest.mark.asyncio
async def test_sentence_transformers_embed_query(
    embeddings_adapter: SentenceTransformersEmbeddingsAdapter,
) -> None:
    query = "What is a REST API?"

    embedding = await embeddings_adapter.embed_query(query)

    assert isinstance(embedding, list)
    assert len(embedding) == embeddings_adapter.model_info.dimensions
    assert np.isfinite(embedding).all()

    if settings.embeddings.normalize:
        assert np.linalg.norm(embedding) == pytest.approx(
            1.0,
            abs=1e-5,
        )


# C. Document embeddings


@pytest.mark.asyncio
async def test_sentence_transformers_embed_documents(
    embeddings_adapter: SentenceTransformersEmbeddingsAdapter,
) -> None:
    documents = [
        "REST API is an architectural style for network applications.",
        "PostgreSQL is a relational database management system.",
    ]

    embeddings = await embeddings_adapter.embed_documents(documents)

    assert isinstance(embeddings, list)
    assert len(embeddings) == len(documents)

    for embedding in embeddings:
        assert isinstance(embedding, list)
        assert len(embedding) == embeddings_adapter.model_info.dimensions
        assert np.isfinite(embedding).all()

        if settings.embeddings.normalize:
            assert np.linalg.norm(embedding) == pytest.approx(
                1.0,
                abs=1e-5,
            )
