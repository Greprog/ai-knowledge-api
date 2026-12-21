
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.core.config import SentenceTransformersSettings
from app.model_access.embeddings.providers import (
    sentence_transformers as adapter_module,
)
from app.model_access.exceptions import (
    ModelInferenceError,
    ModelInitializationError,
    ModelInputError,
)


DIMENSIONS = 3
MAX_INPUT_TOKENS = 512


@pytest.fixture
def settings() -> SentenceTransformersSettings:
    return SentenceTransformersSettings(
        model_name="test-embedding-model",
        model_revision="test-revision",
        normalize=True,
        device="cpu",
        cache_folder=None,
        local_files_only=True,
        query_prompt="Represent this text for searching: ",
    )


@pytest.fixture
def mock_model() -> MagicMock:
    model = MagicMock()

    model.get_embedding_dimension.return_value = DIMENSIONS
    model.max_seq_length = MAX_INPUT_TOKENS

    model.tokenizer.return_value = {
        "input_ids": [101, 202, 303, 102],
    }

    model.encode_query.return_value = np.array(
        [0.1, 0.2, 0.3],
        dtype=np.float32,
    )

    model.encode_document.return_value = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        dtype=np.float32,
    )

    return model


@pytest.fixture
def sentence_transformer_factory(
    monkeypatch: pytest.MonkeyPatch,
    mock_model: MagicMock,
) -> MagicMock:
    factory = MagicMock(return_value=mock_model)

    monkeypatch.setattr(
        adapter_module,
        "SentenceTransformer",
        factory,
    )

    return factory


@pytest.fixture
def adapter(
    settings: SentenceTransformersSettings,
) -> adapter_module.SentenceTransformersEmbeddingsAdapter:
    return adapter_module.SentenceTransformersEmbeddingsAdapter(settings)


# ---------------------------------------------------------------------------
# A. Adapter construction and model_info
# ---------------------------------------------------------------------------


def test_constructor_stores_settings(
    settings: SentenceTransformersSettings,
) -> None:
    adapter = adapter_module.SentenceTransformersEmbeddingsAdapter(settings)

    assert adapter._settings is settings


def test_constructor_does_not_load_model(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    sentence_transformer_factory: MagicMock,
) -> None:
    sentence_transformer_factory.assert_not_called()

    assert adapter._model is None
    assert adapter._model_info is None


def test_model_info_before_initialization_raises_error(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
) -> None:
    with pytest.raises(ModelInitializationError):
        _ = adapter.model_info


# ---------------------------------------------------------------------------
# B. Model initialization
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_initialize_loads_model_with_settings(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    settings: SentenceTransformersSettings,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    sentence_transformer_factory.assert_called_once_with(
        settings.model_name,
        device=settings.device,
        cache_folder=settings.cache_folder,
        revision=settings.model_revision,
        local_files_only=settings.local_files_only,
        prompts={
            "query": settings.query_prompt,
            "document": "",
        },
    )

    assert adapter._model is mock_model


@pytest.mark.asyncio
async def test_initialize_creates_model_info(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    settings: SentenceTransformersSettings,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    assert adapter.model_info.model_name == settings.model_name
    assert adapter.model_info.model_revision == settings.model_revision
    assert adapter.model_info.dimensions == DIMENSIONS
    assert adapter.model_info.normalize is settings.normalize
    assert adapter.model_info.max_input_tokens == MAX_INPUT_TOKENS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dimensions", "max_input_tokens"),
    [
        (None, MAX_INPUT_TOKENS),
        (0, MAX_INPUT_TOKENS),
        (-1, MAX_INPUT_TOKENS),
        (DIMENSIONS, None),
        (DIMENSIONS, 0),
        (DIMENSIONS, -1),
    ],
)
async def test_initialize_rejects_invalid_model_metadata(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
    dimensions: int | None,
    max_input_tokens: int | None,
) -> None:
    mock_model.get_embedding_dimension.return_value = dimensions
    mock_model.max_seq_length = max_input_tokens

    with pytest.raises(ModelInitializationError):
        await adapter.initialize()

    assert adapter._model is None
    assert adapter._model_info is None


@pytest.mark.asyncio
async def test_initialize_wraps_model_loading_error(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    sentence_transformer_factory: MagicMock,
) -> None:
    original_error = RuntimeError("Model loading failed")
    sentence_transformer_factory.side_effect = original_error

    with pytest.raises(ModelInitializationError) as exc_info:
        await adapter.initialize()

    assert exc_info.value.__cause__ is original_error
    assert adapter._model is None
    assert adapter._model_info is None


@pytest.mark.asyncio
async def test_initialize_wraps_metadata_error(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    original_error = RuntimeError("Metadata lookup failed")
    mock_model.get_embedding_dimension.side_effect = original_error

    with pytest.raises(ModelInitializationError) as exc_info:
        await adapter.initialize()

    assert exc_info.value.__cause__ is original_error
    assert adapter._model is None
    assert adapter._model_info is None


@pytest.mark.asyncio
async def test_initialize_is_idempotent(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    sentence_transformer_factory: MagicMock,
    mock_model: MagicMock,
) -> None:
    await adapter.initialize()
    await adapter.initialize()

    sentence_transformer_factory.assert_called_once()
    assert adapter._model is mock_model


# ---------------------------------------------------------------------------
# C. Document token counting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_count_document_tokens_returns_token_count(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    result = adapter.count_document_tokens("A test document.")

    assert result == 4


@pytest.mark.asyncio
async def test_count_document_tokens_passes_expected_tokenizer_arguments(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    text = "A test document."
    adapter.count_document_tokens(text)

    mock_model.tokenizer.assert_called_once_with(
        text,
        add_special_tokens=True,
        truncation=False,
        padding=False,
    )


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "   ",
        "\n",
        "\t",
    ],
)
def test_count_document_tokens_rejects_empty_text(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    text: str,
) -> None:
    with pytest.raises(ModelInputError):
        adapter.count_document_tokens(text)


def test_count_document_tokens_before_initialization_raises_error(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
) -> None:
    with pytest.raises(ModelInitializationError):
        adapter.count_document_tokens("A test document.")


@pytest.mark.asyncio
async def test_count_document_tokens_wraps_tokenizer_error(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    original_error = RuntimeError("Tokenizer failed")
    mock_model.tokenizer.side_effect = original_error

    with pytest.raises(ModelInputError) as exc_info:
        adapter.count_document_tokens("A test document.")

    assert exc_info.value.__cause__ is original_error


# ---------------------------------------------------------------------------
# D. Query embeddings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embed_query_returns_embedding_as_list(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    result = await adapter.embed_query("A search query.")

    np.testing.assert_allclose(result, [0.1, 0.2, 0.3])

    assert isinstance(result, list)
    assert all(isinstance(value, float) for value in result)


@pytest.mark.asyncio
async def test_embed_query_passes_expected_encode_arguments(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    settings: SentenceTransformersSettings,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    text = "A search query."
    await adapter.embed_query(text)

    mock_model.encode_query.assert_called_once_with(
        text,
        normalize_embeddings=settings.normalize,
        convert_to_numpy=True,
    )


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "   ",
        "\n",
        "\t",
    ],
)
@pytest.mark.asyncio
async def test_embed_query_rejects_empty_text(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    text: str,
) -> None:
    with pytest.raises(ModelInputError):
        await adapter.embed_query(text)


@pytest.mark.asyncio
async def test_embed_query_before_initialization_raises_error(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
) -> None:
    with pytest.raises(ModelInitializationError):
        await adapter.embed_query("A search query.")


@pytest.mark.asyncio
async def test_embed_query_wraps_inference_error(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    original_error = RuntimeError("Query encoding failed")
    mock_model.encode_query.side_effect = original_error

    with pytest.raises(ModelInferenceError) as exc_info:
        await adapter.embed_query("A search query.")

    assert exc_info.value.__cause__ is original_error


@pytest.mark.parametrize(
    "embedding",
    [
        np.array([[0.1, 0.2, 0.3]]),
        np.array([[0.1, 0.2], [0.3, 0.4]]),
    ],
)
@pytest.mark.asyncio
async def test_embed_query_rejects_non_one_dimensional_embedding(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
    embedding: np.ndarray,
) -> None:
    await adapter.initialize()
    mock_model.encode_query.return_value = embedding

    with pytest.raises(ModelInferenceError):
        await adapter.embed_query("A search query.")


@pytest.mark.parametrize(
    "embedding",
    [
        np.array([0.1, 0.2]),
        np.array([0.1, 0.2, 0.3, 0.4]),
    ],
)
@pytest.mark.asyncio
async def test_embed_query_rejects_wrong_dimensions(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
    embedding: np.ndarray,
) -> None:
    await adapter.initialize()
    mock_model.encode_query.return_value = embedding

    with pytest.raises(ModelInferenceError):
        await adapter.embed_query("A search query.")


@pytest.mark.parametrize(
    "embedding",
    [
        np.array([np.nan, 0.2, 0.3]),
        np.array([np.inf, 0.2, 0.3]),
        np.array([-np.inf, 0.2, 0.3]),
    ],
)
@pytest.mark.asyncio
async def test_embed_query_rejects_non_finite_values(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
    embedding: np.ndarray,
) -> None:
    await adapter.initialize()
    mock_model.encode_query.return_value = embedding

    with pytest.raises(ModelInferenceError):
        await adapter.embed_query("A search query.")


# ---------------------------------------------------------------------------
# E. Document embeddings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embed_documents_returns_embeddings_as_lists(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    texts = ["First document.", "Second document."]
    result = await adapter.embed_documents(texts)

    np.testing.assert_allclose(
        result,
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
    )

    assert len(result) == len(texts)
    assert all(isinstance(embedding, list) for embedding in result)
    assert all(
        isinstance(value, float)
        for embedding in result
        for value in embedding
    )


@pytest.mark.asyncio
async def test_embed_documents_passes_expected_encode_arguments(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    settings: SentenceTransformersSettings,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    texts = ["First document.", "Second document."]
    await adapter.embed_documents(texts)

    mock_model.encode_document.assert_called_once_with(
        texts,
        normalize_embeddings=settings.normalize,
        convert_to_numpy=True,
    )


@pytest.mark.asyncio
async def test_embed_documents_preserves_input_order(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    mock_model.encode_document.return_value = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ],
        dtype=np.float32,
    )

    result = await adapter.embed_documents(
        ["First", "Second", "Third"]
    )

    assert result == [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
    ]


@pytest.mark.asyncio
async def test_embed_documents_supports_single_document(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    mock_model.encode_document.return_value = np.array(
        [[0.1, 0.2, 0.3]],
        dtype=np.float32,
    )

    result = await adapter.embed_documents(["One document."])

    np.testing.assert_allclose(
        result,
        [[0.1, 0.2, 0.3]],
    )

    assert len(result) == 1


@pytest.mark.parametrize(
    "texts",
    [
        [""],
        [" "],
        ["First document.", ""],
        ["", "Second document."],
        ["First document.", "   "],
    ],
)
@pytest.mark.asyncio
async def test_embed_documents_rejects_empty_texts(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    texts: list[str],
) -> None:
    with pytest.raises(ModelInputError):
        await adapter.embed_documents(texts)


@pytest.mark.asyncio
async def test_embed_documents_rejects_empty_list(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
) -> None:
    with pytest.raises(ModelInputError):
        await adapter.embed_documents([])


@pytest.mark.asyncio
async def test_embed_documents_before_initialization_raises_error(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
) -> None:
    with pytest.raises(ModelInitializationError):
        await adapter.embed_documents(["A document."])


@pytest.mark.asyncio
async def test_embed_documents_wraps_inference_error(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    original_error = RuntimeError("Document encoding failed")
    mock_model.encode_document.side_effect = original_error

    with pytest.raises(ModelInferenceError) as exc_info:
        await adapter.embed_documents(["A document."])

    assert exc_info.value.__cause__ is original_error


@pytest.mark.parametrize(
    "embeddings",
    [
        np.array([0.1, 0.2, 0.3]),
        np.array([[[0.1, 0.2, 0.3]]]),
    ],
)
@pytest.mark.asyncio
async def test_embed_documents_rejects_invalid_array_dimensions(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
    embeddings: np.ndarray,
) -> None:
    await adapter.initialize()
    mock_model.encode_document.return_value = embeddings

    with pytest.raises(ModelInferenceError):
        await adapter.embed_documents(["A document."])


@pytest.mark.asyncio
async def test_embed_documents_rejects_wrong_number_of_embeddings(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
) -> None:
    await adapter.initialize()

    mock_model.encode_document.return_value = np.array(
        [[0.1, 0.2, 0.3]],
        dtype=np.float32,
    )

    with pytest.raises(ModelInferenceError):
        await adapter.embed_documents(
            ["First document.", "Second document."]
        )


@pytest.mark.parametrize(
    "embeddings",
    [
        np.array([[0.1, 0.2], [0.3, 0.4]]),
        np.array(
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.5, 0.6, 0.7, 0.8],
            ]
        ),
    ],
)
@pytest.mark.asyncio
async def test_embed_documents_rejects_wrong_embedding_dimensions(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
    embeddings: np.ndarray,
) -> None:
    await adapter.initialize()
    mock_model.encode_document.return_value = embeddings

    with pytest.raises(ModelInferenceError):
        await adapter.embed_documents(
            ["First document.", "Second document."]
        )


@pytest.mark.parametrize(
    "embeddings",
    [
        np.array(
            [
                [np.nan, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ]
        ),
        np.array(
            [
                [np.inf, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ]
        ),
        np.array(
            [
                [-np.inf, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ]
        ),
    ],
)
@pytest.mark.asyncio
async def test_embed_documents_rejects_non_finite_values(
    adapter: adapter_module.SentenceTransformersEmbeddingsAdapter,
    mock_model: MagicMock,
    sentence_transformer_factory: MagicMock,
    embeddings: np.ndarray,
) -> None:
    await adapter.initialize()
    mock_model.encode_document.return_value = embeddings

    with pytest.raises(ModelInferenceError):
        await adapter.embed_documents(
            ["First document.", "Second document."]
        )
