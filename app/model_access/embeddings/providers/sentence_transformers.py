import asyncio

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import SentenceTransformersSettings
from app.model_access.embeddings.models import EmbeddingModelInfo
from app.model_access.exceptions import (
    ModelInferenceError,
    ModelInitializationError,
    ModelInputError,
)


class SentenceTransformersEmbeddingsAdapter:
    def __init__(self, settings: SentenceTransformersSettings) -> None:
        self._settings = settings
        self._model: SentenceTransformer | None = None
        self._model_info: EmbeddingModelInfo | None = None

    @property
    def model_info(self) -> EmbeddingModelInfo:
        if self._model_info is None:
            raise ModelInitializationError(
                "Embeddings model has not been initialized."
            )

        return self._model_info

    async def initialize(self) -> None:
        if self._model is not None:
            return
    
        try:
            model = await asyncio.to_thread(
                SentenceTransformer,
                self._settings.model_name,
                device=self._settings.device,
                cache_folder=self._settings.cache_folder,
                revision=self._settings.model_revision,
                local_files_only=self._settings.local_files_only,
                prompts={
                "query": self._settings.query_prompt,
                "document": "",
                },
            )
    
            dimensions = model.get_embedding_dimension()
            max_input_tokens = model.max_seq_length
    
            if dimensions is None or dimensions <= 0:
                raise ValueError(
                    "Could not determine the embedding dimensions."
                )
    
            if max_input_tokens is None or max_input_tokens <= 0:
                raise ValueError(
                    "Could not determine the model's maximum input length."
                )
    
            model_info = EmbeddingModelInfo(
                model_name=self._settings.model_name,
                model_revision=self._settings.model_revision,
                dimensions=dimensions,
                normalize=self._settings.normalize,
                max_input_tokens=max_input_tokens,
            )
    
        except Exception as exc:
            raise ModelInitializationError(
                f"Failed to initialize embeddings model "
                f"'{self._settings.model_name}'."
            ) from exc
    
        self._model = model
        self._model_info = model_info

    def count_document_tokens(self, text: str) -> int:
        if not text or not text.strip():
            raise ModelInputError("Text must not be empty.")

        if self._model is None:
            raise ModelInitializationError(
                "Embeddings model has not been initialized."
            )

        try:
            encoded = self._model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
                padding=False,
            )

            return len(encoded["input_ids"])

        except Exception as exc:
            raise ModelInputError(
                "Failed to tokenize document text."
            ) from exc
    
    async def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ModelInputError("Text must not be empty.")

        if self._model is None:
            raise ModelInitializationError(
                "Embeddings model has not been initialized."
            )

        try:
            embedding = await asyncio.to_thread(
                self._model.encode_query,
                text,
                normalize_embeddings=self._settings.normalize,
                convert_to_numpy=True,
            )

        except Exception as exc:
            raise ModelInferenceError(
                "Failed to generate query embedding."
            ) from exc

        try:
            embedding = np.asarray(embedding)

            if embedding.ndim != 1:
                raise ModelInferenceError(
                    "Query embedding must be a one-dimensional vector."
                )

            if embedding.size != self.model_info.dimensions:
                raise ModelInferenceError(
                    f"Invalid query embedding dimensions: "
                    f"expected {self.model_info.dimensions}, "
                    f"got {embedding.size}."
                )

            if not np.isfinite(embedding).all():
                raise ModelInferenceError(
                    "Query embedding contains non-finite values."
                )

            return embedding.tolist()

        except ModelInferenceError:
            raise

        except Exception as exc:
            raise ModelInferenceError(
                "Failed to validate query embedding."
            ) from exc

    async def embed_documents(
    self,
    texts: list[str],
    ) -> list[list[float]]:
        if not texts:
            raise ModelInputError(
                "Texts list must not be empty."
            )

        if any(not text or not text.strip() for text in texts):
            raise ModelInputError(
                "Texts must not contain empty strings."
            )

        if self._model is None:
            raise ModelInitializationError(
                "Embeddings model has not been initialized."
            )

        try:
            embeddings = await asyncio.to_thread(
                self._model.encode_document,
                texts,
                normalize_embeddings=self._settings.normalize,
                convert_to_numpy=True,
            )

        except Exception as exc:
            raise ModelInferenceError(
                "Failed to generate document embeddings."
            ) from exc

        try:
            embeddings = np.asarray(embeddings)

            if embeddings.ndim != 2:
                raise ModelInferenceError(
                    "Document embeddings must be a two-dimensional array."
                )

            if embeddings.shape[0] != len(texts):
                raise ModelInferenceError(
                    "Number of embeddings does not match number of input texts."
                )

            if embeddings.shape[1] != self.model_info.dimensions:
                raise ModelInferenceError(
                    f"Invalid document embedding dimensions: "
                    f"expected {self.model_info.dimensions}, "
                    f"got {embeddings.shape[1]}."
                )

            if not np.isfinite(embeddings).all():
                raise ModelInferenceError(
                    "Document embeddings contain non-finite values."
                )

            return embeddings.tolist()

        except ModelInferenceError:
            raise

        except Exception as exc:
            raise ModelInferenceError(
                "Failed to validate document embeddings."
            ) from exc