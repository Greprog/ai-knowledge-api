import httpx2
import pytest

from app.core.config import settings
from app.model_access.generation.models import (
    GenerationMessage,
    GenerationRequest,
    GenerationResult,
    GenerationRole,
)
from app.model_access.generation.providers.ollama import (
    OllamaGenerationAdapter,
)


@pytest.mark.asyncio
async def test_ollama_generation():
    async with httpx2.AsyncClient(
        base_url=settings.ollama_base_url,
        timeout=settings.ollama_timeout_seconds,
    ) as client:
        adapter = OllamaGenerationAdapter(
            client=client,
            model=settings.ollama_model,
        )

        request = GenerationRequest(
            messages=[
                GenerationMessage(
                    role=GenerationRole.USER,
                    content="Объясни одним предложением, что такое REST API.",
                )
            ]
        )

        result = await adapter.generate(request)

    assert isinstance(result, GenerationResult)
    assert result.content.strip()
    assert result.model == settings.ollama_model