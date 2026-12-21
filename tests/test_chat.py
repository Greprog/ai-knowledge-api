import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.main import app, get_generation_adapter

from app.model_access.exceptions import (
    ModelProviderError,
    ModelProviderUnavailableError,
    ModelResponseError,
)

from app.model_access.generation.models import (
    GenerationMessage,
    GenerationRequest,
    GenerationResult,
    GenerationRole,
)


pytestmark = pytest.mark.asyncio(loop_scope="module")


@pytest_asyncio.fixture(loop_scope="module")
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as test_client:
        yield test_client


class FakeGenerationAdapter:
    def __init__(
        self,
        result: GenerationResult | None = None,
        error: Exception | None = None,
    ):
        self.result = result
        self.error = error
        self.request: GenerationRequest | None = None

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        self.request = request

        if self.error is not None:
            raise self.error

        if self.result is None:
            raise AssertionError("Fake adapter has no result")

        return self.result


async def test_chat_success(client):
    fake_adapter = FakeGenerationAdapter(
        result=GenerationResult(
            content="REST API is an interface for communication between systems.",
            model="qwen3.5:4b",
        )
    )

    app.dependency_overrides[get_generation_adapter] = lambda: fake_adapter

    try:
        response = await client.post(
            "/chat",
            json={"message": "What is REST API?"},
        )
    finally:
        app.dependency_overrides.pop(get_generation_adapter, None)

    assert response.status_code == 200
    assert response.json()["content"].startswith("REST API")

    assert fake_adapter.request == GenerationRequest(
        messages=[
            GenerationMessage(
                role=GenerationRole.USER,
                content="What is REST API?",
            )
        ]
    )


async def test_chat_returns_503_when_provider_unavailable(client):
    fake_adapter = FakeGenerationAdapter(
        error=ModelProviderUnavailableError(
            "Could not connect to Ollama"
        )
    )

    app.dependency_overrides[get_generation_adapter] = lambda: fake_adapter

    try:
        response = await client.post(
            "/chat",
            json={"message": "Hello"},
        )
    finally:
        app.dependency_overrides.pop(get_generation_adapter, None)

    assert response.status_code == 503
    assert response.json()["detail"] == "Could not connect to Ollama"


async def test_chat_returns_502_when_provider_returns_error(client):
    fake_adapter = FakeGenerationAdapter(
        error=ModelProviderError("Ollama returned HTTP 500")
    )

    app.dependency_overrides[get_generation_adapter] = lambda: fake_adapter

    try:
        response = await client.post(
            "/chat",
            json={"message": "Hello"},
        )
    finally:
        app.dependency_overrides.pop(get_generation_adapter, None)

    assert response.status_code == 502
    assert response.json()["detail"] == "Ollama returned HTTP 500"


async def test_chat_returns_502_when_provider_response_is_invalid(client):
    fake_adapter = FakeGenerationAdapter(
        error=ModelResponseError("Ollama returned an invalid response")
    )

    app.dependency_overrides[get_generation_adapter] = lambda: fake_adapter

    try:
        response = await client.post(
            "/chat",
            json={"message": "Hello"},
        )
    finally:
        app.dependency_overrides.pop(get_generation_adapter, None)

    assert response.status_code == 502
    assert response.json()["detail"] == "Ollama returned an invalid response"