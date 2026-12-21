import pytest
import httpx2

from app.model_access.exceptions import (
    ModelProviderError,
    ModelProviderUnavailableError,
    ModelResponseError,
)
from app.model_access.generation.models import (
    GenerationMessage,
    GenerationParameters,
    GenerationRequest,
    GenerationRole,
)
from app.model_access.generation.providers.ollama import (
    OllamaGenerationAdapter,
)


class StubAsyncTransport(httpx2.AsyncBaseTransport):
    def __init__(self, handler):
        self.handler = handler

    async def handle_async_request(
        self,
        request: httpx2.Request,
    ) -> httpx2.Response:
        return await self.handler(request)

    async def aclose(self) -> None:
        pass


def create_adapter(handler, default_parameters=None):
    transport = StubAsyncTransport(handler)

    client = httpx2.AsyncClient(
        transport=transport,
        base_url="http://ollama.test",
    )

    adapter = OllamaGenerationAdapter(
        client=client,
        model="qwen3.5:4b",
        default_parameters=default_parameters,
    )

    return client, adapter


@pytest.mark.asyncio
async def test_generate_sends_request_and_parses_response():
    async def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            request=request,
            json={
                "model": "qwen3.5:4b",
                "message": {
                    "role": "assistant",
                    "content": "Python — это язык программирования.",
                },
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 20,
                "eval_count": 12,
            },
        )

    client, adapter = create_adapter(handler)

    async with client:
        result = await adapter.generate(
            GenerationRequest(
                messages=[
                    GenerationMessage(
                        role=GenerationRole.SYSTEM,
                        content="Отвечай кратко.",
                    ),
                    GenerationMessage(
                        role=GenerationRole.USER,
                        content="Что такое Python?",
                    ),
                ],
                parameters=GenerationParameters(
                    temperature=0.0,
                    max_tokens=100,
                    top_p=0.9,
                    stop=["END"],
                ),
            )
        )

    assert result.content == "Python — это язык программирования."
    assert result.model == "qwen3.5:4b"
    assert result.finish_reason == "stop"
    assert result.usage is not None
    assert result.usage.prompt_tokens == 20
    assert result.usage.completion_tokens == 12


@pytest.mark.asyncio
async def test_generate_uses_correct_ollama_payload():
    captured_requests = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        captured_requests.append(request)

        return httpx2.Response(
            200,
            request=request,
            json={
                "model": "qwen3.5:4b",
                "message": {"content": "Ответ"},
            },
        )

    defaults = GenerationParameters(
        temperature=0.7,
        max_tokens=200,
        top_p=0.8,
        stop=["DEFAULT"],
    )

    client, adapter = create_adapter(
        handler,
        default_parameters=defaults,
    )

    async with client:
        await adapter.generate(
            GenerationRequest(
                messages=[
                    GenerationMessage(
                        role=GenerationRole.USER,
                        content="Привет",
                    )
                ],
                parameters=GenerationParameters(
                    temperature=0.0,
                    max_tokens=50,
                    stop=[],
                ),
            )
        )

    payload = captured_requests[0].content
    import json
    payload = json.loads(payload)

    assert payload["model"] == "qwen3.5:4b"
    assert payload["stream"] is False

    assert payload["messages"] == [
        {
            "role": "user",
            "content": "Привет",
        }
    ]

    assert payload["options"] == {
        "temperature": 0.0,
        "num_predict": 50,
        "top_p": 0.8,
        "stop": [],
    }


@pytest.mark.asyncio
async def test_generate_omits_options_when_no_parameters_are_set():
    captured_requests = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        captured_requests.append(request)

        return httpx2.Response(
            200,
            request=request,
            json={
                "model": "qwen3.5:4b",
                "message": {"content": "Ответ"},
            },
        )

    client, adapter = create_adapter(handler)

    async with client:
        await adapter.generate(
            GenerationRequest(
                messages=[
                    GenerationMessage(
                        role=GenerationRole.USER,
                        content="Привет",
                    )
                ]
            )
        )

    import json
    payload = json.loads(captured_requests[0].content)

    assert "options" not in payload


@pytest.mark.asyncio
async def test_generate_maps_http_status_error():
    async def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            503,
            request=request,
            json={"error": "Service unavailable"},
        )

    client, adapter = create_adapter(handler)

    async with client:
        with pytest.raises(ModelProviderError) as exc_info:
            await adapter.generate(
                GenerationRequest(
                    messages=[
                        GenerationMessage(
                            role=GenerationRole.USER,
                            content="Привет",
                        )
                    ]
                )
            )

    assert isinstance(exc_info.value.__cause__, httpx2.HTTPStatusError)


@pytest.mark.parametrize(
    ("error_type", "expected_exception"),
    [
        (httpx2.ConnectError, ModelProviderUnavailableError),
        (httpx2.ConnectTimeout, ModelProviderUnavailableError),
        (httpx2.ProxyError, ModelProviderUnavailableError),
        (httpx2.RemoteProtocolError, ModelProviderError),
        (httpx2.TooManyRedirects, ModelProviderError),
        (httpx2.DecodingError, ModelResponseError),
    ],
)
@pytest.mark.asyncio
async def test_generate_maps_httpx2_errors(
    error_type,
    expected_exception,
):
    async def handler(request: httpx2.Request) -> httpx2.Response:
        raise error_type(
            "Simulated HTTP client error",
            request=request,
        )

    client, adapter = create_adapter(handler)

    async with client:
        with pytest.raises(expected_exception) as exc_info:
            await adapter.generate(
                GenerationRequest(
                    messages=[
                        GenerationMessage(
                            role=GenerationRole.USER,
                            content="Привет",
                        )
                    ]
                )
            )

    # Проверяем, что исходная ошибка не потерялась.
    assert isinstance(exc_info.value.__cause__, error_type)


@pytest.mark.asyncio
async def test_pool_timeout_is_reclassified_as_provider_unavailable():
    async def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.PoolTimeout(
            "Simulated pool timeout",
            request=request,
        )

    client, adapter = create_adapter(handler)

    async with client:
        with pytest.raises(ModelProviderUnavailableError) as exc_info:
            await adapter.generate(
                GenerationRequest(
                    messages=[
                        GenerationMessage(
                            role=GenerationRole.USER,
                            content="Привет",
                        )
                    ]
                )
            )

    # Проверяем, что исходная ошибка не потерялась.
    assert isinstance(exc_info.value.__cause__, httpx2.PoolTimeout)


@pytest.mark.asyncio
async def test_generate_maps_invalid_json_response():
    async def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            request=request,
            content=b"this is not valid JSON",
        )

    client, adapter = create_adapter(handler)

    async with client:
        with pytest.raises(ModelResponseError):
            await adapter.generate(
                GenerationRequest(
                    messages=[
                        GenerationMessage(
                            role=GenerationRole.USER,
                            content="Привет",
                        )
                    ]
                )
            )


@pytest.mark.asyncio
async def test_generate_maps_invalid_response_structure():
    async def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            request=request,
            json={
                "model": "qwen3.5:4b",
                "message": {
                    "content": 123,
                },
            },
        )

    client, adapter = create_adapter(handler)

    async with client:
        with pytest.raises(ModelResponseError):
            await adapter.generate(
                GenerationRequest(
                    messages=[
                        GenerationMessage(
                            role=GenerationRole.USER,
                            content="Привет",
                        )
                    ]
                )
            )