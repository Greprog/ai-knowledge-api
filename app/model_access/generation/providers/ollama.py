import httpx2
from pydantic import ValidationError

from app.model_access.exceptions import (
    ModelProviderError,
    ModelProviderUnavailableError,
    ModelResponseError,
)
from app.model_access.generation.models import (
    GenerationParameters,
    GenerationRequest,
    GenerationResult,
    GenerationUsage,
)


class OllamaGenerationAdapter:
    def __init__(
        self,
        client: httpx2.AsyncClient,
        model: str,
        default_parameters: GenerationParameters | None = None,
    ) -> None:
        normalized_model = model.strip()

        if not normalized_model:
            raise ValueError("Ollama model name must not be empty")

        self.client = client
        self.model = normalized_model
        self.default_parameters = default_parameters

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {
                    "role": message.role.value,
                    "content": message.content,
                }
                for message in request.messages
            ],
            "stream": False,
        }

        options = self._build_options(request.parameters)

        if options:
            payload["options"] = options

        try:
            response = await self.client.post(
                "/api/chat",
                json=payload,
            )
            response.raise_for_status()

        except httpx2.HTTPStatusError as exc:
            raise ModelProviderError(
                f"Ollama returned HTTP {exc.response.status_code}"
            ) from exc

        except (
            httpx2.TimeoutException,
            httpx2.NetworkError,
            httpx2.ProxyError,
        ) as exc:
            raise ModelProviderUnavailableError(
                "Could not connect to Ollama"
            ) from exc

        except (
            httpx2.RemoteProtocolError,
            httpx2.TooManyRedirects,
        ) as exc:
            raise ModelProviderError(
                "Ollama returned an invalid HTTP response"
            ) from exc

        except httpx2.DecodingError as exc:
            raise ModelResponseError(
                "Could not decode Ollama response"
            ) from exc

        return self._parse_response(response)

    def _build_options(
        self,
        request_parameters: GenerationParameters | None,
    ) -> dict[str, object]:
        defaults = self.default_parameters or GenerationParameters()
        parameters = request_parameters or GenerationParameters()

        values: dict[str, object | None] = {
            "temperature": (
                parameters.temperature
                if parameters.temperature is not None
                else defaults.temperature
            ),
            "num_predict": (
                parameters.max_tokens
                if parameters.max_tokens is not None
                else defaults.max_tokens
            ),
            "num_ctx": (
                parameters.context_window
                if parameters.context_window is not None
                else defaults.context_window
            ),            
            "top_p": (
                parameters.top_p
                if parameters.top_p is not None
                else defaults.top_p
            ),
            "stop": (
                parameters.stop
                if parameters.stop is not None
                else defaults.stop
            ),
        }

        return {
            key: value
            for key, value in values.items()
            if value is not None
        }

    @staticmethod
    def _parse_response(
        response: httpx2.Response,
    ) -> GenerationResult:
        try:
            data = response.json()

            if not isinstance(data, dict):
                raise TypeError("Expected a JSON object")

            message = data.get("message")

            if not isinstance(message, dict):
                raise TypeError(
                    "Response does not contain a valid message"
                )

            content = message.get("content")

            if not isinstance(content, str):
                raise TypeError(
                    "Response message does not contain valid content"
                )

            prompt_tokens = data.get("prompt_eval_count")
            completion_tokens = data.get("eval_count")

            usage = None

            if prompt_tokens is not None or completion_tokens is not None:
                usage = GenerationUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )

            return GenerationResult(
                content=content,
                model=data.get("model"),
                usage=usage,
                finish_reason=data.get("done_reason"),
            )

        except (ValueError, TypeError, ValidationError) as exc:
            raise ModelResponseError(
                "Ollama returned an invalid response"
            ) from exc