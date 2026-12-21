from typing import Protocol

from app.model_access.generation.models import (
    GenerationRequest,
    GenerationResult,
)


class GenerationProtocol(Protocol):
    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        ...