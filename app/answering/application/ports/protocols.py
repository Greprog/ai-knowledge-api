from typing import Protocol

from app.answering.application.dto_models import (
    AnswerRequest, 
    AnswerResponse,
)


class QuestionAnsweringProtocol(Protocol):
    async def answer(self, request: AnswerRequest) -> AnswerResponse: ...
